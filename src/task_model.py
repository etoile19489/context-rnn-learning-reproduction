"""A simplified NumPy implementation of the paper's "what" system.

对应论文 Section 3.3 和附录 B.1

模型：多任务混合 HMM
  • 隐变量 z_t ∈ {1,...,Nz}：epoch 标识
  • 试次变量 x ∈ {1,...,Nx}：刺激条件（任务内不变）
  • 观测 q_t = [s_t, y_t]：输入+目标输出
  • 生成过程：
      x | c           ~ Uniform(1,...,Nx)
      z_1 | c         ~ Categorical(Π^c)
      z_t | z_{t-1}, c ~ Categorical(Λ^c[:,z_{t-1}])   列随机矩阵
      q_t | z_t, x    ~ N(q̄_{z,x}, σ²I)

Online EM follows the structure of equations (21)-(22).  The paper's dynamic
incremental initialization is not fully reproduced here.  For controlled
debugging the training script can initialize emission means from the synthetic
generator (``oracle`` mode); that mode must not be interpreted as unsupervised
context discovery.
"""

import numpy as np
from scipy.special import logsumexp
from tasks import N_IN, N_OUT, N_Q, N_EPOCHS, EPOCH_NAMES, EPOCH2IDX


class TaskModel:
    """
    什么(What)系统：在线增量 EM 学习任务生成模型，推断时变上下文 p(z_t | ...).

    Parameters
    ----------
    Nz        : epoch 槽位数（≥ 真实 epoch 数，默认留有余量）
    Nx        : trial variable 取值数
    Nc        : 任务数
    Dq        : 观测维度（= N_IN + N_OUT）
    sigma     : 观测噪声标准差
    eta_stats : 充分统计量的指数遗忘率（论文 η_stats）
    eta_params: 参数更新步长（论文 η_params）
    n_em_iter : 每个 trial 的 EM 迭代次数（论文 K）
    """

    def __init__(
        self,
        Nz: int = 12,
        Nx: int = 8,
        Nc: int = 6,
        Dq: int = N_Q,
        sigma: float = 0.05,
        eta_stats: float = 0.9,
        eta_params: float = 0.5,
        n_em_iter: int = 3,
    ):
        self.Nz, self.Nx, self.Nc = Nz, Nx, Nc
        self.Dq   = Dq
        self.sigma = sigma
        self.eta_stats  = eta_stats
        self.eta_params = eta_params
        self.n_em_iter  = n_em_iter

        # ── 模型参数 ──────────────────────────────────────────────────────
        # 观测均值 q̄[z, x] ∈ R^Dq
        self.q_bar  = np.zeros((Nz, Nx, Dq))

        # 转移矩阵 Λ[c, z', z] = p(z_t=z' | z_{t-1}=z, c)  （列随机：沿 axis=0 求和=1）
        self.Lambda = np.ones((Nc, Nz, Nz)) / Nz

        # 初始分布 Π[c, z] = p(z_1 | c)
        self.Pi     = np.ones((Nc, Nz)) / Nz

        # ── 充分统计量（指数加权累积）─────────────────────────────────────
        # S_obs[z, x, d]  = Σ_t γ(z,x,t) * q_t[d]
        self.S_obs   = np.zeros((Nz, Nx, Dq))
        # S_cnt[z, x]     = Σ_t γ(z,x,t)
        self.S_cnt   = np.zeros((Nz, Nx))
        # S_trans[c, a, b] = Σ_t ξ(z_t=a, z_{t+1}=b, t)  （行=当前, 列=下一步）
        self.S_trans = np.zeros((Nc, Nz, Nz))
        # S_init[c, z]    = γ(z,t=0)
        self.S_init  = np.zeros((Nc, Nz))

        # 记录哪些 (z, x) 已被初始化
        self.q_bar_valid = np.zeros((Nz, Nx), dtype=bool)
        self.n_used_z    = 0   # 已用 epoch 槽位数
        self.mask_invalid_emissions = False

    def initialize_from_epoch_means(self, epoch_means: np.ndarray) -> None:
        """Initialize emission means from known synthetic-task means.

        This is an oracle/debugging initialization.  It is useful for checking
        the HMM inference and downstream RNN independently of the paper's more
        involved incremental initialization algorithm.
        """
        if epoch_means.ndim != 3:
            raise ValueError("epoch_means must have shape [n_epoch, Nx, Dq]")
        n_epoch, nx, dq = epoch_means.shape
        if nx != self.Nx or dq != self.Dq:
            raise ValueError(
                f"expected epoch means with Nx={self.Nx}, Dq={self.Dq}; "
                f"got Nx={nx}, Dq={dq}"
            )
        if n_epoch > self.Nz:
            raise ValueError(
                f"Nz={self.Nz} is too small for {n_epoch} supplied epochs"
            )
        self.q_bar[:n_epoch] = epoch_means
        self.q_bar_valid[:n_epoch] = True
        self.n_used_z = n_epoch
        self.mask_invalid_emissions = True

    # ──────────────────────────────────────────────────────────────────
    # 核心：前向-后向算法 (Forward-Backward)
    # ──────────────────────────────────────────────────────────────────

    def _log_emission(self, q_seq: np.ndarray) -> np.ndarray:
        """
        计算所有时间步、所有 (z, x) 对的对数观测概率。

        Parameters
        ----------
        q_seq : [T, Dq]

        Returns
        -------
        log_obs : [T, Nz, Nx]
            log p(q_t | z_t=z, x=x) = -||q_t - q̄[z,x]||² / (2σ²) + const
        """
        T = q_seq.shape[0]
        # 广播: [T,1,1,Dq] - [1,Nz,Nx,Dq] -> [T,Nz,Nx,Dq]
        diff    = q_seq[:, None, None, :] - self.q_bar[None, :, :, :]
        log_obs = -0.5 * np.sum(diff**2, axis=-1) / self.sigma**2  # [T, Nz, Nx]
        if self.mask_invalid_emissions:
            log_obs = np.where(
                self.q_bar_valid[None, :, :], log_obs, -1e12
            )
        return log_obs

    def _log_emission_inputs_only(self, s_seq: np.ndarray) -> np.ndarray:
        """
        只使用输入 s_t 计算观测概率（用于测试时推断）。

        Parameters
        ----------
        s_seq : [T, N_IN]

        Returns
        -------
        log_obs_s : [T, Nz, Nx]
        """
        T = s_seq.shape[0]
        q_bar_s = self.q_bar[:, :, :N_IN]  # [Nz, Nx, N_IN]
        diff    = s_seq[:, None, None, :] - q_bar_s[None, :, :, :]  # [T, Nz, Nx, N_IN]
        log_obs = -0.5 * np.sum(diff**2, axis=-1) / self.sigma**2
        if self.mask_invalid_emissions:
            log_obs = np.where(
                self.q_bar_valid[None, :, :], log_obs, -1e12
            )
        return log_obs

    def forward_backward(self, q_seq: np.ndarray, c: int):
        """
        前向-后向算法，对任务 c 的一个 trial 执行精确贝叶斯推断。

        Parameters
        ----------
        q_seq : [T, Dq]   — 观测序列（输入 + 目标）
        c     : int        — 任务编号

        Returns
        -------
        gamma_zx : [T, Nz, Nx]
            后验 p(z_t=z, x | q_{1:T}, c)
        xi_ab    : [T-1, Nz, Nz]
            转移后验 p(z_t=a, z_{t+1}=b | q_{1:T}, c)，已对 x 边际化
        log_lik  : float
            对数似然 log p(q_{1:T} | c)
        """
        T = q_seq.shape[0]
        Nz, Nx = self.Nz, self.Nx

        log_obs    = self._log_emission(q_seq)           # [T, Nz, Nx]
        log_Lambda = np.log(self.Lambda[c] + 1e-300)     # [Nz, Nz] — Lambda[z', z]
        log_Pi     = np.log(self.Pi[c]     + 1e-300)     # [Nz]
        log_px     = -np.log(Nx)                         # 均匀先验 p(x)

        # ── 前向 (log scale) ─────────────────────────────────────
        # α[t, z, x] = p(q_{1:t}, z_t=z, x | c)   （未归一化）
        # 初始：α[0, z, x] = Π[z] * p(q_0 | z, x) * p(x)
        log_alpha = np.full((T, Nz, Nx), -np.inf)
        log_alpha[0] = log_Pi[:, None] + log_obs[0] + log_px  # [Nz, Nx]

        for t in range(1, T):
            # 预测步：Σ_{z_prev} Λ[z, z_prev] * α[t-1, z_prev, x]
            # log_Lambda[z, :, None] + log_alpha[t-1, None, :, :] → [Nz, Nz_prev, Nx]
            # logsumexp over axis=1 → [Nz, Nx]
            log_pred     = logsumexp(
                log_Lambda[:, :, None] + log_alpha[t-1, None, :, :], axis=1
            )                                              # [Nz, Nx]
            log_alpha[t] = log_pred + log_obs[t]          # [Nz, Nx]

        # 对数似然
        log_lik = logsumexp(log_alpha[T-1])

        # ── 后向 (log scale) ─────────────────────────────────────
        # β[t, z, x] = p(q_{t+1:T} | z_t=z, x, c)
        log_beta    = np.zeros((T, Nz, Nx))               # β[T-1] = 1
        for t in range(T - 2, -1, -1):
            # β[t, z, x] = Σ_{z'} Λ[z', z] * p(q_{t+1}|z',x) * β[t+1, z', x]
            # = Σ_{z'} over: log_Lambda.T[z, z'] + log_obs_and_beta[t+1, z', x]
            # log_Lambda.T[z, z'] 表示 log Λ[z', z]
            obs_beta     = log_obs[t + 1] + log_beta[t + 1]   # [Nz', Nx]
            # [Nz_curr, Nz_next, Nx]: log_Lambda.T[:,:,None] + obs_beta[None,:,:]
            log_beta[t]  = logsumexp(
                log_Lambda.T[:, :, None] + obs_beta[None, :, :], axis=1
            )                                              # [Nz, Nx]

        # ── 后验 γ(z, x, t) ─────────────────────────────────────
        log_gamma_zx = log_alpha + log_beta - log_lik      # [T, Nz, Nx]
        gamma_zx     = np.exp(log_gamma_zx)                # [T, Nz, Nx]

        # ── 转移后验 ξ(a, b, t) ─────────────────────────────────
        # p(z_t=a, z_{t+1}=b | q, c) = Σ_x α[t,a,x] * Λ[b,a] * obs[t+1,b,x] * β[t+1,b,x] / Z
        #
        # 向量化实现：
        # term[a, b, x] = log_alpha[t, a, x] + log_Lambda[b, a] + obs_beta[t+1, b, x] - log_lik
        # xi[t, a, b]  = Σ_x exp(term) = exp(logsumexp_x(term))
        xi_ab = np.zeros((T - 1, Nz, Nz))
        for t in range(T - 1):
            obs_beta_t1 = log_obs[t + 1] + log_beta[t + 1]  # [Nz_next, Nx]
            # log_alpha[t]: [Nz_curr, Nx] → 扩展为 [Nz_curr, 1, Nx]
            # log_Lambda.T: [Nz_curr, Nz_next] → 扩展为 [Nz_curr, Nz_next, 1]
            # obs_beta_t1:  [Nz_next, Nx] → 扩展为 [1, Nz_next, Nx]
            log_term = (
                log_alpha[t, :, None, :]        # [Nz_curr, 1, Nx]
                + log_Lambda.T[:, :, None]       # [Nz_curr, Nz_next, 1]
                + obs_beta_t1[None, :, :]        # [1, Nz_next, Nx]
                - log_lik
            )                                    # [Nz_curr, Nz_next, Nx]
            xi_ab[t] = np.exp(logsumexp(log_term, axis=2))  # [Nz_curr, Nz_next]

        return gamma_zx, xi_ab, log_lik

    # ──────────────────────────────────────────────────────────────────
    # 在线 EM 更新
    # ──────────────────────────────────────────────────────────────────

    def update(self, q_seq: np.ndarray, c: int) -> float:
        """
        对单个 trial 执行 K 次在线 EM 迭代。
        对应论文 Algorithm 1。

        Parameters
        ----------
        q_seq : [T, Dq]
        c     : int

        Returns
        -------
        log_lik : 当前参数下的对数似然
        """
        log_lik = -np.inf
        # Each inner EM iteration starts from the sufficient statistics stored
        # before this trial, as in Algorithm 1.  Reusing the already-updated
        # statistics here would count one trial multiple times.
        prev_S_obs = self.S_obs.copy()
        prev_S_cnt = self.S_cnt.copy()
        prev_S_trans = self.S_trans[c].copy()
        prev_S_init = self.S_init[c].copy()
        for _ in range(self.n_em_iter):
            gamma_zx, xi_ab, log_lik = self.forward_backward(q_seq, c)
            T = q_seq.shape[0]

            # ── E-step：计算当前 trial 的充分统计量 ────────────────
            # 观测统计量
            new_S_obs = np.einsum('tzx,td->zxd', gamma_zx, q_seq)   # [Nz, Nx, Dq]
            new_S_cnt = gamma_zx.sum(axis=0)                          # [Nz, Nx]

            # 转移统计量（对 t 求和）
            new_S_trans = xi_ab.sum(axis=0)          # [Nz_curr, Nz_next]

            # 初始状态统计量（对 x 边际化）
            new_S_init = gamma_zx[0].sum(axis=1)     # [Nz]

            # ── 在线更新充分统计量（指数遗忘）────────────────────
            # 论文公式 (22): Ŝ = (1 - η_stats) * S + new_stats
            self.S_obs          = (1 - self.eta_stats) * prev_S_obs + new_S_obs
            self.S_cnt          = (1 - self.eta_stats) * prev_S_cnt + new_S_cnt
            self.S_trans[c]     = (1 - self.eta_stats) * prev_S_trans + new_S_trans
            self.S_init[c]      = (1 - self.eta_stats) * prev_S_init + new_S_init

            # ── M-step：更新模型参数 ──────────────────────────────
            # 论文公式 (21): Θ = (1-η_params)*Θ_old + η_params * f(Ŝ)

            # 1. 观测均值 q̄[z, x] = S_obs[z,x] / S_cnt[z,x]
            denom = (self.S_cnt[:, :, None] + 1e-12)
            new_q_bar = self.S_obs / denom                    # [Nz, Nx, Dq]
            # 只更新已初始化且在当前 trial 中有后验质量的 (z, x) 对。
            # 旧版本只检查 ``q_bar_valid``，会把当前 trial 未访问的均值
            # 也向零拉近，逐步破坏已初始化的 emission means。
            visited = (new_S_cnt > 1e-3) & self.q_bar_valid
            update_mask = visited[:, :, None].astype(float)
            self.q_bar = (
                (1 - self.eta_params * update_mask) * self.q_bar
                + self.eta_params * update_mask * new_q_bar
            )

            # 2. 转移矩阵 Λ^c[b, a] = S_trans[a, b] / Σ_{b'} S_trans[a, b']
            #    其中 a=当前状态, b=下一状态
            #    S_trans[a, b] 已经是行索引=当前，列索引=下一
            denom_tr = self.S_trans[c].sum(axis=1, keepdims=True) + 1e-12  # [Nz, 1]
            # normalized[a, b] = p(z'=b | z=a)，但 Lambda 定义为 Lambda[b, a]
            new_Lambda_T = self.S_trans[c] / denom_tr          # [Nz_curr, Nz_next]，行为当前
            new_Lambda   = new_Lambda_T.T                       # [Nz_next, Nz_curr] = Lambda[b, a]
            self.Lambda[c] = ((1 - self.eta_params) * self.Lambda[c]
                              + self.eta_params * new_Lambda)

            # 3. 初始分布
            denom_pi  = self.S_init[c].sum() + 1e-12
            new_Pi    = self.S_init[c] / denom_pi
            self.Pi[c] = ((1 - self.eta_params) * self.Pi[c]
                          + self.eta_params * new_Pi)

        return log_lik

    # ──────────────────────────────────────────────────────────────────
    # Experimental initialization sketch (not equivalent to Appendix B.2)
    # ──────────────────────────────────────────────────────────────────

    def incremental_init(self, q_seq: np.ndarray, c: int) -> None:
        """
        对新 trial 的观测序列进行 K-means 聚类，将聚类中心
        分配给尚未初始化的 epoch 槽位。
        This early experiment is retained for study, but it does not implement
        all matching rules in Appendix B.2 and is not used by the default run.

        Parameters
        ----------
        q_seq : [T, Dq]
        c     : int  （当前任务编号，用于确定 x 槽位）
        """
        from sklearn.cluster import KMeans

        T = q_seq.shape[0]
        # 估计该 trial 中大约有多少个不同 epoch
        n_cl = min(max(2, T // 15), 5)

        km = KMeans(n_clusters=n_cl, n_init=5, random_state=42)
        km.fit(q_seq)
        centers = km.cluster_centers_  # [n_cl, Dq]

        # 简化方案：将当前任务映射到一个固定 x 槽位（论文中会尝试所有 x）
        x_slot = c % self.Nx

        for center in centers:
            # 检查该中心是否已经被某个已初始化的 (z, x) 覆盖
            if self.n_used_z > 0:
                dists = np.sum(
                    (self.q_bar[:self.n_used_z, x_slot, :] - center) ** 2,
                    axis=1
                )
                if dists.min() < 0.05:   # 相似度阈值
                    continue

            # 分配给新槽位
            if self.n_used_z < self.Nz:
                self.q_bar[self.n_used_z, x_slot]   = center
                self.q_bar_valid[self.n_used_z, x_slot] = True
                self.n_used_z += 1

    # ──────────────────────────────────────────────────────────────────
    # 推断接口
    # ──────────────────────────────────────────────────────────────────

    def infer_smoothing(self, q_seq: np.ndarray, c: int) -> np.ndarray:
        """
        训练时推断：p(z_t | q_{1:T}, c)，使用全序列（包含目标）。

        Returns
        -------
        p_z : [T, Nz]  — 上下文后验（对 x 边际化）
        """
        gamma_zx, _, _ = self.forward_backward(q_seq, c)
        return gamma_zx.sum(axis=2)   # [T, Nz]

    def infer_filtering(self, s_seq: np.ndarray, c: int) -> np.ndarray:
        """
        测试时推断：p(z_t | s_{1:t}, c)，仅使用已观测到的输入（因果）。
        对应论文中的 "test time inference"。

        Returns
        -------
        p_z : [T, Nz]  — 上下文滤波后验
        """
        T = s_seq.shape[0]
        Nz, Nx = self.Nz, self.Nx

        log_obs_s  = self._log_emission_inputs_only(s_seq)  # [T, Nz, Nx]
        log_Lambda = np.log(self.Lambda[c] + 1e-300)
        log_Pi     = np.log(self.Pi[c]     + 1e-300)
        log_px     = -np.log(Nx)

        log_alpha = log_Pi[:, None] + log_obs_s[0] + log_px  # [Nz, Nx]
        p_z       = np.zeros((T, Nz))

        for t in range(T):
            # 归一化并对 x 边际化
            log_alpha_norm = log_alpha - logsumexp(log_alpha)
            p_z[t] = np.exp(logsumexp(log_alpha_norm, axis=1))  # [Nz]

            if t < T - 1:
                # 预测下一时刻
                log_pred  = logsumexp(
                    log_Lambda[:, :, None] + log_alpha[None, :, :], axis=1
                )
                log_alpha = log_pred + log_obs_s[t + 1]

        return p_z   # [T, Nz]

    # ──────────────────────────────────────────────────────────────────
    # 评估工具
    # ──────────────────────────────────────────────────────────────────

    def log_likelihood(self, q_seq: np.ndarray, c: int) -> float:
        """计算单 trial 的对数似然（用于监控学习进度）。"""
        _, _, ll = self.forward_backward(q_seq, c)
        return ll


# ──────────────────────────────────────────────
# 快速测试
# ──────────────────────────────────────────────
if __name__ == '__main__':
    from tasks import TaskGenerator, TASK_NAMES, TASK2IDX

    rng = np.random.default_rng(0)
    gen = TaskGenerator()
    tm  = TaskModel(Nz=12, Nx=8, Nc=6, n_em_iter=3)

    # 用真实均值初始化（实际训练中使用 incremental_init）
    tm.q_bar[:N_EPOCHS] = gen.epoch_means   # [N_EPOCHS, Nx, Dq]
    tm.q_bar_valid[:N_EPOCHS] = True
    tm.n_used_z = N_EPOCHS

    # 测试 DelayPro 上的推断
    task = 'DelayPro'
    c    = TASK2IDX[task]
    inp, tgt, z_true, x, msk = gen.sample_trial(task)
    q_seq = np.concatenate([inp, tgt], axis=1)

    ll = tm.log_likelihood(q_seq, c)
    print(f'Log-likelihood ({task}): {ll:.2f}')

    p_z_smooth = tm.infer_smoothing(q_seq, c)
    p_z_filter = tm.infer_filtering(inp, c)
    print(f'Smoothing p_z shape: {p_z_smooth.shape}  (max epoch: {p_z_smooth.argmax(axis=1)[:5]})')
    print(f'Filtering p_z shape: {p_z_filter.shape}  (max epoch: {p_z_filter.argmax(axis=1)[:5]})')
