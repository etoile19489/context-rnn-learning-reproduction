"""Synthetic cognitive tasks used by the educational reproduction.

The task family follows Section 3.2 and Appendix A.2 of Shan, Minni and
Duncker (2025).  This is an independent, simplified generator rather than a
copy of the authors' implementation.
"""

import numpy as np

# ──────────────────────────────────────────────
# 全局常量
# ──────────────────────────────────────────────
TASK_NAMES = ['DelayPro', 'DelayAnti', 'MemoryPro', 'MemoryAnti', 'DMPro', 'DMAnti']
TASK2IDX   = {t: i for i, t in enumerate(TASK_NAMES)}

EPOCH_NAMES = ['F', 'S', 'RP', 'RA', 'M', 'RM_P', 'RM_A', 'SDM', 'RDM_P', 'RDM_A']
EPOCH2IDX   = {e: i for i, e in enumerate(EPOCH_NAMES)}
N_EPOCHS    = len(EPOCH_NAMES)   # 10

# 每个任务的 epoch 序列 (Table 1)
TASK_EPOCH_SEQ = {
    'DelayPro':   ['F', 'S', 'RP'],
    'DelayAnti':  ['F', 'S', 'RA'],
    'MemoryPro':  ['F', 'S', 'M', 'RM_P'],
    'MemoryAnti': ['F', 'S', 'M', 'RM_A'],
    'DMPro':      ['F', 'SDM', 'RDM_P'],
    'DMAnti':     ['F', 'SDM', 'RDM_A'],
}

# Response epochs（loss权重=1.0, 其余=0.2）
RESPONSE_EPOCHS = {'RP', 'RA', 'RM_P', 'RM_A', 'RDM_P', 'RDM_A'}

N_IN  = 5   # 输入维度 s_t
N_OUT = 3   # 输出维度 y_t
N_Q   = N_IN + N_OUT  # 观测 q_t = [s_t, y_t] 的维度


def build_epoch_means(Nx: int = 8) -> np.ndarray:
    """
    预计算所有 epoch z 和 trial variable x 的观测均值。
    返回形状为 [N_EPOCHS, Nx, N_Q] 的数组。

    对应论文附录 A.2 中的表格：
        s̄_{z,x} ∈ R^5,  ȳ_{z,x} ∈ R^3
    """
    # 方向角: x=0→0, x=1→π/4, ..., x=7→7π/4
    thetas = np.array([k * np.pi / 4 for k in range(Nx)])

    # DM 任务的刺激强度对 (γ, γ') —— 8 种组合
    dm_pairs = [
        (0.5, 1.0), (1.0, 2.0), (0.5, 2.0), (0.2, 1.5),
        (1.0, 0.5), (2.0, 1.0), (2.0, 0.5), (1.5, 0.2),
    ]

    means = np.zeros((N_EPOCHS, Nx, N_Q))  # 默认全0（F 和 M epoch）

    for x in range(Nx):
        th      = thetas[x]
        g, gp   = dm_pairs[x]

        # ── S epoch（刺激呈现）──────────────────────────
        z = EPOCH2IDX['S']
        means[z, x, :N_IN] = [np.cos(th), np.sin(th), 0, 0, 0]

        # ── RP（向刺激方向作答）─────────────────────────
        z = EPOCH2IDX['RP']
        means[z, x, :N_IN] = [np.cos(th), np.sin(th), 0, 0, 1]
        means[z, x, N_IN:] = [np.cos(th), np.sin(th), 1]

        # ── RA（向反方向作答）──────────────────────────
        z = EPOCH2IDX['RA']
        means[z, x, :N_IN] = [np.cos(th), np.sin(th), 0, 0, 1]
        means[z, x, N_IN:] = [-np.cos(th), -np.sin(th), 1]

        # ── M epoch（记忆维持，观测为零）─── 已初始化为 0

        # ── RM_P（向记忆刺激方向作答）──────────────────
        z = EPOCH2IDX['RM_P']
        means[z, x, :N_IN] = [0, 0, 0, 0, 1]
        means[z, x, N_IN:] = [np.cos(th), np.sin(th), 1]

        # ── RM_A（向记忆刺激反方向作答）────────────────
        z = EPOCH2IDX['RM_A']
        means[z, x, :N_IN] = [0, 0, 0, 0, 1]
        means[z, x, N_IN:] = [-np.cos(th), -np.sin(th), 1]

        # ── SDM（决策刺激）─────────────────────────────
        z = EPOCH2IDX['SDM']
        means[z, x, :N_IN] = [g, 0, gp * np.cos(np.pi), gp * np.sin(np.pi), 1]
        means[z, x, N_IN:] = [1, 0, 0]

        # ── RDM_P（向强度较大刺激方向作答）────────────
        z = EPOCH2IDX['RDM_P']
        phi_p = 0.0 if g > gp else np.pi
        means[z, x, :N_IN] = [g, 0, gp * np.cos(np.pi), gp * np.sin(np.pi), 1]
        means[z, x, N_IN:] = [np.cos(phi_p), np.sin(phi_p), 1]

        # ── RDM_A（向强度较小刺激方向作答）────────────
        z = EPOCH2IDX['RDM_A']
        phi_a = np.pi if g > gp else 0.0
        means[z, x, :N_IN] = [g, 0, gp * np.cos(np.pi), gp * np.sin(np.pi), 1]
        means[z, x, N_IN:] = [np.cos(phi_a), np.sin(phi_a), 1]

    return means  # [N_EPOCHS, Nx, N_Q]


class TaskGenerator:
    """
    生成认知任务试次（trial）的工具类。

    每个 trial 由多个 epoch 组成，每个 epoch 持续时间随机。
    输入/输出根据 epoch 均值加 Gaussian 噪声生成。
    """

    def __init__(self, Nx: int = 8, noise_std: float = 0.05,
                 min_dur: int = 5, max_dur: int = 25,
                 seed: int = None, rng=None):
        self.Nx        = Nx
        self.noise_std = noise_std
        self.min_dur   = min_dur
        self.max_dur   = max_dur
        self.rng       = rng if rng is not None else np.random.default_rng(seed)
        # 预计算观测均值 q̄_{z,x}
        self.epoch_means = build_epoch_means(Nx)  # [N_EPOCHS, Nx, N_Q]

    def sample_trial(self, task_name: str):
        """
        采样一个试次。

        Returns
        -------
        inputs  : [T, N_IN]   — 输入序列 s_{1:T}
        targets : [T, N_OUT]  — 目标响应 y_{1:T}
        z_ids   : [T]         — 真实 epoch 标签（用于评估，不输入模型）
        x       : int         — trial variable（刺激条件）
        masks   : [T]         — 损失权重（响应期=1.0，其余=0.2）
        """
        x = int(self.rng.integers(self.Nx))
        inputs_list, targets_list, z_ids, masks = [], [], [], []

        for ep in TASK_EPOCH_SEQ[task_name]:
            dur    = int(self.rng.integers(self.min_dur, self.max_dur + 1))
            z      = EPOCH2IDX[ep]
            q_mean = self.epoch_means[z, x]          # [N_Q]
            s_mean = q_mean[:N_IN]
            y_mean = q_mean[N_IN:]
            w      = 1.0 if ep in RESPONSE_EPOCHS else 0.2

            # 加高斯噪声
            inputs_list.append(
                s_mean + self.noise_std * self.rng.standard_normal((dur, N_IN))
            )
            targets_list.append(
                y_mean + self.noise_std * self.rng.standard_normal((dur, N_OUT))
            )
            z_ids.extend([z] * dur)
            masks.extend([w] * dur)

        return (
            np.concatenate(inputs_list,  axis=0),   # [T, N_IN]
            np.concatenate(targets_list, axis=0),   # [T, N_OUT]
            np.array(z_ids, dtype=int),             # [T]
            x,
            np.array(masks),                        # [T]
        )

    def sample_batch(self, task_name: str, batch_size: int):
        """
        采样一批 trial，用零填充到相同长度。

        Returns
        -------
        inputs  : [B, T_max, N_IN]
        targets : [B, T_max, N_OUT]
        masks   : [B, T_max]
        lengths : list of int  — 每个 trial 的真实长度
        """
        trials = [self.sample_trial(task_name) for _ in range(batch_size)]
        T_max  = max(t[0].shape[0] for t in trials)
        B      = batch_size

        inp_arr = np.zeros((B, T_max, N_IN))
        tgt_arr = np.zeros((B, T_max, N_OUT))
        msk_arr = np.zeros((B, T_max))
        lengths = []

        for i, (inp, tgt, _, _, msk) in enumerate(trials):
            T = inp.shape[0]
            inp_arr[i, :T] = inp
            tgt_arr[i, :T] = tgt
            msk_arr[i, :T] = msk
            lengths.append(T)

        return inp_arr, tgt_arr, msk_arr, lengths


# ──────────────────────────────────────────────
# 简单测试
# ──────────────────────────────────────────────
if __name__ == '__main__':
    gen = TaskGenerator()
    for task in TASK_NAMES:
        inp, tgt, zids, x, msk = gen.sample_trial(task)
        print(f'{task:12s}  T={inp.shape[0]:3d}  x={x}  '
              f'epochs={[EPOCH_NAMES[z] for z in zids[::max(1,inp.shape[0]//4)]][:4]}')
    print('\nBatch sample:')
    inp_b, tgt_b, msk_b, lens = gen.sample_batch('MemoryPro', batch_size=4)
    print(f'  inputs.shape={inp_b.shape}, lengths={lens}')
