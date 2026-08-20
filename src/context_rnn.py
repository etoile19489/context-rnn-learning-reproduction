"""Educational NumPy implementation of the paper's "how" system.

对应论文 Section 4.1 及附录 C.1

RNN 动力学（论文公式 1, 2）：
    h_t = (1-α) h_{t-1} + α [W^rec φ(h_{t-1}) + W^in s_t + b^in + noise]
    ŷ_t = W^out φ(h_t) + b^out

上下文调制（论文公式 3-5）：
    W^rec = Σ_z p_t(z) · U_z V_z^T
    W^in  = Σ_z p_t(z) · W^in_z
    b^in  = Σ_z p_t(z) · b^in_z
    W^out = Σ_z p_t(z) · W^out_z
    b^out = Σ_z p_t(z) · b^out_z
"""

import numpy as np
from tasks import N_IN, N_OUT


def relu(x):
    return np.maximum(0.0, x)

def relu_grad(x):
    return (x > 0).astype(np.float64)


class ContextRNN:
    """
    纯 NumPy 上下文调制低秩 RNN，内置 Adam + BPTT。

    Parameters
    ----------
    n_in, n_hid, n_out : 维度
    Nz   : 上下文数量（12）
    rank : 低秩秩（3）
    alpha: 时间常数（0.1）
    sigma_r: 循环噪声（0.05）
    seed : 随机种子
    """

    def __init__(self, n_in=N_IN, n_hid=256, n_out=N_OUT,
                 Nz=12, rank=3, alpha=0.1, sigma_r=0.05, seed=0):
        self.n_in    = n_in
        self.N       = n_hid
        self.n_out   = n_out
        self.Nz      = Nz
        self.rank    = rank
        self.alpha   = alpha
        self.sigma_r = sigma_r
        self.noise_scale = np.sqrt(2.0 / alpha) * sigma_r

        rng = np.random.default_rng(seed)
        self.rng = rng
        sc  = 0.1

        self.U    = rng.normal(0, sc, (Nz, n_hid, rank))
        self.V    = rng.normal(0, sc, (Nz, n_hid, rank))
        self.Win  = rng.normal(0, sc, (Nz, n_hid, n_in))
        self.bin  = np.zeros((Nz, n_hid))
        self.Wout = rng.normal(0, sc, (Nz, n_out, n_hid))
        self.bout = np.zeros((Nz, n_out))

        self._init_adam()

    def _param_names(self):
        return ['U', 'V', 'Win', 'bin', 'Wout', 'bout']

    def _init_adam(self, beta1=0.9, beta2=0.999, eps=1e-8):
        self._beta1 = beta1
        self._beta2 = beta2
        self._eps   = eps
        self._step  = {n: 0 for n in self._param_names()}
        self._m  = {n: np.zeros_like(getattr(self, n)) for n in self._param_names()}
        self._v  = {n: np.zeros_like(getattr(self, n)) for n in self._param_names()}

    # ------------------------------------------------------------------ #
    # 有效权重
    # ------------------------------------------------------------------ #
    def _effective_io_weights(self, pt):
        """Return context-weighted input and output parameters."""
        Win_eff  = np.einsum('tz,zni->tni', pt, self.Win)
        bin_eff  = np.einsum('tz,zn->tn',   pt, self.bin)
        Wout_eff = np.einsum('tz,zon->ton', pt, self.Wout)
        bout_eff = np.einsum('tz,zo->to',   pt, self.bout)
        return Win_eff, bin_eff, Wout_eff, bout_eff

    def _recurrent_drive(self, phi_h, p_t):
        """Compute sum_z p(z) U_z V_z^T phi(h), matching paper Eq. (3)."""
        projected = np.einsum('znr,n->zr', self.V, phi_h)
        per_context = np.einsum('znr,zr->zn', self.U, projected)
        return np.einsum('z,zn->n', p_t, per_context)

    # ------------------------------------------------------------------ #
    # 前向传播
    # ------------------------------------------------------------------ #
    def forward(self, s_seq, pt, h0=None, add_noise=False):
        """
        s_seq : [T, n_in]
        pt    : [T, Nz]
        返回  : y_hat[T, n_out], hs[T+1, N]
        """
        T = s_seq.shape[0]
        if h0 is None:
            h0 = np.zeros(self.N)

        Win_eff, bin_eff, Wout_eff, bout_eff = self._effective_io_weights(pt)

        hs    = np.zeros((T + 1, self.N))
        hs[0] = h0
        y_hat = np.zeros((T, self.n_out))

        for t in range(T):
            phi_prev = relu(hs[t])
            rec   = self._recurrent_drive(phi_prev, pt[t])
            inp   = Win_eff[t] @ s_seq[t] + bin_eff[t]
            noise = (
                self.noise_scale * self.rng.standard_normal(self.N)
                if add_noise else 0.0
            )
            hs[t+1] = (1 - self.alpha) * hs[t] + self.alpha * (rec + inp + noise)
            y_hat[t] = Wout_eff[t] @ relu(hs[t+1]) + bout_eff[t]

        return y_hat, hs

    # ------------------------------------------------------------------ #
    # 损失（加权 MSE，论文附录 C.3）
    # ------------------------------------------------------------------ #
    @staticmethod
    def mse_loss(y_hat, y_target, masks):
        w = masks.reshape(len(masks), -1)   # [T,1] 广播兼容
        return np.mean(w * (y_hat - y_target) ** 2)

    # ------------------------------------------------------------------ #
    # BPTT 反向传播
    # ------------------------------------------------------------------ #
    def backward(self, s_seq, pt, y_target, masks,
                 h0=None, add_noise=False, clip_grad=5.0):
        """
        前向 + BPTT，返回 (loss, grads_dict)。
        grads_dict keys: U, V, Win, bin, Wout, bout
        """
        T     = s_seq.shape[0]
        alpha = self.alpha

        # ——— 前向 ——————————————————————————————————————————
        if h0 is None:
            h0 = np.zeros(self.N)
        Win_eff, bin_eff, Wout_eff, bout_eff = self._effective_io_weights(pt)

        hs    = np.zeros((T + 1, self.N))
        hs[0] = h0
        y_hat = np.zeros((T, self.n_out))

        for t in range(T):
            phi_prev = relu(hs[t])
            rec   = self._recurrent_drive(phi_prev, pt[t])
            inp   = Win_eff[t] @ s_seq[t] + bin_eff[t]
            hs[t+1] = (1 - alpha) * hs[t] + alpha * (rec + inp)
            y_hat[t] = Wout_eff[t] @ relu(hs[t+1]) + bout_eff[t]

        # ——— 损失 ——————————————————————————————————————————
        # masks 可为 [T] 或 [T,n_out]，统一广播
        m = masks.reshape(T, -1)                     # [T,1] 或 [T,n_out]
        err    = m * (y_hat - y_target)              # [T, n_out]
        n_elem = m.sum() * self.n_out + 1e-12
        loss   = np.sum(m * (y_hat - y_target)**2) / n_elem
        dy_hat = 2.0 * err / n_elem                  # dL/d(y_hat)

        # ——— 初始化梯度 ————————————————————————————————————
        dU    = np.zeros_like(self.U)
        dV    = np.zeros_like(self.V)
        dWin  = np.zeros_like(self.Win)
        dbin  = np.zeros_like(self.bin)
        dWout = np.zeros_like(self.Wout)
        dbout = np.zeros_like(self.bout)
        # dh_next: dL/d(hs[t+1]) coming from hs[t+2] (in h-space)
        dh_next = np.zeros(self.N)

        # ——— BPTT ——————————————————————————————————————————
        # 约定: hs[t+1] = (1-α)*hs[t] + α*(U V^T φ(hs[t]) + Win s_t + bin)
        #       y_hat[t] = Wout φ(hs[t+1]) + bout
        for t in reversed(range(T)):
            phi_t1   = relu(hs[t+1])          # φ(hs[t+1])
            g_phi_t1 = relu_grad(hs[t+1])     # φ'(hs[t+1])

            # ① dL/d(hs[t+1]) = dL/d(φ(hs[t+1]))*φ' + dh_next
            d_phi_out = Wout_eff[t].T @ dy_hat[t]          # [N]
            dh_t1 = d_phi_out * g_phi_t1 + dh_next         # dL/d(hs[t+1])

            # 输出参数梯度
            for z in range(self.Nz):
                dWout[z] += pt[t, z] * np.outer(dy_hat[t], phi_t1)
                dbout[z] += pt[t, z] * dy_hat[t]

            # ② d/d(rec+inp) = α * dh_t1
            d_ri = alpha * dh_t1

            # rec = sum_z p_t(z) U_z V_z^T φ(hs[t])
            phi_t  = relu(hs[t])

            for z in range(self.Nz):
                v_phi = self.V[z].T @ phi_t
                u_grad = np.outer(d_ri, v_phi)
                v_grad = np.outer(phi_t, self.U[z].T @ d_ri)
                dU[z]   += pt[t, z] * u_grad
                dV[z]   += pt[t, z] * v_grad
                dWin[z] += pt[t, z] * np.outer(d_ri, s_seq[t])
                dbin[z] += pt[t, z] * d_ri

            # ③ dL/d(hs[t]) from hs[t+1]
            rec_back = np.zeros(self.N)
            for z in range(self.Nz):
                rec_back += pt[t, z] * (
                    self.V[z] @ (self.U[z].T @ dh_t1)
                )
            dh_next = ((1 - alpha) * dh_t1
                       + alpha * relu_grad(hs[t]) * rec_back)

        # ——— 梯度裁剪 ——————————————————————————————————————
        grads = {'U': dU, 'V': dV, 'Win': dWin, 'bin': dbin,
                 'Wout': dWout, 'bout': dbout}
        total_norm = np.sqrt(sum(np.sum(g**2) for g in grads.values()))
        if total_norm > clip_grad:
            for k in grads:
                grads[k] *= clip_grad / total_norm

        return loss, grads

    # ------------------------------------------------------------------ #
    # Adam 参数更新
    # ------------------------------------------------------------------ #
    def adam_step(self, grads, lr=1e-3, lr_scale=None, weight_decay=1e-5):
        """
        lr_scale : [Nz] 各上下文的学习率缩放（已学习上下文减速）
        """
        if lr_scale is None:
            lr_scale = np.ones(self.Nz)

        for name in self._param_names():
            param = getattr(self, name)
            g     = grads[name].copy()

            # 按上下文缩放梯度（第 0 轴为 Nz）
            sc = lr_scale.reshape([self.Nz] + [1] * (param.ndim - 1))
            g  *= sc

            # L2 正则
            g += weight_decay * param

            self._step[name] += 1
            t = self._step[name]
            self._m[name] = self._beta1 * self._m[name] + (1 - self._beta1) * g
            self._v[name] = self._beta2 * self._v[name] + (1 - self._beta2) * g**2
            m_hat = self._m[name] / (1 - self._beta1**t)
            v_hat = self._v[name] / (1 - self._beta2**t)
            setattr(self, name, param - lr * m_hat / (np.sqrt(v_hat) + self._eps))

    # ------------------------------------------------------------------ #
    # 工具：获取学习率衰减掩码
    # ------------------------------------------------------------------ #
    def get_lr_scale(self, task_model, c, threshold=1e-3, decay=0.5):
        """
        任务 c 训练结束后，对高使用概率上下文应用 lr 衰减（论文附录 C.2）。
        返回 [Nz] 的缩放向量。
        """
        scale = np.ones(self.Nz)
        Pi_c  = task_model.Pi[c]
        Pi_c  = Pi_c / (Pi_c.sum() + 1e-12)
        scale[Pi_c > threshold] = decay
        return scale
