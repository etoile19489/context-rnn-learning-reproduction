"""Training loop for the educational ContextRNN reproduction.

对应论文 Section 4.2 及附录 C.2

训练流程（每个任务 c）：
  1. 对一批 trials 运行 TaskModel 的增量 EM（What 系统）
  2. 用 infer_smoothing 得到 p_t(z)
  3. 用 BPTT 计算梯度，Adam 更新 ContextRNN（How 系统）
  4. 任务结束后对已使用的上下文应用学习率衰减

训练规模（论文附录 C.2）：
  - batch_size = 256 trials
  - 每个任务 1000 batches
  - lr = 0.001，lr_decay = 0.5
"""

import numpy as np
import time
from tasks import TaskGenerator
from task_model import TaskModel
from context_rnn import ContextRNN


# ——— 默认超参数（论文附录 C.1, C.2）———————————————————————————————————
DEFAULT_CFG = dict(
    # 任务顺序
    task_order    = ['DelayPro', 'DelayAnti', 'MemoryPro', 'MemoryAnti', 'DMPro', 'DMAnti'],
    # 训练规模
    n_batches_per_task = 1000,   # 每个任务训练批次数
    batch_size         = 256,    # 每批 trial 数
    # ContextRNN 结构
    Nz     = 12,
    rank   = 3,
    n_hid  = 256,
    # 优化
    lr           = 1e-3,
    lr_decay     = 0.5,          # 任务切换后对已用上下文的学习率衰减
    weight_decay = 1e-5,
    # RNN 动力学
    alpha   = 0.1,
    sigma_r = 0.05,
    # TaskModel
    eta_stats  = 0.9,
    eta_params = 0.5,
    n_em_iter  = 3,
    Nx         = 8,
    # ``oracle`` isolates the RNN path by using known synthetic emission means.
    # It does not reproduce the paper's unsupervised incremental initialization.
    context_init = 'oracle',
    # 评估
    n_test_trials = 200,
    eval_every    = 50,          # 每 N 批次评估一次
    # 随机种子
    seed = 0,
)


# ------------------------------------------------------------------ #
# 评估（改进版本）
# ------------------------------------------------------------------ #
def evaluate_strict(task_name, task_idx, task_model, rnn, gen, n_trials=200):
    """
    严格模式评估：检查非响应期、响应门和角度精度

    标准（论文附录C.3）：
    1. 非响应期第三维输出保持 < 0.5
    2. 响应期第三维输出 > 0.5
    3. 响应期每一步的角度误差 < π/10

    返回: dict with 'loss', 'acc', 'acc_strict'
    """
    losses = []
    correct_simple = 0
    correct_strict = 0

    for _ in range(n_trials):
        s, y, z_true, x, masks = gen.sample_trial(task_name)
        pt = task_model.infer_filtering(s, c=task_idx)

        y_hat, _ = rnn.forward(s, pt, add_noise=False)
        loss = rnn.mse_loss(y_hat, y, masks)
        losses.append(loss)

        resp_mask = (masks > 0.5)
        if resp_mask.sum() == 0:
            continue

        # ─── 简单模式：只检查响应期角度 ───
        y_resp = y_hat[resp_mask][:, :2]
        y_tgt_resp = y[resp_mask][:, :2]
        angle_pred = np.arctan2(y_resp[:, 1], y_resp[:, 0])
        angle_tgt = np.arctan2(y_tgt_resp[:, 1], y_tgt_resp[:, 0])
        angle_err = np.abs(np.angle(np.exp(1j * (angle_pred - angle_tgt))))

        angle_ok = np.all(angle_err < np.pi / 10)
        if angle_ok:
            correct_simple += 1

        # ─── 严格模式：还要检查fixation ───
        fix_mask = ~resp_mask
        fix_ok = True
        if fix_mask.sum() > 0:
            fix_ok = np.all(y_hat[fix_mask, 2] < 0.5)

        response_ok = np.all(y_hat[resp_mask, 2] > 0.5)

        if fix_ok and response_ok and angle_ok:
            correct_strict += 1

    avg_loss = float(np.mean(losses))
    acc_simple = correct_simple / n_trials
    acc_strict = correct_strict / n_trials

    return {
        'loss': avg_loss,
        'acc': acc_simple,
        'acc_strict': acc_strict,
    }


def evaluate_all_tasks(task_names, current_task_idx, task_model, rnn, gen, n_trials=200):
    """
    多任务评估矩阵：在所有已学过的task上测试

    返回:
    {
        'PRO_D': {'loss': ..., 'acc': ..., 'acc_strict': ...},
        'ANTI_M': {...},
        ...
    }
    """
    results = {}
    for task_idx, task_name in enumerate(task_names):
        if task_idx <= current_task_idx:  # 只评估已学过的任务
            results[task_name] = evaluate_strict(
                task_name, task_idx, task_model, rnn, gen, n_trials
            )
    return results


# ------------------------------------------------------------------ #
# 主训练函数
# ------------------------------------------------------------------ #
def train(cfg=None, verbose=True):
    if cfg is None:
        cfg = DEFAULT_CFG.copy()

    np.random.seed(cfg['seed'])
    rng = np.random.default_rng(cfg['seed'])

    task_order = cfg['task_order']
    Nc         = len(task_order)

    gen = TaskGenerator(rng=rng)
    task_model = TaskModel(
        Nz       = cfg['Nz'],
        Nx       = cfg['Nx'],
        Nc       = Nc,
        sigma    = 0.05,
        eta_stats  = cfg['eta_stats'],
        eta_params = cfg['eta_params'],
        n_em_iter  = cfg['n_em_iter'],
    )
    rnn = ContextRNN(
        n_hid  = cfg['n_hid'],
        Nz     = cfg['Nz'],
        rank   = cfg['rank'],
        alpha  = cfg['alpha'],
        sigma_r= cfg['sigma_r'],
        seed   = cfg['seed'],
    )

    context_init = cfg.get('context_init', 'oracle')
    if context_init == 'oracle':
        task_model.initialize_from_epoch_means(gen.epoch_means)
    elif context_init == 'none':
        pass
    else:
        raise ValueError(
            "context_init must be 'oracle' or 'none'; the paper's dynamic "
            "incremental initialization is not implemented in this project"
        )

    # lr_scale[z]: 对每个上下文维护的学习率缩放
    lr_scale = np.ones(cfg['Nz'])

    # ✨ 改进：更详细的历史追踪
    history = {
        'task_order': task_order,
        'config': cfg.copy(),
        'timestamp': time.strftime('%Y%m%d_%H%M%S'),
        'train_loss': [],
        'eval': {},        # task_name -> list of dicts
    }
    for tn in task_order:
        history['eval'][tn] = []

    global_batch = 0

    for c_idx, task_name in enumerate(task_order):
        context_usage = np.zeros(cfg['Nz'])
        if verbose:
            print(f"\n{'='*60}")
            print(f"任务 {c_idx+1}/{Nc}: {task_name}")
            print(f"{'='*60}")

        t0 = time.time()
        for batch_i in range(cfg['n_batches_per_task']):
            # ——— 采样一批 trials ————————————————————————————
            batch_losses = []
            batch_grads  = {k: np.zeros_like(getattr(rnn, k))
                            for k in ['U','V','Win','bin','Wout','bout']}

            for _ in range(cfg['batch_size']):
                s, y, z_true, x, masks = gen.sample_trial(task_name)
                q = np.concatenate([s, y], axis=-1)

                # ——— What 系统：增量 EM ——————————————————————
                task_model.update(q, c=c_idx)

                # ——— 训练推断：smoothing（用全序列 q）———————
                pt = task_model.infer_smoothing(q, c=c_idx)   # [T, Nz]
                context_usage += pt.sum(axis=0)

                # ——— How 系统：BPTT ———————————————————————————
                loss, grads = rnn.backward(s, pt, y, masks,
                                           clip_grad=5.0)
                batch_losses.append(loss)
                for k in batch_grads:
                    batch_grads[k] += grads[k] / cfg['batch_size']

            # ——— Adam 更新 ————————————————————————————————
            rnn.adam_step(batch_grads,
                          lr=cfg['lr'],
                          lr_scale=lr_scale,
                          weight_decay=cfg['weight_decay'])

            avg_loss = float(np.mean(batch_losses))
            history['train_loss'].append({
                'batch_id': batch_i,
                'global_batch': global_batch,
                'task_idx': c_idx,
                'task_name': task_name,
                'loss': avg_loss
            })

            # ——— 周期性评估（改进版本）————————————————————————————————
            if (batch_i + 1) % cfg['eval_every'] == 0:
                eval_results = {}
                for eval_c, eval_task in enumerate(task_order):
                    # 只评估已见过的任务
                    if eval_c > c_idx:
                        continue
                    eval_results[eval_task] = evaluate_strict(
                        eval_task, eval_c, task_model, rnn, gen,
                        n_trials=cfg['n_test_trials'])

                # 保存到历史
                for tn, res in eval_results.items():
                    history['eval'][tn].append({
                        'batch_id': batch_i,
                        'global_batch': global_batch,
                        'results': res
                    })

                if verbose:
                    elapsed = time.time() - t0
                    pct = (batch_i + 1) / cfg['n_batches_per_task'] * 100
                    print(f"  [{pct:5.1f}%] batch {batch_i+1:4d}/{cfg['n_batches_per_task']} "
                          f"| loss={avg_loss:.4f} | {elapsed:.1f}s", flush=True)
                    for tn, res in eval_results.items():
                        if tn in eval_results:
                            r = res
                            print(f"       → {tn:12s}: loss={r['loss']:.4f}, "
                                  f"acc={r['acc']:.1%}, acc_strict={r['acc_strict']:.1%}", flush=True)
                    t0 = time.time()
            else:
                # 更频繁的进度输出（不评估时每20个batch输出一次）
                if verbose and (batch_i + 1) % max(1, cfg['eval_every'] // 2) == 0:
                    elapsed = time.time() - t0
                    pct = (batch_i + 1) / cfg['n_batches_per_task'] * 100
                    print(f"  [{pct:5.1f}%] batch {batch_i+1:4d}... loss={avg_loss:.4f}", flush=True)

            global_batch += 1

        # ——— 任务结束：对已使用上下文应用 lr 衰减 ————————————
        usage_prob = context_usage / (context_usage.sum() + 1e-12)
        decay_scale = np.ones(cfg['Nz'])
        decay_scale[usage_prob > 1e-3] = cfg['lr_decay']
        lr_scale = np.minimum(lr_scale, decay_scale)
        if verbose:
            used = np.sum(decay_scale < 1.0)
            print(f"  任务 {task_name} 完成，对 {used} 个上下文应用 lr 衰减 "
                  f"(scale={cfg['lr_decay']})")

    if verbose:
        print("\n" + "="*60)
        print("训练完成！最终测试结果：")
        print("="*60)
        for eval_c, eval_task in enumerate(task_order):
            res = evaluate_strict(
                eval_task, eval_c, task_model, rnn, gen,
                n_trials=cfg['n_test_trials'])
            print(f"  {eval_task:12s}: loss={res['loss']:.4f}, "
                  f"acc={res['acc']:.3f}, acc_strict={res['acc_strict']:.3f}")

    return task_model, rnn, history


# ------------------------------------------------------------------ #
# 绘图
# ------------------------------------------------------------------ #
def plot_history(history, save_path=None):
    """绘制训练曲线（图 4f 风格）"""
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches

    task_order = history['task_order']
    colors = plt.cm.tab10(np.linspace(0, 1, len(task_order)))
    color_map = {t: colors[i] for i, t in enumerate(task_order)}

    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)

    # 上：log test loss
    ax1 = axes[0]
    for task_name, evals in history['eval'].items():
        if not evals:
            continue
        xs   = [e[0] for e in evals]
        loss = [np.log(e[1] + 1e-8) for e in evals]
        ax1.plot(xs, loss, color=color_map[task_name], label=task_name, lw=1.5)
    ax1.set_ylabel('log test loss')
    ax1.legend(fontsize=7, ncol=3)
    ax1.set_title('ContextRNN Continual Learning (Fig. 4f style)')

    # bottom: test performance
    ax2 = axes[1]
    for task_name, evals in history['eval'].items():
        if not evals:
            continue
        xs   = [e[0] for e in evals]
        accs = [e[2] for e in evals]
        ax2.plot(xs, accs, color=color_map[task_name], label=task_name, lw=1.5)
    ax2.set_ylabel('test accuracy')
    ax2.set_xlabel('total batches')
    ax2.set_ylim(-0.05, 1.1)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"图像已保存至 {save_path}")
    else:
        plt.show()
    return fig
