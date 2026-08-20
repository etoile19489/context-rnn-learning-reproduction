"""
analysis.py — 性能分析工具

计算论文关键指标和生成分析报告
"""

import numpy as np


def compute_final_metrics(history):
    """
    计算最终性能指标（可向导师汇报）

    返回:
    {
        'per_task_accuracy': {...},
        'per_task_accuracy_strict': {...},
        'average_accuracy': float,
        'average_accuracy_strict': float,
        'task_order': list,
    }
    """
    task_order = history['task_order']
    results = {
        'per_task_accuracy': {},
        'per_task_accuracy_strict': {},
        'task_order': task_order,
    }

    accs_all = []
    accs_strict_all = []

    for task_name in task_order:
        eval_data = history['eval'].get(task_name, [])
        if eval_data:
            latest = eval_data[-1]['results']
            acc = latest['acc']
            acc_strict = latest['acc_strict']
            results['per_task_accuracy'][task_name] = acc
            results['per_task_accuracy_strict'][task_name] = acc_strict
            accs_all.append(acc)
            accs_strict_all.append(acc_strict)

    results['average_accuracy'] = float(np.mean(accs_all)) if accs_all else 0.0
    results['average_accuracy_strict'] = float(np.mean(accs_strict_all)) if accs_strict_all else 0.0

    return results


def compute_catastrophic_forgetting(history):
    """
    计算灾难性遗忘率（Catastrophic Forgetting）

    对每个task t：
    - peak_acc: 在学task t时（或之前）达到的最大准确率
    - final_acc: 学完所有任务后的准确率
    - forgetting_rate = (peak_acc - final_acc) / peak_acc

    返回: dict {task_name: forgetting_rate}
    """
    task_order = history['task_order']
    forgetting_rates = {}

    for task_idx, task_name in enumerate(task_order):
        eval_data = history['eval'].get(task_name, [])
        if not eval_data:
            continue

        accs = [e['results']['acc'] for e in eval_data]

        # peak accuracy: 最高准确率
        peak_acc = max(accs)

        # final accuracy: 最后一次评估的准确率
        final_acc = accs[-1]

        # 遗忘率
        if peak_acc > 1e-6:
            forgetting_rate = max(0, (peak_acc - final_acc) / peak_acc)
        else:
            forgetting_rate = 0.0

        forgetting_rates[task_name] = forgetting_rate

    return forgetting_rates


def compute_learning_speed(history):
    """
    计算每个任务的学习速度

    定义: 从0.1准确率到0.8准确率需要的批次数量
    （或最终准确率如果没达到0.8）

    返回: dict {task_name: n_batches_to_80_pct}
    """
    task_order = history['task_order']
    learning_speeds = {}

    for task_name in task_order:
        eval_data = history['eval'].get(task_name, [])
        if not eval_data:
            continue

        accs = np.array([e['results']['acc'] for e in eval_data])
        batches = np.array([e['batch_id'] + 1 for e in eval_data])

        # 找到第一次超过0.8的位置
        idx_80 = np.where(accs > 0.8)[0]
        if len(idx_80) > 0:
            batches_to_80 = batches[idx_80[0]]
        else:
            batches_to_80 = None

        learning_speeds[task_name] = (
            int(batches_to_80) if batches_to_80 is not None else None
        )

    return learning_speeds


def compute_forward_transfer(history):
    """
    Compute the change from the first to last recorded evaluation per task.

    This is not a formal forward-transfer metric because there is no matched
    from-scratch baseline.  The historical version used the misleading name
    ``forward_transfer``; the function name is retained for file compatibility.
    """
    task_order = history['task_order']
    forward_transfer = {}

    for i, task_name in enumerate(task_order):
        eval_data = history['eval'].get(task_name, [])
        if not eval_data or len(eval_data) < 2:
            continue

        accs = [e['results']['acc'] for e in eval_data]

        # 第一次评估和最后一次评估的准确率
        first_acc = accs[0]
        last_acc = accs[-1]

        improvement = last_acc - first_acc
        forward_transfer[task_name] = improvement

    return forward_transfer


def generate_metrics_report(history, save_path=None):
    """
    生成格式化的性能报告

    计算并输出：
    - 每个任务的准确率（simple和strict）
    - 平均准确率
    - 灾难性遗忘
    - 学习速度
    - 正向转移
    """
    metrics = compute_final_metrics(history)
    forgetting = compute_catastrophic_forgetting(history)
    learning_speed = compute_learning_speed(history)
    forward_transfer = compute_forward_transfer(history)

    report = ""
    report += "=" * 70 + "\n"
    report += "  " + "ContextRNN Continual Learning - Training Summary Report".center(66) + "\n"
    report += "=" * 70 + "\n\n"

    # 基本信息
    report += f"Task Order: " + " → ".join(metrics['task_order']) + "\n"
    report += f"Timestamp: {history.get('timestamp', 'unknown')}\n"
    report += "\n"

    # 每个任务的性能
    report += "-" * 70 + "\n"
    report += "Per-Task Performance:\n"
    report += "-" * 70 + "\n"
    report += f"{'Task':<15} {'Acc (Simple)':<15} {'Acc (Strict)':<15} {'Forget %':<15}\n"
    report += "-" * 70 + "\n"

    for task in metrics['task_order']:
        acc = metrics['per_task_accuracy'].get(task, 0.0)
        acc_strict = metrics['per_task_accuracy_strict'].get(task, 0.0)
        forget = forgetting.get(task, 0.0)
        report += f"{task:<15} {acc:>13.1%}  {acc_strict:>13.1%}  {forget:>13.1%}\n"

    report += "-" * 70 + "\n"
    report += f"{'Average':<15} {metrics['average_accuracy']:>13.1%}  "
    report += f"{metrics['average_accuracy_strict']:>13.1%}  "
    avg_forget = float(np.mean(list(forgetting.values()))) if forgetting else 0.0
    report += f"{avg_forget:>13.1%}\n"
    report += "\n"

    # 学习速度
    if learning_speed:
        report += "-" * 70 + "\n"
        report += "Learning Speed (Task-local Batches to 80% Accuracy):\n"
        report += "-" * 70 + "\n"
        for task, batches in learning_speed.items():
            value = f"{batches} batches" if batches is not None else "not reached"
            report += f"  {task:<20} {value:>16}\n"
        report += "\n"

    # 正向转移
    if forward_transfer:
        report += "-" * 70 + "\n"
        report += "Accuracy Change (First to Last Recorded Evaluation):\n"
        report += "-" * 70 + "\n"
        for task, improvement in forward_transfer.items():
            report += f"  {task:<20} {improvement:>+8.1%}\n"
        report += "\n"

    # 总结
    report += "=" * 70 + "\n"
    report += "Summary Statistics:\n"
    report += "=" * 70 + "\n"
    report += f"  Average Accuracy (Simple):        {metrics['average_accuracy']:.1%}\n"
    report += f"  Average Accuracy (Strict):        {metrics['average_accuracy_strict']:.1%}\n"
    report += f"  Average Forgetting:               {avg_forget:.1%}\n"
    report += f"  Total Tasks:                      {len(metrics['task_order'])}\n"
    report += "\n"

    print(report)

    if save_path:
        with open(save_path, 'w', encoding='utf-8') as f:
            f.write(report)
        print(f"✓ 报告已保存: {save_path}")

    return report


def compute_all_metrics_dict(history):
    """
    计算所有指标并返回为字典（便于保存）
    """
    return {
        'final_metrics': compute_final_metrics(history),
        'catastrophic_forgetting': compute_catastrophic_forgetting(history),
        'learning_speed': compute_learning_speed(history),
        'accuracy_change': compute_forward_transfer(history),
    }
