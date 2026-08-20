"""
checkpoint.py — 模型checkpoint管理

保存和加载训练的模型、任务模型和历史记录
"""

import pickle
import json
import os
import numpy as np
from datetime import datetime


class CheckpointManager:
    """管理模型checkpoint的保存和加载"""

    @staticmethod
    def save_checkpoint(save_dir, task_model, rnn, history, cfg=None):
        """
        保存完整的训练checkpoint

        Args:
            save_dir: 保存目录
            task_model: TaskModel实例
            rnn: ContextRNN实例
            history: 训练历史字典
            cfg: 配置字典
        """
        os.makedirs(save_dir, exist_ok=True)

        # 保存任务模型
        with open(os.path.join(save_dir, 'task_model.pkl'), 'wb') as f:
            pickle.dump(task_model, f)
        print(f"✓ 任务模型已保存")

        # 保存RNN权重 (NumPy)
        rnn_state = {
            'U': rnn.U,
            'V': rnn.V,
            'Win': rnn.Win,
            'bin': rnn.bin,
            'Wout': rnn.Wout,
            'bout': rnn.bout,
        }
        with open(os.path.join(save_dir, 'rnn_weights.pkl'), 'wb') as f:
            pickle.dump(rnn_state, f)
        print(f"✓ RNN权重已保存")

        # 保存history (可序列化部分)
        history_json = {
            'task_order': history['task_order'],
            'timestamp': history.get('timestamp', 'unknown'),
            'train_loss': history['train_loss'],
            'eval': {
                tn: [
                    {
                        'batch_id': e['batch_id'],
                        'global_batch': e['global_batch'],
                        'results': e['results']
                    }
                    for e in history['eval'][tn]
                ]
                for tn in history['eval']
            }
        }
        with open(os.path.join(save_dir, 'history.json'), 'w', encoding='utf-8') as f:
            json.dump(history_json, f, indent=2)
        print(f"✓ 训练历史已保存")

        # 保存配置
        if cfg is not None:
            cfg_copy = {k: v for k, v in cfg.items() if not callable(v)}
            with open(os.path.join(save_dir, 'config.json'), 'w', encoding='utf-8') as f:
                json.dump(cfg_copy, f, indent=2, default=str)
            print(f"✓ 配置已保存")

    @staticmethod
    def load_checkpoint(save_dir):
        """
        加载checkpoint

        Returns:
            (task_model, rnn, history, cfg)
        """
        # 加载任务模型
        with open(os.path.join(save_dir, 'task_model.pkl'), 'rb') as f:
            task_model = pickle.load(f)

        # 加载RNN权重
        with open(os.path.join(save_dir, 'rnn_weights.pkl'), 'rb') as f:
            rnn_state = pickle.load(f)

        # 需要重建RNN对象
        from context_rnn import ContextRNN
        rnn = ContextRNN(
            n_hid=rnn_state['Wout'].shape[2],
            Nz=rnn_state['U'].shape[0],
            rank=rnn_state['U'].shape[2],
        )
        rnn.U = rnn_state['U']
        rnn.V = rnn_state['V']
        rnn.Win = rnn_state['Win']
        rnn.bin = rnn_state['bin']
        rnn.Wout = rnn_state['Wout']
        rnn.bout = rnn_state['bout']

        # 加载history
        with open(os.path.join(save_dir, 'history.json'), 'r', encoding='utf-8') as f:
            history = json.load(f)

        # 加载配置
        with open(os.path.join(save_dir, 'config.json'), 'r', encoding='utf-8') as f:
            cfg = json.load(f)

        print(f"✓ Checkpoint已加载")
        return task_model, rnn, history, cfg
