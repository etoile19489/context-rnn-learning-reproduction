"""Small tests for equations and data flow; no long training run required."""

import sys
import unittest
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from context_rnn import ContextRNN, relu  # noqa: E402
from task_model import TaskModel  # noqa: E402
from tasks import N_EPOCHS, TaskGenerator  # noqa: E402


class TaskGeneratorTests(unittest.TestCase):
    def test_seed_is_reproducible(self):
        a = TaskGenerator(seed=7).sample_trial("MemoryPro")
        b = TaskGenerator(seed=7).sample_trial("MemoryPro")
        for left, right in zip(a, b):
            np.testing.assert_array_equal(left, right)


class TaskModelTests(unittest.TestCase):
    def test_oracle_inference_is_normalized(self):
        generator = TaskGenerator(seed=3)
        model = TaskModel(Nz=12, Nx=8, Nc=6)
        model.initialize_from_epoch_means(generator.epoch_means)
        self.assertEqual(model.n_used_z, N_EPOCHS)

        inputs, targets, _, _, _ = generator.sample_trial("DelayPro")
        observations = np.concatenate([inputs, targets], axis=1)
        posterior = model.infer_smoothing(observations, c=0)
        self.assertEqual(posterior.shape, (len(inputs), 12))
        np.testing.assert_allclose(posterior.sum(axis=1), 1.0, atol=1e-7)
        np.testing.assert_allclose(posterior[:, N_EPOCHS:], 0.0, atol=1e-12)


class ContextRNNTests(unittest.TestCase):
    def test_recurrent_drive_matches_equation_three(self):
        rnn = ContextRNN(n_hid=5, Nz=3, rank=2, sigma_r=0.0, seed=11)
        phi_h = relu(np.linspace(-1.0, 1.0, 5))
        p_t = np.array([0.2, 0.3, 0.5])
        expected = sum(
            p_t[z] * rnn.U[z] @ (rnn.V[z].T @ phi_h)
            for z in range(rnn.Nz)
        )
        np.testing.assert_allclose(
            rnn._recurrent_drive(phi_h, p_t), expected, atol=1e-12
        )

    def test_u_gradient_matches_finite_difference(self):
        rng = np.random.default_rng(2)
        rnn = ContextRNN(n_hid=4, Nz=2, rank=2, alpha=0.2, sigma_r=0.0, seed=5)
        rnn.bin[:] = 0.4  # keep hidden units away from the ReLU kink
        inputs = rng.normal(size=(4, rnn.n_in))
        posterior = np.array(
            [[1.0, 0.0], [0.7, 0.3], [0.2, 0.8], [0.0, 1.0]]
        )
        targets = rng.normal(size=(4, rnn.n_out))
        masks = np.ones(4)
        _, grads = rnn.backward(
            inputs, posterior, targets, masks, clip_grad=1e9
        )

        z, i, j = 0, 1, 0
        original = rnn.U[z, i, j]
        eps = 1e-6
        rnn.U[z, i, j] = original + eps
        plus, _ = rnn.forward(inputs, posterior)
        loss_plus = rnn.mse_loss(plus, targets, masks)
        rnn.U[z, i, j] = original - eps
        minus, _ = rnn.forward(inputs, posterior)
        loss_minus = rnn.mse_loss(minus, targets, masks)
        rnn.U[z, i, j] = original

        numerical = (loss_plus - loss_minus) / (2 * eps)
        self.assertAlmostEqual(grads["U"][z, i, j], numerical, places=6)


if __name__ == "__main__":
    unittest.main()
