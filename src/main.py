"""Command-line entry point for the educational ContextRNN reproduction."""

import argparse
import json
import os
import sys
import time

from analysis import compute_all_metrics_dict, generate_metrics_report
from checkpoint import CheckpointManager
from train import DEFAULT_CFG, train


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run the simplified NumPy ContextRNN experiment"
    )
    parser.add_argument("--task_order", nargs="+", default=DEFAULT_CFG["task_order"])
    parser.add_argument(
        "--n_batches", type=int, default=DEFAULT_CFG["n_batches_per_task"]
    )
    parser.add_argument("--batch_size", type=int, default=DEFAULT_CFG["batch_size"])
    parser.add_argument("--eval_every", type=int, default=DEFAULT_CFG["eval_every"])
    parser.add_argument("--n_test_trials", type=int, default=DEFAULT_CFG["n_test_trials"])
    parser.add_argument("--n_hid", type=int, default=DEFAULT_CFG["n_hid"])
    parser.add_argument("--rank", type=int, default=DEFAULT_CFG["rank"])
    parser.add_argument("--Nz", type=int, default=DEFAULT_CFG["Nz"])
    parser.add_argument("--lr", type=float, default=DEFAULT_CFG["lr"])
    parser.add_argument("--lr_decay", type=float, default=DEFAULT_CFG["lr_decay"])
    parser.add_argument("--seed", type=int, default=DEFAULT_CFG["seed"])
    parser.add_argument(
        "--context_init",
        choices=("oracle", "none"),
        default=DEFAULT_CFG["context_init"],
        help=(
            "'oracle' uses known synthetic emission means to debug the RNN path; "
            "'none' reproduces the uninitialized historical experiment"
        ),
    )
    parser.add_argument("--save_dir", default="./results/run")
    parser.add_argument("--no_checkpoint", action="store_true")
    return parser.parse_args()


def main():
    # Avoid Windows legacy-console encoding failures for Chinese progress text.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args()
    cfg = DEFAULT_CFG.copy()
    cfg.update(
        task_order=args.task_order,
        n_batches_per_task=args.n_batches,
        batch_size=args.batch_size,
        eval_every=args.eval_every,
        n_test_trials=args.n_test_trials,
        n_hid=args.n_hid,
        rank=args.rank,
        Nz=args.Nz,
        lr=args.lr,
        lr_decay=args.lr_decay,
        seed=args.seed,
        context_init=args.context_init,
    )

    os.makedirs(args.save_dir, exist_ok=True)
    with open(os.path.join(args.save_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)

    print("ContextRNN educational reproduction")
    print(f"Context initialization: {cfg['context_init']}")
    if cfg["context_init"] == "oracle":
        print("Note: oracle initialization is a debugging aid, not unsupervised learning.")

    start = time.time()
    task_model, rnn, history = train(cfg, verbose=True)
    elapsed = time.time() - start
    print(f"Training finished in {elapsed:.1f} seconds.")

    if not args.no_checkpoint:
        CheckpointManager.save_checkpoint(
            args.save_dir, task_model, rnn, history, cfg
        )

    report_path = os.path.join(args.save_dir, "metrics_report.txt")
    generate_metrics_report(history, save_path=report_path)
    with open(
        os.path.join(args.save_dir, "metrics.json"), "w", encoding="utf-8"
    ) as f:
        json.dump(compute_all_metrics_dict(history), f, indent=2)


if __name__ == "__main__":
    main()
