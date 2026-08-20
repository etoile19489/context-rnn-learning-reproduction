# Historical run (pre-audit)

This folder preserves the April 2026 run as a debugging record.

Recovered configuration:

- task order: DelayPro, DelayAnti, MemoryPro, MemoryAnti, DMPro, DMAnti
- 100 batches per task
- batch size 32
- hidden size 256
- rank 3
- 12 context slots
- learning rate 0.001
- context learning-rate decay 0.5
- 200 test trials per evaluation
- evaluation every 10 batches
- random seed 42
- elapsed CPU time 4927.3 seconds

Important: this run predates the code audit. The emission means of the task model were not initialized, the strict fixation criterion was reversed, and the recurrent context mixture did not exactly match Equation (3). Therefore:

- `history.json`, `metrics_original.json`, and `metrics_report_original.txt` are historical outputs only;
- the reported strict accuracies and "forward transfer" label are invalid;
- the simple-accuracy curves can illustrate the behavior of that particular buggy implementation, but they are not evidence about the paper's method.

No model pickle is included because it is opaque, tied to the old code, and unnecessary for understanding the logged result.
