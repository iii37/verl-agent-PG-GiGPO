# Raw experiment logs

This directory preserves the original console logs used to produce the tables
and conclusions in [`exp.md`](../exp.md).  They contain Ray's interleaved
worker output, ANSI color/progress sequences, sampled ALFWorld trajectories,
resolved local paths, validation metrics, timing data, and checkpoint events.

| File | Run status | Last reliable result |
|---|---|---|
| `pg_gigpo_qwen2.5_7b_gpu4-7_20260824_190410.log` | completed | PG-GiGPO phase 1, 50/50 |
| `pg_gigpo_qwen2.5_7b_8gpu_phase2_20260825_230239.log` | completed | PG-GiGPO phase 2, 50/50 |
| `gigpo_qwen2.5_7b_4gpu_baseline_20260826_173122.log` | interrupted | metrics through step 26; resumable checkpoint at step 25 |

SHA-256 checksums of the source files on the training server:

```text
b87f42340b6ea5b4df349a5aec3c6df6c937c7c9d1eeb64978b66c0fa665ddf0  gigpo_qwen2.5_7b_4gpu_baseline_20260826_173122.log
650456150fcc546cc9a1db4396edafff288824e39cf05bcc2f991c2dd9efbc0f  pg_gigpo_qwen2.5_7b_8gpu_phase2_20260825_230239.log
8958822370a7bacee77ea82b7cb2a3365cd0bfb91335bc33f5eb22ce2ab27170  pg_gigpo_qwen2.5_7b_gpu4-7_20260824_190410.log
```

The logs are evidence and are not required to run the code.  Model weights,
optimizer states, ALFWorld data, and Hugging Face caches are not included.

To inspect only metric lines:

```bash
rg -a 'step:[0-9]+ -' experiment_logs/*.log
```

To remove terminal color codes while reading one file:

```bash
sed -r 's/\x1B\[[0-9;]*[mK]//g' experiment_logs/FILE.log | less
```
