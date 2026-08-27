# PG-GiGPO for ALFWorld

PG-GiGPO preserves ALFWorld's sparse episode reward and adds ground-truth task
progress only to GiGPO's step-level discounted return.

The TextWorld backend does not provide `goal_condition_success_rate`.  The
implementation requests TextWorld facts only when
`env.alfworld.enable_progress=True`, reconstructs the six supported ALFWorld
goal-condition scores inside each environment worker, and sends only three
small fields back to the rollout collector:

- `progress_potential`
- `progress_delta`
- `task_type`

## Smoke test

Use two GPUs and a local model path when Hugging Face is unavailable:

```bash
CUDA_VISIBLE_DEVICES=0,1 \
MODEL_PATH=/path/to/Qwen2.5-1.5B-Instruct \
recipe/pg_gigpo/run_qwen2.5_1.5b_alfworld_smoke.sh
```

## 7B training

The default recipe uses four GPUs, `gamma=0.95`, and
`lambda_process=0.5`.  The per-GPU actor and log-prob micro-batches default to
1, matching the memory-safe configuration validated on four A100 80GB GPUs;
increase them only after profiling the full sequence lengths:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 \
MODEL_PATH=/path/to/Qwen2.5-7B-Instruct \
recipe/pg_gigpo/run_qwen2.5_7b_alfworld_train.sh
```

For the matched 7B GiGPO baseline, use the dedicated script with the same
model, batch, GPU, and evaluation settings:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 \
MODEL_PATH=/path/to/Qwen2.5-7B-Instruct \
recipe/pg_gigpo/run_qwen2.5_7b_alfworld_gigpo_baseline.sh
```

The dedicated baseline keeps `env.alfworld.enable_progress=True` so the
experimental configuration differs only in `algorithm.adv_estimator`.
GiGPO ignores the collected process-reward fields.  If only learning quality
matters and fact-extraction overhead should be removed, override
`env.alfworld.enable_progress=False` for the entire baseline run.

The PG-GiGPO 7B script can alternatively produce a baseline through Hydra's
last-override-wins behavior:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 \
MODEL_PATH=/path/to/Qwen2.5-7B-Instruct \
recipe/pg_gigpo/run_qwen2.5_7b_alfworld_train.sh \
    algorithm.adv_estimator=gigpo \
    env.alfworld.enable_progress=False \
    trainer.experiment_name=gigpo_qwen2.5_7b_alfworld_matched
```

For OOD evaluation, point `trainer.default_local_dir` at a completed run and
override the validation split:

```bash
recipe/pg_gigpo/run_qwen2.5_7b_alfworld_train.sh \
    trainer.val_only=True \
    trainer.test_freq=-1 \
    env.alfworld.eval_dataset=eval_out_of_distribution \
    trainer.default_local_dir=/path/to/checkpoint-directory
```
