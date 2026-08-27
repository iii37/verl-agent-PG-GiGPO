# PG-GiGPO Agentic-RL 项目工作记录

更新日期：2026-08-27

## 1. 项目目标

本项目基于 `verl-agent`，在 ALFWorld 文本环境中实现并验证 PG-GiGPO（Potential/Progress-Guided GiGPO）。项目关注长程 Agentic RL 中的稀疏奖励和步骤级信用分配问题。

核心做法是在不改变最终任务成功奖励的前提下，从 ALFWorld 的真实环境状态构造任务进度势函数：

\[
\Phi(s_t) \in [0, 1]
\]

并定义过程奖励：

\[
r_t^{process} = \Phi(s_{t+1}) - \Phi(s_t)
\]

过程奖励只进入 GiGPO 的 step-level discounted return：

\[
\tilde G_t = \sum_{k=t}^{T}\gamma^{k-t}
\left(r_k^{env}+\lambda_{process}r_k^{process}\right)
\]

训练仍以 ALFWorld 的最终任务成功为目标，失败轨迹不会因为完成部分子目标而被改写成成功轨迹。当前主实验使用：

- `gamma = 0.95`
- `step_advantage_w = 1.0`
- `lambda_process = 0.5`
- `gigpo.mode = mean_std_norm`

## 2. 已完成工作

### 2.1 环境和依赖

- 建立独立 Conda 环境：`/data/ChenGaosheng/conda_envs/verl-agent`
- Python 版本为 3.12
- 安装并验证 `flash-attn==2.7.4.post1`
- 安装 ALFWorld 及项目依赖
- 下载并使用本地 Qwen2.5-7B-Instruct：
  `/data/ChenGaosheng/models/Qwen2.5-7B-Instruct`
- 使用本地模型和离线 Hugging Face 缓存，训练不依赖代理下载流量
- 训练后端为 vLLM，Actor 使用 FSDP，开启 gradient checkpointing
- 运行硬件为 8×NVIDIA A100-SXM4-80GB

### 2.2 ALFWorld 任务进度提取

ALFWorld TextWorld 后端没有稳定暴露 `goal_condition_success_rate`。项目新增了 [progress.py](agent_system/environments/env_package/alfworld/progress.py)，从 TextWorld facts 和每个任务的 `traj_data.json` 重建真实目标条件。

当前支持 ALFWorld 的六类任务：

| 任务类型 | 进度定义 |
|---|---|
| `pick_and_place_simple` | 目标物体是否进入目标容器 |
| `pick_two_obj_and_place` | 同一目标容器中目标物体数量，按0、0.5、1归一化 |
| `pick_clean_then_place_in_recep` | 清洗、放置、同一物体同时满足两者，共三个条件 |
| `pick_heat_then_place_in_recep` | 加热、放置、同一物体同时满足两者，共三个条件 |
| `pick_cool_then_place_in_recep` | 冷却、放置、同一物体同时满足两者，共三个条件 |
| `look_at_obj_in_light` | 持有目标物体、当前位置存在已开启目标灯，共两个条件 |

实现特点：

- 只有 `env.alfworld.enable_progress=True` 时才请求 TextWorld facts
- facts 只在环境 worker 内使用，不传输大型 TextWorld 对象
- rollout 只携带 `progress_potential`、`progress_delta` 和 `task_type`
- 环境报告成功时强制令 `progress_potential=1.0`
- reset 时过程奖励归零，避免跨 episode 泄漏状态

### 2.3 Rollout 数据链路

完成了以下数据链路：

```text
TextWorld facts
  -> AlfworldProgressPotential
  -> progress_potential / progress_delta / task_type
  -> rollout non_tensor_batch
  -> PG-GiGPO step return
  -> GiGPO step-level group advantage
```

涉及文件：

- [env_manager.py](agent_system/environments/env_manager.py)：向 ALFWorld worker 传递开关
- [alfred_tw_env.py](agent_system/environments/env_package/alfworld/alfworld/agents/environment/alfred_tw_env.py)：按需请求 facts
- [envs.py](agent_system/environments/env_package/alfworld/envs.py)：计算每一步势函数和差分奖励
- [rollout_loop.py](agent_system/multi_turn_rollout/rollout_loop.py)：收集过程奖励字段

### 2.4 PG-GiGPO 算法接入

在 [core_gigpo.py](gigpo/core_gigpo.py) 中新增：

```python
compute_pg_step_discounted_returns(...)
```

该函数完成：

1. 验证环境奖励和过程奖励形状一致
2. 按 trajectory 恢复时间顺序
3. 计算 `reward + lambda_process * process_reward`
4. 使用 `gamma` 计算折扣回报
5. 将结果送入原有 GiGPO step-group normalization

在 [ray_trainer.py](verl/trainer/ppo/ray_trainer.py) 中完成：

- 增加 `pg_gigpo` advantage estimator 枚举
- 校验 PG-GiGPO 只用于 ALFWorld
- 校验必须开启 progress
- 校验 `lambda_process >= 0`
- 选择 PG-GiGPO step return 分支
- 记录过程奖励均值、绝对值、非零比例和平均势函数

在 [ppo_trainer.yaml](verl/trainer/config/ppo_trainer.yaml) 中加入 PG-GiGPO 配置项。

### 2.5 测试

新增测试：

- [test_progress.py](tests/pg_gigpo/test_progress.py)
- [test_returns.py](tests/pg_gigpo/test_returns.py)

覆盖：

- 六类 ALFWorld 任务的进度计算
- 双物体必须放入同一容器
- clean/heat/cool 的三个目标条件
- look任务的持有物体与灯状态
- 成功状态势函数为1
- 环境奖励与过程奖励合并后再折扣
- `lambda_process=0` 恢复稀疏 GiGPO step return
- 拒绝负过程奖励权重

2026-08-27 测试结果：

```text
10 passed in 5.44s
```

同时执行了 `git diff --check`，没有空白符错误。

### 2.6 训练脚本

已提供：

- [1.5B smoke脚本](recipe/pg_gigpo/run_qwen2.5_1.5b_alfworld_smoke.sh)
- [7B PG-GiGPO训练脚本](recipe/pg_gigpo/run_qwen2.5_7b_alfworld_train.sh)
- [7B GiGPO匹配基线脚本](recipe/pg_gigpo/run_qwen2.5_7b_alfworld_gigpo_baseline.sh)
- [使用说明](recipe/pg_gigpo/README.md)

四卡主配置：

| 配置 | 值 |
|---|---:|
| train data size | 16 |
| validation data size | 128 |
| rollout group size | 8 |
| max prompt length | 2048 |
| max response length | 512 |
| learning rate | 1e-6 |
| PPO mini batch | 64 |
| per-GPU micro batch | 1 |
| rollout TP | 4 |
| rollout GPU memory utilization | 0.5 |
| maximum environment steps | 50 |
| test/save frequency | 5 |
| total training steps | 50 |

## 3. 已执行实验

### 3.1 PG-GiGPO第一阶段

- 起始模型：原始 Qwen2.5-7B-Instruct
- GPU：物理卡4–7，共4卡
- 训练步数：50/50，已完成
- 耗时：25小时22分01秒
- 初始验证成功率：23.4%
- 最终验证成功率：83.6%
- 完整checkpoint：step40、45、50

### 3.2 PG-GiGPO第二阶段

- 起始模型：第一阶段step50合并后的HF权重
- GPU：8卡
- optimizer：重新初始化，不是optimizer无缝续跑
- 新增训练步数：50/50，已完成
- 累计模型更新步数：约100
- 耗时：13小时46分32秒
- 最终验证成功率：89.1%
- 完整checkpoint：step40、45、50

### 3.3 GiGPO四卡匹配基线

- 起始模型：与PG第一阶段相同的原始 Qwen2.5-7B-Instruct
- GPU：物理卡4–7，共4卡
- 计划训练步数：50
- 已记录训练指标：step26
- 最新安全checkpoint：step25
- 当前状态：已停止，无活跃训练进程
- 完整checkpoint：step15、20、25

基线需要从step25恢复并完成到step50，才能形成最终方法对照。

## 4. 当前产物

### 4.1 代码

仓库当前约107MB，其中大部分是Git历史。新增和修改的PG-GiGPO源码本身很小。

### 4.2 模型

- 原始模型：约15GB
- 第一阶段PG-GiGPO step50合并模型：约15GB
- 第二阶段PG-GiGPO FSDP checkpoints：约256GB
- 第一阶段PG-GiGPO FSDP checkpoints：约256GB
- GiGPO基线FSDP checkpoints：约256GB

每个完整FSDP checkpoint约86GB，包含模型、optimizer和extra state。每个实验配置了最多保留三个Actor checkpoint。

### 4.3 日志

服务器日志位于：

```text
/data/ChenGaosheng/logs/verl-agent/
```

主要日志：

```text
pg_gigpo_qwen2.5_7b_gpu4-7_20260824_190410.log
pg_gigpo_qwen2.5_7b_8gpu_phase2_20260825_230239.log
gigpo_qwen2.5_7b_4gpu_baseline_20260826_173122.log
```

三份原始日志已按原始字节和SHA-256校验值镜像到
[experiment_logs](experiment_logs/README.md)；关键结果已整理到
[exp.md](exp.md)。模型权重、optimizer状态和数据缓存不在Git仓库中。

## 5. 如何恢复GiGPO基线

基线最新安全checkpoint是step25。恢复时应保持四卡world size和原配置：

```bash
CUDA_VISIBLE_DEVICES=4,5,6,7 \
HF_HUB_OFFLINE=1 \
TRANSFORMERS_OFFLINE=1 \
MODEL_PATH=/data/ChenGaosheng/models/Qwen2.5-7B-Instruct \
DATA_DIR=/data/ChenGaosheng/data/verl-agent/text \
CHECKPOINTS_DIR=/data/ChenGaosheng/checkpoints/verl-agent \
bash recipe/pg_gigpo/run_qwen2.5_7b_alfworld_gigpo_baseline.sh \
  trainer.resume_mode=auto
```

建议放入独立tmux并记录到新日志。恢复后要核对日志中的载入step，避免从头覆盖训练。

## 6. 尚未完成的工作

按优先级排列：

1. 从step25恢复GiGPO基线并完成50 step
2. 解析GiGPO与PG-GiGPO在0–50 step的匹配学习曲线
3. 固定验证任务和随机种子，对候选checkpoint重复评估3–5次
4. 审计验证采样温度；配置为0.4，但运行日志显示vLLM kwargs为1.0
5. 评估ALFWorld `eval_out_of_distribution` / valid-unseen
6. 合并PG第二阶段最佳checkpoint和GiGPO最佳checkpoint
7. 生成成功率曲线、任务分类柱状图和代表性轨迹案例
8. 清理绝对路径，补充环境锁定文件和公开README

## 7. 当前结论边界

已经证明：

- PG-GiGPO代码链路正确接通
- 过程奖励信号不是全零
- 7B模型可以在4卡和8卡上稳定训练
- 相比原始模型，PG-GiGPO训练后的ALFWorld表现大幅提高
- 训练过程中KL、梯度和动作有效率稳定

尚未证明：

- PG-GiGPO比标准GiGPO最终成功率更高
- PG-GiGPO在前25 step学习更快
- 提升能泛化到ALFWorld OOD任务或其他Agent环境
- 当前单次随机验证的5个百分点差异具有统计显著性

详细数值、对照分析和局限性见 [exp.md](exp.md)。
