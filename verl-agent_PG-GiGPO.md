# verl-agent 短周期改进计划：Potential-Guided GiGPO for ALFWorld

> **目标**：基于 `verl-agent`，使用 **8×A100 80GB**，在 **3–5 天看到可量化趋势，约 7 天形成完整实验**。  
> **主模型**：Qwen2.5-7B-Instruct  
> **主环境**：ALFWorld / `AlfredTWEnv`  
> **主基线**：GiGPO；GRPO 为弱基线；GraphGPO 为可选强基线  
> **项目名**：**PG-GiGPO: Potential-Guided Fine-Grained Credit Assignment for Long-Horizon LLM Agents**

## 1. 核心思路

不要第一周训练额外 PPM，也不要做复杂 LLM Judge。

直接针对 Agentic RL 最核心的问题：

\[
\text{Sparse Reward} \rightarrow \text{Poor Step-level Credit Assignment}
\]

进行改进。

原始 ALFWorld trajectory 可能是：

```text
find apple
→ take apple
→ go to microwave
→ heat apple
→ go to table
→ put apple
→ success
```

但主要奖励可能表现为：

```text
0, 0, 0, 0, 0, +10
```

GiGPO 已经能比较同一状态下不同 action 的相对表现，但 step return 仍很依赖最终是否成功。

因此增加一个轻量 task-progress potential：

\[
\Phi(s_t)\in[0,1]
\]

优先使用：

```text
goal_condition_success_rate
```

并定义：

\[
r_t^{prog}
=
\gamma_p\Phi(s_{t+1})-\Phi(s_t)
\]

第一版：

```text
gamma_p = 1.0
```

也就是：

```text
没取得进展       0
完成子目标       > 0
破坏已有进度     < 0
```

## 2. 最关键的设计原则

**不要改变最终任务定义。**

Episode-level reward 仍然保持：

\[
R_{episode}=10\cdot\mathbf{1}(success)
\]

process reward 只帮助：

```text
step-level advantage
```

而不是让“最终失败但中间做了几件正确的事”变成高 reward trajectory。

最终：

\[
A_t
=
A_t^{episode}
+
w_sA_t^{step}
\]

其中：

\[
A_t^{step}
=
NormGroup(
G_t^{base}
+
\lambda_p G_t^{process}
)
\]

第一版固定：

```text
w_s = 1.0
lambda_process = 0.5
```

只调一个主要变量。

## 3. 为什么这个方向可行

verl-agent 已经提供：

```text
GRPO
GiGPO
HGPO
GraphGPO
ALFWorld
WebShop
Search
```

GiGPO 本身已经实现：

```text
episode-level group
+
step-level group
+
discounted step return
```

所以你不需要自己写 RL 框架。

只需要改：

```text
environment info
→ process reward
→ step return
→ advantage
```

代码范围很小。

## 4. Progress Potential 来源

第一优先级：

```text
goal_condition_success_rate
```

Day 1 先打印 `infos` 确认。

如果当前 TextWorld wrapper 没有稳定暴露它，不要停项目。

直接 fallback 到 verl-agent 的：

```text
recipe/GraphGPO/alfworld_envs.py
```

里面已经存在：

```text
obs_location
obs_holding
items_info
item_location
```

并已经实现对：

```text
heat
cool
clean
toggle
slice
pick
put
```

等状态的跟踪。

所以不需要自己重新写 ALFWorld parser。

## 5. 第二个可选信号：重复行为

第一版先不加。

如果 progress shaping 已经有效，再加入：

\[
r_t^{repeat}
=
-\mathbf{1}
[
o_{t+1}=o_t
\land
a_t\text{ recently repeated}
]
\]

建议：

```text
K = 3
lambda_repeat = 0.02 ~ 0.05
```

verl-agent 已经有 invalid-action penalty，所以不要把 invalid penalty 当作你的创新点。

## 6. 代码结构

建议新建：

```text
recipe/
└── pg_gigpo/
    ├── __init__.py
    ├── core_pg_gigpo.py
    ├── pg_gigpo_ray_trainer.py
    ├── run_qwen2.5_7b_alfworld_train.sh
    └── run_qwen2.5_7b_alfworld_eval.sh
```

### 修改 1：Environment

记录：

```python
info["progress_potential"]
info["progress_delta"]
```

类似：

```python
class AlfworldWorker:
    def reset(self):
        self.prev_progress = 0.0

    def step(self, action):
        obs, scores, dones, infos = self.env.step([action])

        progress = extract_progress(infos)
        delta = progress - self.prev_progress

        infos["progress_potential"] = [progress]
        infos["progress_delta"] = [delta]

        self.prev_progress = progress

        return obs, scores, dones, infos
```

### 修改 2：Rollout batch

增加：

```text
process_rewards
progress_potential
task_type
repeat_penalty
```

### 修改 3：Step return

参考：

```text
gigpo/core_gigpo.py
compute_step_discounted_returns()
```

新增：

```python
compute_pg_step_discounted_returns(...)
```

计算：

\[
G_t^{base}
=
\sum_{k=t}^{T}\gamma^{k-t}r_k
\]

\[
G_t^{process}
=
\sum_{k=t}^{T}\gamma^{k-t}r_k^{process}
\]

然后：

\[
\tilde G_t
=
G_t^{base}
+
\lambda_pG_t^{process}
\]

再走原 GiGPO 的：

```text
step_norm_reward()
```

即可。

## 7. 模型配置

主模型：

```text
Qwen/Qwen2.5-7B-Instruct
```

不要为了用满显卡上 32B。

你的目标是：

```text
快速 rollout
快速方法迭代
快速得到 ablation
```

而不是模型规模。

建议尽量保持官方 7B ALFWorld recipe：

```text
train_data_size = 16
val_data_size = 128
group_size = 8

max_prompt_length = 2048
max_response_length = 512

lr = 1e-6

ppo_mini_batch_size = 64
ppo_micro_batch_size_per_gpu = 4

KL coef = 0.01
gradient checkpointing = True

tensor_model_parallel_size = 4
gpu_memory_utilization = 0.5

env.max_steps = 50
test_freq = 5
```

第一轮不要同时调：

```text
lr
gamma
temperature
group_size
history
KL
batch size
```

## 8. 8×A100 80GB 怎么分配

最稳方式：

```text
GPU 0–3
主训练

GPU 4–7
smoke / evaluation / 第二个短实验
```

等 pipeline 稳定以后，可以尝试：

```text
GPU 0–3  GiGPO
GPU 4–7  PG-GiGPO
```

并行比较。

如果双 Ray job 发生端口或资源冲突，立刻改成顺序跑，不要在 Ray 并发问题上浪费半天。

## 9. 实验矩阵

### 必跑

```text
E0 Base model
E1 GRPO
E2 GiGPO
E3 PG-GiGPO λ=0.5
```

如果只有三天：

```text
GiGPO
vs
PG-GiGPO
```

就够了。

### 有 5–7 天

增加：

```text
PG-GiGPO λ=1.0
PG-GiGPO without repeat penalty
GraphGPO
```

## 10. 不要只比较最终 Success Rate

因为 Qwen2.5-7B + GiGPO 的 ALFWorld success 已经比较高。

项目最应该看：

### Early AUC

前：

```text
30 / 50 epochs
```

计算：

\[
AUC=\sum_{e=1}^{E}SR_e
\]

项目的核心 claim 可以变成：

> same final performance, faster agent RL learning.

### Steps-to-X

统计：

```text
达到 60% SR 需要多少 epoch
达到 75% SR 需要多少 epoch
达到 85% SR 需要多少 epoch
```

### OOD

必须测：

```text
valid_unseen
```

### Hard-task breakdown

重点：

```text
clean
heat
cool
pick-two
```

### Efficiency

记录：

```text
Avg Steps
Invalid Action Ratio
Repeat Action Ratio
Unique State Ratio
```

## 11. 三天最小计划

### Day 1

完成：

```text
环境安装
1.5B GiGPO smoke
7B GiGPO 能启动
检查 infos
确认 progress signal
实现 progress_delta
```

验收：

```text
reward 正常
advantage 非 NaN
ALFWorld 正常结束
progress 与真实任务一致
```

### Day 2

先用：

```text
Qwen2.5-1.5B
```

跑：

```text
GiGPO
vs
PG-GiGPO
```

如果 early curve 有明显正向趋势：

```text
→ 上 7B
```

如果效果差：

只调整：

```text
lambda_process:
1.0
→ 0.5
→ 0.25
```

不要增加一堆新 reward。

### Day 3

跑主实验：

```text
Qwen2.5-7B
GiGPO
vs
PG-GiGPO
```

从 epoch 5 开始保存：

```text
5
10
15
20
30
50
```

对应 eval。

Day 3 就开始画 learning curve，不需要等完整 150 epochs 才判断方法有没有希望。

## 12. 五到七天计划

### Day 4

跑：

```text
valid_seen
valid_unseen
```

并做六类任务 breakdown。

### Day 5

最小 ablation：

```text
λ=0
λ=0.5
λ=1.0
```

### Day 6–7

整理：

```text
README
method figure
learning curves
main result table
task breakdown
trajectory cases
training commands
commit hash
```

## 13. 什么算成功

不要求：

```text
90.8% → 96%
```

如果达到以下任意两项，就已经是很不错的实习项目：

```text
Early AUC +10%
```

或：

```text
达到同一 success threshold
所需 epochs -20%
```

或：

```text
OOD success +3~5 pp
```

或：

```text
hard-task SR +5 pp
```

或：

```text
相近 success 下
Avg Steps -10%
```

这些是建议的项目展示门槛，不是保证值。

## 14. W&B 必须记录

```text
train/success_rate
train/episode_length

train/process_reward_mean
train/process_reward_std
train/progress_delta_positive_ratio

train/step_adv_mean
train/step_adv_std

train/episode_adv_mean

train/invalid_action_ratio
train/repeat_action_ratio

val/id_success
val/ood_success
val/avg_steps
```

否则最后即使有提升，也很难分析提升原因。

## 15. 必须保留 trajectory case study

至少挑三例。

### Baseline 失败，ours 成功

```text
GiGPO:
反复探索
错误操作
timeout

PG-GiGPO:
完成子目标
获得更好的 step credit
继续正确规划
success
```

### 两者都成功，但 ours 更短

例如：

```text
GiGPO      35 steps
PG-GiGPO   24 steps
```

### 一个失败案例

主动展示：

```text
progress potential
在哪种情况下产生误导
```

这比只展示成功案例更像完整研究工作。

## 16. 风险与 fallback

### GCS 不可用

复用：

```text
recipe/GraphGPO/alfworld_envs.py
```

里的 semantic state tracking。

### GiGPO 最终 SR 太高

把主指标改为：

```text
early AUC
OOD
hard tasks
average steps
```

### Reward shaping 反而变差

只缩小：

```text
lambda_process
```

不要一口气加 novelty、entropy、LLM judge、PPM。

### 代码改动太深

最小 MVP 可以先：

```text
environment reward
+= lambda * progress_delta
```

验证方向。

方向有效以后，再改成更原则化的：

```text
process reward
只进入 step advantage
```

## 17. 第二阶段再做 PPM

第一周不要训练 PPM。

如果 PG-GiGPO 有效果，可以自然扩展：

```text
rule-based progress
↓
构造 step preference pairs
↓
训练 PPM
↓
PPM(s, a1, a2)
↓
替代 rule-based signal
```

从同一个 anchor state：

```text
A → progress ↑
B → progress unchanged
```

构造：

\[
A\succ B
\]

这时项目就可以升级成：

> **Process Preference Modeling for Agentic RL**

## 18. 最终项目定位

不要把项目描述成：

> 给 ALFWorld 加了几个手写 reward。

而应该描述为：

> **在保持 sparse outcome objective 不变的情况下，引入轻量 task-progress potential 改善 GiGPO 的 step-level credit assignment，从而提高 long-horizon LLM Agent 的 early sample efficiency、OOD generalization 和 execution efficiency。**

## 19. 优先级

严格按照：

```text
P0 官方 GiGPO 跑稳
P0 progress signal 正确
P0 1.5B 方向验证
P0 7B baseline vs ours

P1 OOD
P1 hard-task breakdown
P1 average steps
P1 λ ablation

P2 repeat penalty
P2 GraphGPO comparison

P3 WebShop
P3 PPM
```

**不要反过来。**