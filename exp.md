# PG-GiGPO实验记录与结果分析

更新日期：2026-08-27

## 1. 实验问题

本项目试图回答三个层次的问题：

1. 能否从ALFWorld真实环境状态构造稳定的过程进度信号，并接入GiGPO的step-level credit assignment？
2. PG-GiGPO能否将Qwen2.5-7B从较低的零样本成功率训练成有效的ALFWorld agent？
3. 在相同模型、数据规模、rollout预算和四卡配置下，PG-GiGPO是否比标准GiGPO学习更快或最终更好？

截至目前，问题1和问题2得到了正面结果；问题3的基线只完成到step26，尚不能给出最终结论，而且0–25 step的初步数据没有显示PG-GiGPO更快。

## 2. 共同实验配置

| 项目 | 配置 |
|---|---|
| 环境 | ALFWorld `AlfredTWEnv`，文本模式 |
| 主模型 | Qwen2.5-7B-Instruct |
| train size | 16 |
| validation size | 128 |
| rollout group size | 8 |
| max environment steps | 50 |
| history length | 2 |
| max prompt/response | 2048/512 |
| learning rate | 1e-6 |
| step discount `gamma` | 0.95 |
| GiGPO step advantage weight | 1.0 |
| GiGPO normalization | `mean_std_norm` |
| invalid action penalty | 0.1 |
| actor KL coefficient | 0.01 |
| validation frequency | 每5 step |
| checkpoint frequency | 每5 step |
| environment seed | 0 |
| logger | console，本地日志，无W&B |

PG-GiGPO额外使用：

```text
algorithm.adv_estimator=pg_gigpo
algorithm.pg_gigpo.lambda_process=0.5
env.alfworld.enable_progress=True
```

GiGPO基线使用：

```text
algorithm.adv_estimator=gigpo
```

基线脚本保留了 `enable_progress=True` 以使运行配置只切换advantage estimator。GiGPO分支不会使用过程奖励字段，但仍会支付少量facts提取开销。因此学习效果可直接比较，纯运行速度不应据此作严格结论。

## 3. 实验运行概览

| 实验 | 起始权重 | GPU | 状态 | 可恢复位置 | 墙钟时间 |
|---|---|---:|---|---|---:|
| PG-GiGPO phase1 | 原始7B | 4卡，物理4–7 | 50/50完成 | step50 | 25:22:01 |
| PG-GiGPO phase2 | phase1 step50合并权重 | 8卡 | 50/50完成 | phase2 step50 | 13:46:32 |
| GiGPO matched baseline | 原始7B | 4卡，物理4–7 | 日志到step26后停止 | step25 | 约15.6小时后中断 |

第二阶段从第一阶段的模型权重继续，但optimizer重新初始化，step编号也重新从0开始。因此它属于“从训练后模型继续强化学习”，不是optimizer和scheduler完全无缝续跑。

三次运行的原始console输出保存在
[experiment_logs](experiment_logs/README.md)，其中包含本文表格对应的metric行、
checkpoint事件和采样轨迹。

## 4. PG-GiGPO第一阶段结果

### 4.1 验证曲线

| step | success rate | test score |
|---:|---:|---:|
| 0 | 23.4% | 1.393 |
| 5 | 35.9% | 1.712 |
| 10 | 46.1% | 2.040 |
| 15 | 38.3% | 1.922 |
| 20 | 40.6% | 1.539 |
| 25 | 46.1% | 1.964 |
| 30 | 55.5% | 2.410 |
| 35 | 68.0% | 3.572 |
| 40 | 82.8% | 5.676 |
| 45 | 75.8% | 4.876 |
| 50 | **83.6%** | **6.005** |

曲线不是单调上升：step10之后经历了约15个step的平台和波动，真正明显的跃升发生在step30–40。因而当前数据更适合表述为“训练中后期出现快速能力提升”，不能简单概括为始终早期学习更快。

### 4.2 最终任务分类成功率

| 任务 | step50成功率 |
|---|---:|
| clean then place | 86.2% |
| heat then place | 81.8% |
| cool then place | 77.3% |
| pick and place | 96.4% |
| look at object in light | 84.6% |
| pick two and place | 72.0% |

普通取放最容易，双物体和cool任务相对更难，但六类任务都明显高于初始阶段。

### 4.3 行为和优化稳定性

| 指标 | step1 | step50 | 解释 |
|---|---:|---:|---|
| training episode success | 12.5% | 81.2% | on-policy训练批次能力明显提升 |
| valid action ratio | 42.6% | 99.8% | 基本消除格式错误和不可执行动作 |
| episode length | 48.35 | 22.73 | 成功路径显著缩短 |
| PPO KL | 0.054 | 0.004 | 后期更新稳定 |
| grad norm | 6.784 | 2.931 | 未出现梯度爆炸 |
| entropy | 0.622 | 0.537 | 没有明显策略熵塌缩 |

训练成功率来自每个on-policy batch，方差很大，不能代替128个环境的验证成功率，但可以用于判断训练是否崩溃。

## 5. PG-GiGPO第二阶段结果

### 5.1 验证曲线

下表step编号是第二阶段内部编号；累计更新步数约等于50加表中step。

| phase2 step | 累计step | success rate | test score |
|---:|---:|---:|---:|
| 0 | 50 | 78.1% | 4.753 |
| 5 | 55 | 83.6% | 5.764 |
| 10 | 60 | 80.5% | 5.044 |
| 15 | 65 | 84.4% | 5.765 |
| 20 | 70 | 84.4% | 5.204 |
| 25 | 75 | 84.4% | 4.997 |
| 30 | 80 | 85.2% | 5.042 |
| 35 | 85 | 88.3% | 5.657 |
| 40 | 90 | **89.1%** | **5.933** |
| 45 | 95 | 88.3% | 5.798 |
| 50 | 100 | **89.1%** | 5.539 |

第二阶段后15个step稳定在88.3%–89.1%，说明模型进入平台区。继续简单堆step的边际收益已经很低。

### 5.2 phase1与phase2最终对比

| 任务 | phase1 step50 | phase2 step50 | 差值 |
|---|---:|---:|---:|
| overall | 83.6% | 89.1% | +5.5pp |
| clean then place | 86.2% | 89.7% | +3.5pp |
| heat then place | 81.8% | 90.9% | +9.1pp |
| cool then place | 77.3% | 86.4% | +9.1pp |
| pick and place | 96.4% | 100.0% | +3.6pp |
| look at object in light | 84.6% | 69.2% | -15.4pp |
| pick two and place | 72.0% | 88.0% | +16.0pp |

多数任务继续提升，但look任务在最后一次评估中回退。不同验证轮次的任务分类分母会变化，而且生成开启采样，因此分类差值只能作为问题定位线索，不能视为严格的逐任务统计显著结论。

step40和step50的整体成功率同为89.1%。step40的test score更高，且heat、look和pick-two单次分类结果更好；step50在clean、cool和普通取放上更好。在固定评估完成前应同时保留两个候选，而不是直接宣布step50最佳。

### 5.3 第二阶段行为指标

| 指标 | phase2 step1 | phase2 step50 |
|---|---:|---:|
| training episode success | 80.5% | 98.4% |
| valid action ratio | 99.8% | 99.9% |
| episode length | 19.95 | 11.49 |
| PPO KL | 0.001 | 0.002 |
| grad norm | 2.682 | 1.976 |
| entropy | 0.553 | 0.525 |

模型继续将平均轨迹缩短到约11.5步，同时保持很低的KL和稳定梯度，没有训练崩溃迹象。

## 6. 过程奖励是否实际工作

| 阶段/step | process reward mean | nonzero ratio | progress potential mean |
|---|---:|---:|---:|
| phase1 step1 | 0.003 | 1.0% | 0.139 |
| phase1 step25 | 0.011 | 3.0% | 0.099 |
| phase1 step50 | 0.032 | 10.0% | 0.238 |
| phase2 step1 | 0.037 | 12.5% | 0.259 |
| phase2 step50 | 0.075 | 18.3% | 0.320 |

过程奖励非零比例从1.0%增加到18.3%，说明该信号确实进入了训练数据，并且随着策略更频繁地完成子目标而变得更活跃。它不是一个始终为零的无效配置。

但这些指标与策略能力共同变化：更好的策略自然更经常触发进展。因此它们证明“机制工作”，不能单独证明“机制导致最终性能优于GiGPO”。因果结论必须依赖匹配基线。

## 7. GiGPO匹配基线：当前中间结果

### 7.1 基线验证曲线

| step | success rate | test score |
|---:|---:|---:|
| 0 | 23.4% | 1.393 |
| 5 | 36.7% | 1.719 |
| 10 | 45.3% | 2.246 |
| 15 | 38.3% | 1.489 |
| 20 | 46.1% | 1.909 |
| 25 | **47.7%** | **2.077** |

日志包含step26训练指标，但没有step30验证；当前最新完整、可恢复checkpoint是step25。训练进度条曾进入后续rollout，随后被外部停止，没有50/50完成标记。

### 7.2 0–25 step严格配对比较

| step | PG-GiGPO | GiGPO | PG减GiGPO |
|---:|---:|---:|---:|
| 0 | 23.4% | 23.4% | 0.0pp |
| 5 | 35.9% | 36.7% | -0.8pp |
| 10 | 46.1% | 45.3% | +0.8pp |
| 15 | 38.3% | 38.3% | 0.0pp |
| 20 | 40.6% | 46.1% | -5.5pp |
| 25 | 46.1% | 47.7% | -1.6pp |

按0、5、10、15、20、25六个点进行梯形积分，并除以25 step得到归一化早期AUC：

| 方法 | normalized AUC 0–25 |
|---|---:|
| PG-GiGPO | 39.13% |
| GiGPO | 40.39% |

当前差值为PG-GiGPO低1.26个百分点。基于这段数据，不能声称PG-GiGPO在前25 step学得更快。差距不大、只有单个训练seed且验证有采样噪声，所以也不能提前断言PG-GiGPO更差。必须完成step30–50，因为PG-GiGPO的主要跃升恰好发生在这一阶段。

### 7.3 基线训练稳定性

| 指标 | baseline step1 | baseline step25 |
|---|---:|---:|
| training episode success | 12.5% | 42.2% |
| valid action ratio | 42.7% | 100.0% |
| episode length | 48.35 | 35.53 |
| PPO KL | 0.049 | 0.006 |
| grad norm | 6.893 | 2.624 |

基线也在正常学习，没有明显数值不稳定。初始验证成功率和test score与PG-GiGPO完全一致，支持两次实验使用了相同起始模型和可比的初始评估条件。

## 8. 资源与训练效率

| 实验 | GPU数 | 最大allocated显存/卡 | 最大reserved显存/卡 | 总墙钟时间 |
|---|---:|---:|---:|---:|
| PG phase1 | 4 | 68.904GB | 86.473GB | 25:22:01 |
| PG phase2 | 8 | 54.170GB | 67.949GB | 13:46:32 |
| GiGPO baseline partial | 4 | 68.904GB | 86.473GB | 未完成 |

八卡第二阶段比四卡第一阶段的50 step总耗时少约45.7%，即墙钟加速约1.84倍。但这不是纯硬件扩展benchmark：第二阶段模型更强，episode更短，rollout生成量也更少。因此只能说明八卡配置有效提高了本次实际训练吞吐，不能据此精确计算分布式扩展效率。

显存没有被完全占满是配置设计结果：rollout `gpu_memory_utilization=0.5`、optimizer offload和FSDP共同降低了单卡常驻显存。项目目标是稳定并发和吞吐，不是让显存数字达到100%。

## 9. 评估有效性与局限性

### 9.1 随机验证

训练配置为：

```text
actor_rollout_ref.rollout.val_kwargs.do_sample=True
actor_rollout_ref.rollout.val_kwargs.temperature=0.4
```

但运行日志中的worker kwargs打印了 `temperature=1.0`。目前不能确定这是vLLM初始化默认值还是实际验证请求没有应用0.4，需要审计调用链。

同一个phase1 step50权重在phase1末尾评估为83.6%，合并后作为phase2起点评估为78.1%，相差5.5个百分点。这说明单次128-episode随机验证存在不可忽略的波动。

### 9.2 单训练seed

目前每个算法只有一个训练seed。对于实习项目，可以先用单训练seed加3–5个固定评估seed形成完整闭环；如果要作论文级结论，至少需要多个独立训练seed。

### 9.3 ID而非OOD

当前结果来自ALFWorld in-distribution验证。尚未评估 `eval_out_of_distribution`，因此不能声称对未见任务场景具有泛化收益。

### 9.4 success rate与test score不完全一致

phase2最终success rate高于phase1，但test score低于phase1最终单点。两个指标的聚合方式不同，应以环境任务成功率作为主指标，并单独审计 `val/text/test_score` 的语义。

### 9.5 过程势函数是环境特定的

当前进度势函数依赖ALFWorld真实facts和任务元数据，具有可解释、低成本的优点，但不能直接迁移到WebShop或开放式网页Agent。跨环境迁移需要新的状态进度提取器或学习型process model。

## 10. 结论

### 已有充分证据支持

1. PG-GiGPO的环境、rollout、return和advantage数据链路工作正常。
2. 过程奖励不是退化的全零信号。
3. Qwen2.5-7B在PG-GiGPO训练下，ID验证成功率从23.4%提高到83.6%，继续训练后达到约89.1%。
4. 动作有效率、轨迹长度、KL和梯度指标表明策略能力提升且训练稳定。
5. 四卡和八卡训练、FSDP checkpoint保存、模型合并和权重继续强化学习均已打通。

### 当前证据不支持或尚不足

1. 不能声称PG-GiGPO在前25 step比GiGPO学得更快；当前早期AUC反而略低。
2. 不能声称PG-GiGPO最终优于GiGPO，因为GiGPO尚未完成50 step。
3. 不能将phase1到phase2的全部收益归因于PG机制，因为它们都是同一方法继续训练。
4. 不能声称OOD泛化或跨环境通用性。

## 11. 下一步实验判定标准

首先从GiGPO step25恢复到step50，并计算：

- `AUC_0-30`
- `AUC_0-50`
- steps-to-60%、75%、80%
- step50成功率
- 六类任务成功率
- 平均episode长度

随后对以下候选使用固定任务集合和3–5个评估seed：

- 原始Qwen2.5-7B
- GiGPO step40/45/50中的最佳候选
- PG-GiGPO phase1 step50
- PG-GiGPO phase2 step40和step50

建议采用以下项目结论规则：

- 如果PG在早期AUC明显更高但最终相近：主张更高样本效率
- 如果早期相近但PG最终更高：主张更好的最终策略
- 如果整体相近：将项目定位为环境过程奖励接入、完整工程实现与负结果分析
- 如果PG更差：分析potential shaping偏差，重点检查look任务和过强的 `lambda_process=0.5`

无论最终对照结果如何，当前工作已经构成一个完整的Agentic-RL工程项目；最终报告应以可复现数据为准，不预设方法一定优于基线。
