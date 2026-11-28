# XGO-Duck关键权重与迭代

| 用途 | 权重与结果 |
| --- | --- |
| 原厂首次上机 | 按已安装的运行时及套件版本使用原厂模型。此处保存的[行走](official/xgoduck_walk.onnx)、[起身](official/xgoduck_getup.onnx)、[前滚翻](official/xgoduck_roulade.onnx)与固定官方来源逐字节一致。 |
| 标称连续仿真 | 保存原厂与自训的行走、分姿态起身策略和对应恢复点。种子2256、摩擦1.0的独立首次回合中，872/896完成整个42.5秒路线。动作切换、控制周期、模型与出处见[标称连续路线模型清单](nominal-continuous-simulation.json)。 |
| 低摩擦固定开发复验 | 早段末端接触权重在摩擦0.8、种子1257的第一遍固定复验中完成867/896，第二遍左转117/128。保留[本机ONNX权重](../duck-roll-ppo-early-endpoint-support-matched-e4608-s1265-20261127T181009/policy.onnx)及[最终可恢复检查点](../../records/experiments/duck-roll-ppo-early-endpoint-support-matched-e4608-s1265-20261127T181009/profile-final.pt)。[两次评分、逐场景复算和原片](../../records/reports/nominal-skill-composition/low-friction-multi-entry-roll-bank/successful-roll-retention-paired-training/continuous-route/fixed-development/README.md) |
| 低摩擦训练比较 | 双足承重转正奖励与原奖励组各完成17次学习更新。在种子1257同释放评估中，滚翻前准入原奖励组882/896、候选881/896。该结果与恢复位置见[阶段结果](../../records/handoff/2026-11-22/README.md)。 |
| 仰卧起身足底摩擦分布对照 | 固定摩擦组与分布摩擦组各完成17次学习更新。种子1257、摩擦0.8的同释放评分中，滚翻前准入固定组876/896、分布组882/896。两组ONNX、训练恢复点和哈希登记在[仰卧起身足底摩擦分布阶段记录](../../records/reports/getup-friction-exposure-ppo/README.md)，作为开发对照。 |
| 滚翻承重转角奖励对照 | 两组各完成30次更新。种子1257、摩擦0.8的同入口评估中，原奖励组和承重转角奖励组的滚翻落地持稳分别为860和865/896。两份ONNX、六份已核验恢复点与录像见[滚翻奖励训练对照](../../records/reports/nominal-skill-composition/low-friction-roll-native-load/paired-learning/README.md)，用于开发对照。 |
| 右侧卧重新承重奖励对照 | 两组各完成17次更新。种子1257的同释放评分中，父策略、原奖励续训和32ms候选对150个实际右侧卧均按同一规则评分，按时起身且末段持稳数为147、149、147。两份ONNX和四份恢复点随[右侧卧训练及评分](../../records/reports/nominal-skill-composition/low-friction-right-side-recovery/right-reloading-ppo/shorter-reload-dwell/README.md)归档。 |

`.onnx`用于推理，`.pt`用于恢复或分析训练。静态映射、原厂来源哈希和合成输入的CPU预检见[模型文件清单](key-models.json)和[离线检查结果](../../records/hardware/deployment-preparation/essential-bundle-check.json)。实机按实际应用构建确认关节顺序与控制链路，再进入候选对照。

交付目录中的8份`.pt`已在CPU端按各自记录恢复策略、价值网络和Adam优化器，逐文件核对网络参数、优化器动量张量及输出维度。[检查点恢复结果](../../records/reports/full-motion-training-plan/checkpoint-restore.json)
