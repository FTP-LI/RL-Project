# 仰卧释放动作的等预算续训

固定8例中的297和439在仰卧释放分支得到恢复。用种子7409采集3072个训练场景，1560个实际落为仰卧，其中362个满足释放后第3拍的动作和速度条件。把这362条观测的腿部目标作为本次候选的学习样本。[物理准入记录](../getup-pivot-stand-entry/README.md)

两组都从已保存的仰卧起身权重、价值网络和两套Adam状态开始。训练种子7411，每组3072个并行场景、17次更新、每次24拍。两组沿用相同的原奖励、首次承重交接奖励和历史样本保护项；候选多一项腿部动作误差，覆盖十个腿部关节。头颈四个输出保持父策略。两组开始时的物理状态、模型、优化器和随机状态逐项比对。[冻结训练方案](protocol.json)

在VS Code打开本目录的train.log，搜索SUPINE_PPO。一行对应一次完整更新，focus表示这次更新中的早期仰卧样本数。stable只统计这批场景在本次更新最后一拍的姿态。第17次更新已经跨过8秒回合终点，场景重置会影响这一项。判断起身质量时看独立的物理复验。

控制组结束后，在同一个Python进程中再次建立3072场景时显存分配失败，此时候选执行0拍、更新0次。随后将两组分开进程运行，沿用同一份冻结方案。恢复点、逐次指标和8秒原片均按方案中的运行名保存在本机records/experiments目录。

## 结果与复查

每组实际完成17次更新、1,253,376条场景转移。两份最终恢复点均已在CPU上恢复策略、价值网络和优化器；两份ONNX都在同一批3072条观测上输出14个有限关节动作，头颈四个输出与父模型在0.00003rad容差内一致。两组初始状态逐项相同。训练完成后的物理效果用相同释放状态复验。[恢复与导出核验](training-verification.json)

在362条用于指导候选的观测上，十个腿部目标角的均方根误差为父模型0.11848rad、等预算对照0.11830rad、候选0.10119rad。这里衡量模型学到了多少指定动作；这些观测在候选训练中已经使用。是否能多恢复场景，要看固定8例和四姿态计数。

1. 打开[等预算训练双列原片](paired-training.mp4)，左侧为对照，右侧为候选。两组均从8秒回合的起点播放至终点，文件包含201帧。
2. 打开[逐次训练曲线](learning.png)，第5次更新跨过释放点，第17次更新跨过重置点。结合[控制组逐次指标](../../experiments/duck-getup-release-guidance-control-e3072-s7411-20261207/learning-metrics.jsonl)和[候选组逐次指标](../../experiments/duck-getup-release-guidance-candidate-e3072-s7411-20261207/learning-metrics.jsonl)查看每次更新的控制拍数。
3. 在[恢复与导出核验](training-verification.json)中找到arms下的control与candidate，再查看groups中的guidance_inputs。n应为362，target_leg_rms_rad就是上文所列的目标角误差。其他仰卧观测另有1198条，也可查看候选的输出变化。

## 对照和候选权重

|训练分组|仿真推理文件|恢复训练文件|
|---|---|---|
|等预算对照|[仰卧起身ONNX](../../../artifacts/duck-getup-release-guidance-control-e3072-s7411-20261207/policy.onnx)|[策略、价值网络与Adam恢复点](../../experiments/duck-getup-release-guidance-control-e3072-s7411-20261207/model-final.pt)|
|腿部目标候选|[仰卧起身ONNX](../../../artifacts/duck-getup-release-guidance-candidate-e3072-s7411-20261207/policy.onnx)|[策略、价值网络与Adam恢复点](../../experiments/duck-getup-release-guidance-candidate-e3072-s7411-20261207/model-final.pt)|

本阶段文件用于开发复验。最终仿真交付仍按九动作和连续路线的验收结果选取。
