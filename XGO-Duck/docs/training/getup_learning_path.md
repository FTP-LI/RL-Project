# 从回看起身到理解策略上机

学习整个工程请从[XGO-Duck从仿真训练到实机验证学习手册](sim2real_learning_guide.md)开始。

## 动手看一例：颈部先动，还是左脚先变？

在Windows上用VS Code打开XGO-Duck文件夹。这次只看视频上排的两个机器人：最左边是困难例297，最右边是成功例798。中间两列留到最后再看。

**第一步，先猜。** 打开[颈部与左脚的50倍慢放](../../records/reports/getup-neck-order/neck-order.mp4)。视频底部的毫秒数是仿真时钟。在14ms附近暂停，看两端“颈转速”的读数，再看左脚力矩。颈转速的单位是rad/s；左脚力矩的负号表示地面的作用使机身向外倒。

**第二步，自己查同一遍数据。** 在VS Code选择“终端→新建终端”，选PowerShell，复制以下三行。每对数字先读297，再读798。`target`是策略希望颈部达到的角度，`speed`是关节实际转速，`left_moment`是左脚相对整机质心产生的力矩。

```powershell
$t = Get-Content 'records/reports/getup-neck-order/formal-series.json' -Raw | ConvertFrom-Json
$pair = $t.'original-first'.'297'
$pair | Where-Object { $_.ms -in 2,14,84 } | Format-Table ms,command_ms,target,speed,left_moment -AutoSize
```

**第三步，核对答案。** 2ms那一行的`command_ms=0`，表示目标在释放时就已发出。到14ms，两者的颈速分别为1.610、1.489rad/s。到84ms，两者的左脚力矩分别为-1.140、+0.000N·m。正式判据要求差异持续3帧；想复查，就在命令里再加上相应时刻之后的2ms和4ms。你现在可以从数字独立判断哪个先变了。如果还想排除“一边的左脚刚好没有产生外倾力矩”的情况，再看104ms：这是两边左脚力矩都为负且差异持续3帧的首次读数。

**最后看候选。** 回到视频第三列，看60ms之后颈部目标和实际速度。再打开[对照评分表](../../records/reports/getup-neck-order/README.md)，核对这一次有没有新增站稳的固定案例。局部动作和最终站稳各有自己的读数。

## 想自己训练时，再走这条路线

| 你想完成的事 | 需要认出的东西 | 从哪里开始 |
| --- | --- | --- |
| 选一个动作 | 起身任务名是`Mjlab-StandUp-Flat-XgoDuck`，行走是另一项任务 | [官方中文训练、回放与导出教程](https://wiki.xgorobot.com/xgo/kb/xgo-duck/duck-reinforcement-learning) |
| 确认环境能运行 | 开发电脑用CUDA显卡训练，Python环境使用工程锁定的依赖 | [本机环境、仿真与导出复现](../runbooks/essential_pc_workflow.md) |
| 比较一次修改 | 固定场景、初态和评分方法，保留原控制和候选的视频 | [连续训练记录](../../records/training-current.md) |
| 理解训练到上机的交接 | PPO更新策略，检查点用于恢复训练；验证后导出ONNX供板端推理 | [官方训练仓库](https://github.com/LuwuDynamics/xgoduck_rl) · [本机换模与回退手册](../runbooks/xgo_duck_self_trained_policy_replacement.md) |

如果想往下钻，只选一个问题，例如“膝盖收到指令后实际动了多少”。历次实验的PowerShell命令、轨迹字段和预期读数集中在[起身轨迹进阶练习](getup_trace_exercises.md)。
