# 从同一状态复测左髋俯仰

种子1003初态0在第70步右脚腾空，第73步重新接地。我们让模拟器停在第69步末，保存物理状态、控制器缓存、随机数状态和策略输入，然后从这里跑两遍原控制和一遍候选。三遍均按0.20m/s前进。候选仅在第71至74步给初态0左髋俯仰的本步策略目标额外加0.02rad，持续80ms。

**指令实际发出了，左脚仍在地面。** 第74步末，候选左髋实测角比原控制多0.000496rad，左脚最低点比原控制低0.00125mm。三组的右脚均在第73步接地，左脚在第70至89步的每个控制采样点均有接触。两遍原控制记录的动作、双脚力、关节位置、关节速度等12项数组逐元素相同。入口核对包含303个状态字段。[同步慢放](same-state-slow.mp4) · [逐步数据](branches.csv) · [重复性核验](verification.json)

|种子1003初态0|第71步左髋目标|第74步左髋实测角|第74步左脚最低点|第74步左脚竖直力|
|---|---:|---:|---:|---:|
|原控制，两遍相同|−0.4919rad|−0.4453rad|−0.5041mm|1.0714N|
|左髋俯仰候选|−0.4719rad|−0.4448rad|−0.5053mm|1.0825N|

**怎么读这次对照。** 第71步候选目标比自身策略多0.02rad，该步结束时两组实测角仍相同。到第75步，额外指令已经撤掉，关节角差却扩大到0.001174rad。电机和接触约束下的响应存在时差。这个窗口的结果支持结束这项短脉冲试验；它没有验证其他时长、其他关节或实机响应。本次是一个初态的同状态诊断。上一轮六初态评估的确认换脚仍为1/6，训练权重继续沿用原件。[六初态评估](../walk-left-clear/README.md)

### 自己用一分钟复查

1. 打开慢放。左栏和中栏是重复原控制，右栏是左髋候选。先比较左、中两栏的足底高度和载荷，再看右栏。相机每40ms采一帧，数值每20ms更新。
2. 在工程根目录的PowerShell中运行下面命令。先看第71步的目标角，再看第74步的实测角。筛选`left_contact`即可检查足底在每个控制步末是否仍有接触。
3. 打开核验文件。`original_repeat_max_difference`列出两遍原控制每项记录的最大差。全部为0后，才用右栏与左栏的数值做比较。

```powershell
Import-Csv 'records/reports/walk-pitch-fork/branches.csv' |
  Where-Object { $_.env -eq '0' -and $_.step -in '71','74' } |
  Format-Table branch,step,hip_target,hip_actual,left_contact,left_min_mm
```

已准备好本地训练环境和历史权重时，可在训练环境中运行`python scripts/validation/replay_touchdown_substeps.py --group original --fork-pitch <新输出目录>`。结束后用`python scripts/validation/check_walk_pitch_fork.py <新输出目录> <结果目录>`生成逐步对照。[仿真入口](../../../scripts/validation/replay_touchdown_substeps.py) · [分支记录](../../../scripts/validation/walk_pitch_fork.py) · [复算入口](../../../scripts/validation/check_walk_pitch_fork.py)
