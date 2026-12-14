# 两次读数之间漏掉了多少头部受力

**控制器连续三拍显示离地，期间仍可能有短暂受力。** 在[三拍交接试验](../rise-head-free-streak/README.md)中，候选实际交接前的8段40ms记录都满足三拍离地，其中7段有头部载荷。297号有3次求解读数大于0，最高约为体重的14.1%。439号有3次，峰值13.7%。677号有2次，峰值10.5%。仅223号在该段10次求解中全部为0。

## 先选对时间段

[交接明细](../rise-head-free-streak/intervals.csv)里，first是首次满足原条件的步号，entry是实际交接步号。上面统计的是以entry结束的40ms，对应last3、prior_positive和prior_peak。下面改为从first开始看40ms，便于比较三个组在相同决策条件下看到什么。

8个实际改变目标的场景，每个场景有原控制甲、原控制乙和候选三条轨迹，共24段。每段有10次4ms求解，22段出现过正载荷。按实际控制器的三拍头部接触标志，有20段连续显示离地，其中18段发生过正载荷。原控制甲、原控制乙和候选分别占6、8、4段。这些是同批轨迹的重复观察，不能用来估计实机漏检率。

|读取方式|22段中检出|漏读|
|---|---:|---:|
|第4和24ms的载荷|2|20|
|第8和28ms的载荷|21|1|
|第12和32ms的载荷|17|5|
|第16和36ms的载荷|10|12|
|第20和40ms的载荷|8|14|
|第20和40ms的控制器接触标志|4|18|

前五行从同一条求解载荷中选两个点。最后一行读取仿真控制器的接触标志。两种信号定义不同，不能把最后两行的差距全部归因于读取时刻。8ms只是在这批片段里命中较多的采样位置。[原厂状态包核对](../board-support-audit/README.md)显示板端没有该头部标志，电脑端下一步要用可读取的关节反馈和惯性测量数据复核。

## 动手数一次

在XGO-Duck目录的PowerShell中执行以下命令。

```powershell
Import-Csv records/reports/rise-head-free-streak/intervals.csv | Where-Object { $_.role -eq 'head-free' } | Format-Table world,first,entry,last3,prior_positive,prior_peak
python scripts/validation/recount_stand_head_sampling.py
```

找到297号，核对351、357、000、3和0.1414801。复算脚本检查24段轨迹和120对模拟读数。再打开[接触慢放](../rise-head-free-streak/contact.mp4)，对照[逐段数据](paths.csv)与[分组统计](summary.csv)。逐段数据的bits列每位代表4ms，1表示该次求解的头部载荷大于0。

[试验方案](../../experiments/stand-head-sampling/protocol.md) · [学习手册](../../../docs/training/sim2real_learning_guide.md)
