# 重力方向晚20ms，为什么反而会提前交接

把原控制、按支撑等待和附加倾角条件各两遍的48条有完整交接记录的轨迹逐拍复算。原始交接步号复现48/48。只把重力方向换成上一拍的值，**38条在原时刻交接，4条提前，6条到原交接时刻仍需等待**。这里只统计交接决定。提前或等待之后的运动要重新仿真才能评分。

![交接步号变化](handoff.png)

## 三个例子

- 原控制复遍677号原本在第350步交接。第348步当前倾角19.906°，上一拍17.196°。19°是允许接手的上限，读旧值时提前两拍，即40ms。
- 按支撑等待乙组297号原本在第354步交接。第350步实测19.000978°，上一拍17.300367°。保留小数才能看清为什么当前值越过19°。使用旧值会在第350步交接。
- 附加倾角甲组465号第349步的两种读数都小于19°。当前13.889°，上一拍15.161°，跨过附加等待用的15°，计划等待由0增加到4拍。实际交接时间仍要看后续状态。

## 如何复查

从[动作时钟记录](clock.csv)中取第二次缩短动作等待的步号。内部动作步推进到375后，再过25拍才到400。按[复算规则](../../experiments/stand-gravity-clock/protocol.md)逐拍检查首次满足条件、决定等待多久、最终发令。读取原有脚底载荷、头部接触、机身高度和角速度。只改变传感器重力方向的读数时刻。比较到两边首次选择不同动作为止。

```powershell
python scripts/validation/recount_stand_gravity_clock.py
$clockDir = 'records/reports/stand-gravity-clock'
Import-Csv "$clockDir/summary.csv" | Group-Object status | Format-Table Name,Count
Import-Csv "$clockDir/timeline.csv" |
  Where-Object { $_.role -eq 'selected-repeat' -and $_.world -eq '677' } |
  Format-Table k,tilt,late_tilt,switch,late_switch
```

在[逐拍记录](timeline.csv)中找第348步。switch为0，late_switch为1。原来[只看交接那一拍](../stand-imu-shift/entry.csv)会看到4条原条件变化。改成从首次允许交接之前开始，共有10条改变交接决定。两个数字的统计时刻不同，不能相加。[汇总表](summary.csv)中的pending表示到原交接时刻仍在等待，空白步号表示后续交接时间待测。

接下来优先在677号和297号首次决策分歧前恢复仿真，按相同快照复核整段持稳与回退。实机保持暂停。
