# 翻了一整圈，为什么没有进入站稳计时？

本例用种子1257的两遍连续仿真，从滚翻入口第600步起，各重看896个场景。每20ms重新计算一次验收条件，并核对每例触发落地的步号与原控制器记录完全一致。采样覆盖滚翻评分的451个时刻。[两遍整段录像](../online-route-with-entry-receipts/README.md)

|整段路线|滚翻前已退出|进入滚翻但有效转角不足|完成滚翻并准入后续指令|
|---|---:|---:|---:|
|第一遍|8|26|862|
|第二遍|9|23|864|

进入滚翻后失分的26例和23例，机身都曾转过至少358°。规则要求有效转角达到330°。对每例分别取有效转角峰值，再在各遍失分组内取中位数，得到326.23°和324.59°。这49条运行记录的缺口均来自采样时全身未接地的前向转动，侧倾折减为零。两遍可能包含同一场景。

## 跟着244号算一次

1. 打开[逐场角度和接触记录](all-scenes.csv)，筛选world为244。或在XGO-Duck目录运行下面的PowerShell命令。

```powershell
Import-Csv records/reports/online-roll-failure-stages/all-scenes.csv |
    Where-Object world -eq '244' |
    Format-Table role,stage,geometric_at_peak_deg,airborne_discount_deg,lateral_discount_deg,peak_supported_deg
```

2. 第一遍读到358.64°、35.36°、0.00°。几何转角扣去腾空和侧倾折减后，剩323.28°，距离330°还差6.72°。第二遍同样计算得到324.08°。这两遍都还没有开始2秒站稳计时。可以配合[另一组已完成滚翻的553号慢放](../roll-entry-repeated-loss/README.md)，比较计时开始前后画面的变化。
3. 将stage筛为angle，分别查看两遍的air_after_head_deg。这列把一次腾空期间的转角归到上一次接触地面的部位。失分组中，从仅头部接地转入腾空的角度折减中位数分别为27.30°、21.63°；已准入组分别为7.39°、7.17°。各部位中位数独立计算，不能相加成总折减中位数。
4. largest_air_start表示对有效转角峰值贡献最大的一段腾空从哪一步开始。控制边界每20ms读取一次接触标志，同一拍内仍可能短暂接触；要判断是头部先离地还是脚没有及时接住，需对齐拍内接触力和转动记录。

[逐拍复算脚本](../../../scripts/validation/classify_online_roll_failures.py)使用已有完整轨迹。若只下载GitHub工程，可直接用上面的命令复查已发布的逐场结果。
