# 为什么两遍都停在左转组准入

正式开发种子1257的两遍在线评估均运行22.5秒。滚翻落地分别通过862/896和864/896，均达到812例门槛。两遍各有一个指令组低于准入门槛，程序在发出行走指令前停止。因此本次没有后续20秒的速度、转向与滑移成绩。

|每组128例|站立|前进|后退|左转|右转|左平移|右平移|
|---|---:|---:|---:|---:|---:|---:|---:|
|首遍准入|123|122|126|120|124|122|125|
|复遍准入|126|122|123|121|124|122|126|

左转组门槛为122/128，首遍还差2例，复遍还差1例。首遍8例缺口中，3例在滚翻前未完成站立交接，5例进入滚翻后未完成落地；复遍7例缺口分别为3例和4例。这里的“左转组”指预先分配的场景，这些失分发生时机器人还没收到左转指令。[两遍分项评分](commands.csv) · [六条开发记录的失分位置](command-entry-losses.csv)

## 跟着第404号看站立交接

1. 打开[三栏慢放](handoff-alignment.mp4)。前两栏是第404号的两遍，第三栏是第677号复遍。画面上0ms是各自第一次进入站立混合控制，之后每帧20ms。第404号首遍在第376步交接，复遍在第372步交接。
2. 暂停在0ms。第404号两遍的策略观测倾角分别为13.02°、12.93°，当时仿真机身的几何倾角却分别为16.01°、15.62°。两者来自不同读数，分别保存在[逐帧对照](measured-tilt-at-entry.csv)。
3. 再前进一帧。第404号首遍的观测倾角已升至15.52°，复遍为14.85°。首遍在交接后900ms再次出现头部接触；复遍到第550步仍未出现。末帧观测倾角分别为37.23°和1.40°。[倾角与转速曲线](handoff-alignment.png)
4. 对照第677号。两遍都在第393步开始交接，分别在320ms和300ms再次头部接触。检查站立准入前最后25个观测样本，两遍均有25个倾角超过15°。第672号两遍也都出现同样的25个超限样本。[站稳判据复算](getup-standing-dwell.csv)

在VS Code终端运行：

```powershell
$dir = 'records/reports/online-route-with-entry-receipts'
Import-Csv "$dir/handoff-events.csv" | Where-Object world -eq 404 | Format-Table arm,handoff_step,first_tilt_above_15_ms,first_head_contact_ms,standing_mode_at_550
Import-Csv "$dir/command-entry-losses.csv" | Where-Object { $_.stage -eq 'online_route_with_entry_receipts' -and $_.command -eq 'turn-left' } | Format-Table arm,admitted,before_roll,during_roll
```

第一张表中空白表示到第550步为止未观测到该事件。第二张表回答左转组究竟在哪个动作环节失去了场景。

## 阶段决定

保持当前权重。下一项把第404号两遍按交接时刻对齐，用第672、677号复核，区分单拍姿态读数波动和实际机身向外转动，并核对支撑变化后再选一项改动。每遍在第600步分别保存本地完整快照，文件摘要已经逐一核验。[快照与原始评分凭据](observed-route.json) · [首遍全程录像](selected-first.mp4) · [复遍全程录像](selected-repeat.mp4)
