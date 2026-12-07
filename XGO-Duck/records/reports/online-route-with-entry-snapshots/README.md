# 从在线滚翻入口恢复到七指令准入

在线运行在第600步保存了完整快照。采集器把文件摘要写入尚未创建的分支索引，导致首遍中断。恢复程序校验本地文件摘要，在新进程中逐项还原物理状态和控制器状态，再用冻结策略跑到第1125步。已经把正式采集器的文件凭据改为在场景目录即时写入。[修正后的在线采集协议](../../experiments/online-route-with-entry-receipts/protocol.md)

## 第615步一样，后面会怎样

打开[两个在线入口的同步录像](disk-roll-comparison.mp4)，暂停在第615步。历史回倒例和磁盘恢复例都是右脚离地、头部接触。拖到第709步，历史记录的几何转角回到274.53°，恢复例仍为358.04°。两次运行的入口不同，说明仅凭该帧的右脚和头部两个接触标志，无法判定稍后是否回倒。[两条转角曲线](disk-roll-comparison.png)

## 哪些场景进入了下一段

恢复了896个场景的第600步状态，继续运行525个控制步，到达第1125步。全程未触发头部保护。七组每组分配128例，准入依次为站立122、前进124、后退125、左转123、右转125、左平移124、右平移127，总计870/896。这些数字只给出能够开始该指令的场景数；完整验收还要逐组评估后续20秒动作。[快照和准入凭据](disk-restore.json)

在VS Code的PowerShell终端中，用下载的CSV复核画面：

```powershell
$dir = 'records/reports/online-route-with-entry-snapshots'
Import-Csv "$dir/disk-roll-timeline.csv" | Where-Object { $_.control -in '615','709' } | Format-Table source,control,right,head,geometric_deg
(Get-Content "$dir/disk-restore.json" -Raw | ConvertFrom-Json).command_admission
```

同一快照怎样恢复、关节目标回放为什么会产生另一条轨迹，见[原控制两遍复验](../recorded-entry-native-return/README.md)。
