# 两遍原控制为何会有不同的起身结局？

在同一张GPU上，用两个相同的原控制器从同一释放快照各运行420ms，同时记录562、836、297和677。两遍原控制的物理状态、控制器恢复摘要一致。每2ms保存一次执行器输入、广义位置、广义速度，以及每个接触点的几何编号、位置和约束行地址。

**562和836在第一个物理步就出现了数值差异。** 在释放后2ms，两遍重放中两例各有8个接触点。匹配点的位置相同、执行器输入相同，但分配给同一接触点的求解器约束行编号不同，广义速度已有微小差异。836的广义速度最大分量差在18ms首次超过0.001，562在234ms超过同一阈值。行编号变化与速度差出现在同一个采样步，目前无法仅据此判定差异的唯一原因。[逐步读数](physics-steps.csv) · [首次差异](first-differences.csv)

![原控制重放差异](parent-drift.png)

**怎么读图。** 横轴从释放时刻开始计时，灰色竖线是此前仰卧候选发送替换指令的60ms。本轮两遍都运行原控制。纵轴对数刻度，每条曲线表示同一场景两遍重放的最大分量差，完全相等的点省略。广义速度包含线速度与角速度，因此曲线适合定位首次偏离的时间，具体关节和运动方向需要逐分量复查。

**自己核对第一个物理步。** 在XGO-Duck目录打开PowerShell，运行下面的命令。562和836两行的order均为same-order，位置差和执行器输入差均为0，约束行地址变化为True。“接触点列表顺序”和“给接触点分配的约束行”在这里是不同的记录项。

```powershell
Import-Csv records/reports/getup-right-replay/physics-steps.csv |
    Where-Object { $_.release_ms -eq '2' -and $_.scene -in '562','836' } |
    Format-Table scene,order,max_contact_distance_m,matched_constraint_addresses_changed,motor_max_abs,qvel_max_abs
```

**与整段起身有什么关系？** 上一轮右侧卧候选中的失败例在1.5秒时仍明显侧倾。回看三次开发试验各两遍原控制，在实际右侧卧中，1.5秒倾角至少25°共命中14个“场景×重放”，全部未完成起身，同批其余实际右侧卧场景均完成起身。六次重放使用同一开发种子，场景428出现六次。后续单独检验在这类入口短时接入原厂起身策略，继续保留全部场景参与计分。[历史覆盖明细](../getup-side-retry/archived-exposure.csv) · [冻结的接管条件](../getup-side-retry/decision.json) · [上一轮完整九秒成绩](../getup-release-velocity/README.md)
