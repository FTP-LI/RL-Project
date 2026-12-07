# 当前目标与验收条件

## 从同一快照复查站立交接

两组训练场景均先出现左脚持续减载，然后头部受力，随后右脚持续减载。缩短站立策略混合时间、改变第一次输入的动作历史，都未使两例持续站稳。[官方与自训练对照](../records/reports/getup-training-standing-actors/README.md) · [交接时长](../records/reports/getup-training-standing-blend/README.md) · [动作历史](../records/reports/getup-training-standing-history/README.md)。

当前固定8例比较第335拍前的等待，保留后移重心前的完整稳定时间。[冻结方案和验收入口](../records/reports/getup-early-settled-dwell/README.md)。

## 全局任务

完成XGO-Duck电脑端九个动作的训练与验收：摔倒后站起、站立、前进、后退、左转、右转、左平移、右平移、前滚翻。各阶段共用[全程训练计划](training/full_training_plan.md)和[学习手册](training/sim2real_learning_guide.md)。

| 阶段 | 如何判断完成 |
|---|---|
| 定位动作问题 | 在相同初态和同一时间轴上，对照官方模型、已有策略与单项修改，保存实际指令、轨迹和同步慢放。 |
| 复核起身候选 | 在固定8例中，相对现用策略和两遍原控制共同新增至少2例；请求姿态与实际落地姿态下，四种姿态的限时起身通过率均保持。达标后进入续训。 |
| 验收九动作连续路线 | 在摩擦系数0.8下连续跑完整路线，按全程计划分别核验起身、七条运动指令和滚翻。两次开发集验收通过后再启用独立种子。 |
| 交付与复查 | 保存官方与自训练权重、恢复点、各动作对应策略、导出校验及独立验收结果。关键证据更新到手册和GitHub主分支，回读核验。 |

当前在仿真中对照起身时的头部接触与双足支撑。实机操作暂停。

## 当前执行目标

[缩短起身路径中的等待](../records/reports/getup-dwell-timing/README.md)。从第331拍共用快照移除32拍重复目标，核验404和428能否连续站稳满3秒。

[放宽站立接手时的倾角](../records/reports/getup-transfer-tilt/README.md)。从第400拍共用快照，只比较8°与15°接手条件，站立评分保持原值。候选886/896例通过，固定8例共同新增0例。404和428均获滚翻准入，末段分别连续站稳2.38秒和2.52秒。

[双脚接住后让站立策略接手](../records/reports/getup-upright-transfer/README.md)。从第400拍共用状态比较两遍后移路径与一次有条件的站立接手。候选886/896例通过，固定8例共同新增0例。

[抬头前预留后移距离](../records/reports/getup-rearward-reserve/README.md)。在第375至400拍对照规划位移与实际质心位置。场景428在开始抬头时规划后移6.74毫米，实际后移6.27毫米。候选886/896例完成起身并进入滚翻，固定8例共同新增0例。

[双踝修正方向的同状态对照](../records/reports/getup-ankle-polarity/README.md)。223和428的前向越界分别延后80和40毫秒，固定8例仍通过3例。配合逐拍表和慢放复查。

[抬头时用双踝抑制机身前倾](../records/reports/getup-forward-support/README.md)。5例踝角均发生变化，第414拍的质心前向速度均高于两遍原控制，223前向越界提前40毫秒。固定8例仍通过3例。

[在双脚支撑下把颈部转回站立姿态](../records/reports/getup-supported-neck-return/README.md)。第400拍后颈部成功回正，但5例在260至360毫秒时质心已越过双脚前缘。固定8例仍通过3例，保留原权重。

[双膝跟踪余量对起身和交接的影响](../records/reports/getup-knee-reserve/README.md)。9例实际收到修改，固定8例共同新增0例。223连续站稳由两遍2.24秒缩短至1.10秒，请求与实际仰卧的限时通过数均比两遍原控制少1例。

[相同腿部跟踪下的末段目标姿态对照](../records/reports/getup-settled-target/README.md)。428连续站稳3.68秒，切换到站立控制后左脚在第557拍离地；176的切换观测有9/25拍倾角超限。固定8例仍通过3例，沿用原权重。

[末段双足承重时的腿关节跟踪](../records/reports/getup-settled-leg-tracking/README.md)。固定8例仍通过3例。428连续双脚承重且头部离地由20毫秒延至2020毫秒，第550拍倾角15.65°，仍超过15°。可沿逐拍数据复查。

[起身末段的躯干倾角](../records/reports/getup-terminal-tilt/README.md)。在同一存档上，末段倾角规划收紧约5.5度，223和428实测均只减少约0.8度。固定8例共同新增0例。

[用同一个存档复查起身](../records/reports/getup-disk-fork/README.md)。第175拍保存物理状态和控制器历史，用新的进程恢复，比较随后26拍。

[沿前后方向找出428离地前的偏差](../records/reports/getup-planted-ankle-feedback/README.md)。按同一阈值测量，前后方向的偏差比侧向早360毫秒。练习用实测与计划的同方向夹角复算。

[把起身终点抬高8毫米后，脚和头怎样接地](../records/reports/getup-terminal-height-reserve/README.md)。从223的第265拍开始，分别读规划高度、实测倾角和双脚接触，再自己复算固定8例的成绩。

[按跌倒姿态选择滚翻模型](../records/reports/supine-release-roll-actor/README.md)：在相同入口比较两遍自训练滚翻和按姿态切换官方模型，候选完成滚翻落地865/896。

[先移重心再抬头的动力学复验](../records/reports/getup-head-release-balance-physical/README.md)：按同一第175拍复核，固定8例共同新增0例。[复查颈部目标与实测角](../records/reports/getup-neck-target-handoff/README.md)可解释开始起身时关节目标为什么还在机械范围外。

[自身碰撞约束的四组动力学复验](../records/reports/getup-self-contact-physical/README.md)：候选在固定8例中共同新增0例，四组对照的每个场景均已逐项复核。

[起身路径自身碰撞复查](../records/reports/getup-support-path-physical/README.md)中，三组共用第175拍状态。候选在8个场景实际触发，固定8例共同新增0例；223和428规划时头部与躯干严重重叠，实际关节未能跟上。

[双踝调平的同快照复验](../records/reports/getup-pivot-ankle-level/README.md)中，两遍原控制和候选分别有888、888和886例完成起身并进入滚翻。候选实际只触发428，固定8例共同新增0例，保留原权重。

[转正阶段双脚压力中心复查](../records/reports/getup-pivot-pressure-response/README.md)显示428两遍都在第207拍由头部持续承担超过半个体重，第244拍双脚完全卸载。按第299拍的脚底受力位置复查它为什么转正后仍靠头支撑。

[两例起身时的头部重新承重](../records/reports/getup-223-428-load-response/README.md)记录了223和428的两遍2ms回放。先在慢放里找双脚同时承重，再看头部何时重新压地。428在晚段能够转正，但机身仍低于站立下限。

[滚翻颈部动作提前40ms](../records/reports/roll-neck-pulse-timing/README.md)完成三路短程对照。两遍参照和候选分别有860、864、851例完成滚翻落地（各896例）。候选停在短程门槛，继续复查起身与滚翻阶段的失分。

[颈部候选的完整路线复验](../records/reports/neck-contact-full-route/README.md)已归档。两遍左平移准入均为120/128，下一组把颈部脉冲提前40ms，保持幅度和时长。

电脑端交付覆盖起身、站立、前进、后退、左转、右转、左平移、右平移和前滚翻。各动作已有证据、连续路线的原门槛和独立验收顺序统一维护在[九类动作训练总计划](training/full_training_plan.md)。

- 从[滚翻中段颈部俯仰对照](../records/reports/roll-midpoint-neck-contact/README.md)查看本次接触变化、落地和当前晋级决定。
- 从[最新低摩擦路线复验](../records/reports/getup-guidance-full-route/README.md)查看每遍实际运行到哪一拍、各项指令还剩多少场景，以及首次失分阶段。
- 从[仰卧起身配对训练](../records/reports/getup-release-guidance/README.md)下载两组ONNX和恢复点，按[冻结权重复验](../records/reports/getup-release-guidance-evaluation/README.md)区分模型输出误差与实际起身效果。
- 两遍开发路线均达标后进入独立种子2247。实机标定与换模保持暂停。

<details><summary>展开此前各阶段的目标和实验原始记录</summary>



固定8例共同恢复至少2例，且请求姿态与实际落地姿态四项通过率保持后再续训。当前共同恢复0例，下一处复查297在80–84ms提前产生的左脚接触。

[当前进度归档](../records/handoff/2026-11-28/README.md) · [本轮评分](../records/reports/getup-neck-order/verification.json)

</details>
