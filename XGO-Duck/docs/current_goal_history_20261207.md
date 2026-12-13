# 截至2026年12月7日的阶段目标原文

以下记录按当时的实验条件阅读。下一次执行顺序见[当前目标与验收条件](current_goal.md)。

---

# 当前目标与验收条件

训练已暂停。[本次归档、最后日志位置与恢复入口](../records/experiments/roll-midturn-neck-ablation/README.md)

在开发种子1257的896个场景中，右髋位置补偿实际改变3例，完整起身并进入滚翻892/896。固定8例通过6例，相对现用路线和两遍原控制共同新增且收到修正的有0例。[质心前移、右髋补偿与站稳时长](../records/reports/getup-standing-foot-bearing/README.md)

## 全局任务怎么往下走

|阶段|完成判据|在哪里复查|
|---|---|---|
|七种站立与移动指令|逐项查看站立、前进、后退、左转、右转、左平移、右平移的方向、速度与持稳记录|[电脑端完整训练计划](training/full_training_plan.md)|
|跌倒后起身|同一候选在固定8例中比现用路线和两遍原控制共同新增至少2例，按请求姿态和实际落地姿态统计的四种通过率均≥95%且逐项保持|[准入判定与慢放](../records/reports/getup-standing-foot-bearing/README.md)|
|训练与前滚翻接续|起身准入后启动续训，按相同指令和初态对照权重；在低摩擦42.5秒全程中检查起身、受支撑滚翻、落地站稳和七种指令|[全程评分条件](training/full_training_plan.md)|
|独立验收与交付|开发种子1257连续两遍达到整段852/896、滚翻落地812/896和各指令122/128等既定门槛，再使用独立种子2247；核验官方与自训练模型、恢复点、导出文件及路由|[零基础学习手册](training/sim2real_learning_guide.md)|


右髋俯仰反馈实际改变9个场景的目标。候选完整起身并进入滚翻892/896，固定8例通过5例，相对现用路线与两遍原控制共同新增1例。[右髋俯仰反馈与三组慢放](../records/reports/getup-supported-pitch-damping/README.md)

两个入口仅改变头部偏航后的准入分别为872/896和868/896，最低指令组均为121/128。保留原权重。已按1ms接触力复算转角，下一步检查双脚落地后短暂卸载的时间与实际承重。[单关节慢放与七组计数](../records/reports/roll-entry-head-yaw-only/README.md)·[接触力与评分边界](../records/reports/roll-midturn-solved-loads/README.md)

两个第600步快照的横向重力中位数候选，滚翻落地分别为877/896、865/896，最低指令组分别为123/128、121/128。[244号的两个入口、六组同步慢放和逐场复查](../records/reports/roll-entry-lateral-median/README.md)

换向后二次加速的右髋对照中，候选完整起身并进入滚翻892/896，固定8例通过6例，相对现用路线和两遍原控制共同新增0例。[换向反馈、同步慢放和逐场复查](../records/reports/getup-reversal-yaw-damping/README.md)

## 当前阶段进展

在失分前100ms内，176、223、677号的右脚角冲量均更偏向机身失稳时的旋转方向。每例有3个有效配对，共9个；404号在原控制复遍也未通过，因此没有计作成功参照。左脚在677号的3个配对中只有1个方向相同。右髋偏航反馈实际改变9个场景的目标。候选完整起身并进入滚翻889/896，固定8例通过4例，相对现用路线与两遍原控制共同新增0例。[右髋指令、机身转速与三场景慢放](../records/reports/getup-supported-yaw-damping/README.md)。[接触点示意、同步慢放与逐步复查](../records/reports/getup-standing-yaw-wrench/README.md)

候选实际改变2个场景的关节目标，完整起身并进入滚翻891/896，固定8例通过5例，较现用路线和两遍原控制共同新增0例。继续保留当前权重。已把偏航指令、实测动作与成功例对齐。已用地面接触角冲量核验整机偏航角动量变化。[左右脚载荷曲线、同步慢放和逐项评分](../records/reports/getup-blend-one-packet/README.md)



## 当前在验什么

| 项目 | 已核实 | 当前动作 |
|---|---|---|
| 固定8例起身 | 右髋偏航反馈与两遍原控制均完整通过889/896，固定8例均通过4例。223号连续站稳2.78秒，还差220ms。 | 保留权重。176、223两遍均先出现负向双足力偶，躯干随后先向正向加速。反向后二拍同向判据在223复遍漏检、404成功例误触发。两例第370至373步的累计双脚力偶均已转正，头部接触角冲量为0。换向减速后再次加速且两脚均同向推动的条件，在两遍原控制中均对176、223触发。成功的404、428回放未触发。同快照的触发、实际关节目标及最终评分已完成回读。固定8例共同新增至少2例且四姿态双口径保持后续训。[实际修正与逐拍失分](../records/reports/getup-supported-yaw-damping/README.md) |
| 低摩擦连续路线 | 两遍滚翻落地862/896、864/896；左转组准入120/128、121/128，门槛为122/128。 | 第404号一遍站稳、一遍未站稳。已完成404、672、677的交接对齐，以及244号的六次滚翻与入口权重回读。独立种子2247继续保留。[两遍评分与同步慢放](../records/reports/online-route-with-entry-receipts/README.md) |
| 交付 | 已核对4个官方参照和6个自训练归档文件的哈希。 | 以通过全程验收的策略组合确定最终权重、恢复点和动作路由。[已核对文件](../records/reports/measured-rise-live-planning-route/weight-readback.json) |

## 全局任务

完成XGO-Duck电脑端九个动作的训练与验收：摔倒后站起、站立、前进、后退、左转、右转、左平移、右平移、前滚翻。各阶段共用[全程训练计划](training/full_training_plan.md)和[学习手册](training/sim2real_learning_guide.md)。

| 阶段 | 如何判断完成 |
|---|---|
| 定位动作问题 | 在相同初态和同一时间轴上，对照官方模型、已有策略与单项修改，保存实际指令、轨迹和同步慢放。 |
| 复核起身候选 | 在固定8例中，相对现用策略和两遍原控制共同新增至少2例；请求姿态与实际落地姿态下，四种姿态的限时起身通过率均保持。达标后进入续训。 |
| 验收九动作连续路线 | 在摩擦系数0.8下连续跑完整路线，按全程计划分别核验起身、七条运动指令和滚翻。两次开发集验收通过后再启用独立种子。 |
| 交付与复查 | 保存官方与自训练权重、恢复点、各动作对应策略、导出校验及独立验收结果。关键证据更新到手册和GitHub主分支，回读核验。 |

当前在仿真中对照起身时的头部接触与双足支撑。实机操作暂停。

<details>
<summary>查阅此前目标及对应实验</summary>

## 此前执行目标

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

</details>

<details><summary>展开此前各阶段的目标和实验原始记录</summary>



## 2026年11月阶段归档与发布

以GitHub现有main为起点发布关键结果、代表性慢放及学习手册。验收以远端提交号和关键文件内容核验为准。[阶段归档](../records/handoff/2026-11-28/README.md)

## 颈部指令、颈速与左脚外倾力矩

从第100步同一快照运行三组，各896例。候选在60ms将颈部俯仰目标提高0.10rad，维持20ms。535例收到改动，固定8例中触发7例、共同恢复0例。两种统计口径下的四姿态通过率有分项低于原控制。PPO更新0次。 接续点是297在80–84ms提前出现的左脚接触。 [阶段报告](../records/reports/getup-neck-order/README.md)

## 追踪向外倾倒前的接触力矩

第101步头俯仰目标降低0.025rad、保持20ms。三组各896个场景，候选实际触发533例，覆盖固定8例中的7例。两种统计口径的四姿态通过率均保持，固定8例共同恢复0例，PPO更新0次。 下一步优先核对颈部俯仰的速度贡献何时产生，及其与左脚负角冲量的关系。[证据与复查](../records/reports/getup-support-moment/README.md)

## 起身释放后的头部支撑与持续转正

第100步恢复同一快照，三组各896例。本轮只将释放首步的头横滚目标增加0.04rad、持续20ms。候选在535例中实际施加，覆盖固定案例中的7例。固定8例共同恢复0例，按请求姿态与实际落地姿态统计的四项通过率有分项下降。本阶段PPO更新0次。 下一阶段复查140ms与208ms前向外倾倒逐渐减慢的原因。[阶段证据](../records/reports/getup-release-turn/README.md)

## 头部最近点切换前的分歧

从第137步向前核对躯干、头颈和左脚的时间顺序，再以297和677复查同一快照的单项干预。续训须满足固定8例共同恢复至少2例及请求、实际各四姿态通过率保持。

本轮已完成两原一候选，固定8例共同恢复0例，双口径四姿态通过率保持。完整窗口复查显示成功例在第128、130步已进入直立区。下一阶段优先追查第112步之前的转正差异，再冻结较早快照。[阶段证据](../records/reports/getup-head-edge/README.md)

## 头部增载窗口的右膝补脉冲

从第137步快照对齐297与677。两原与候选均保留接触触发的+0.16rad、20ms第一脉冲，候选仅在80ms后补一次同规格脉冲。固定8例共同恢复至少2例且双口径四姿态均保持才续训。

固定8例有5例收到补脉冲，共同恢复0/8例。请求姿态和实际落地姿态的四项通过率均保持，PPO更新0次。[对照结果](../records/reports/getup-late-knee/README.md)

## 第137步右膝幅度对照

复用已保存快照，保留单次接触触发和20ms时长，比较两遍+0.08rad与一遍+0.16rad。先核对力矩和角速度，再按固定8例与双口径四姿态判定续训。

固定8例有5例实际收到候选偏移，共同恢复0/8例。两种口径下四姿态通过率均保持。PPO更新0次。[阶段报告](../records/reports/getup-knee-amplitude/README.md)

## 头部接力前的接触状态触发对照

从297右脚单支撑时的现场快照运行两原一候选，以677复核。右膝目标只增加0.08rad并保持20ms。固定8例共同恢复至少2例，且请求和实际四姿态保持，才续训。

固定8例中5例实际触发，相对两遍原控制共同恢复0/8例。通过率低于至少一遍原控制的分项为实际落地仰卧、请求仰卧。本阶段PPO更新0次。[快照对照结果](../records/reports/getup-contact-knee/README.md)

## 左脚重新受力后的右脚回接

对齐297、798，以677、344复核；同状态两遍原控制和一次右膝单因素试验。固定8例共同恢复至少2例，且请求与实际姿态各四项均保持，才续训。

正式候选的297实际触发。右膝目标由-0.4620rad变为-0.3820rad，20ms内实测右膝由-0.3039rad变为-0.3071rad（位移-0.0031rad），整段起身未通过。固定8例中有7例收到偏移，相对两遍原控制共同恢复0/8例。相对两遍原控制，通过率下降的分项为请求姿态右侧卧（331/336／334/336／333/336）、实际落地姿态仰卧（518/532／526/535／522/533）。本阶段PPO更新0次。[阶段报告](../records/reports/getup-right-return/README.md)

## 左脚卸载后的重新承重

以历史左脚卸载为零点，798的足底最高约0.02mm，+4ms转为下落，+6ms左脚重新受力时右脚仍承担0.679BW。297的足底升到4.96mm，+62ms才开始下落，+106ms左脚回落时右脚为零，+208ms才重新形成双足持续承重。共同承重窗口起点−22ms时躯干转速已经不同，足底高度差到+10ms才连续达到0.5mm。677先卸右脚，随后左脚卸载到双足回接为100ms；344同策略在观察窗内没有可对齐的左脚卸载。固定8例触发3例，共同恢复0/8例。请求姿态下降项为仰卧（212/224、215/224、214/224）。实际落地姿态下降项为右侧卧（149/152、151/153、148/151）。PPO更新0次。[阶段报告](../records/reports/getup-left-recatch/README.md)

## 首次双足承重中断

将首次双足承重起点对齐后，旧候选297在+22ms先卸左脚，右脚仍承担0.67BW，头部载荷为零。关节与机身角速度变化阈值均取0.5rad/s时，左踝在+6ms、躯干在+8ms达标；阈值取0.25rad/s时两者同为+4ms。头部到+120ms才再次受力。677在+24ms先卸右脚，两例的中断机制需分别判断。成功例798同样先卸左脚，却在6ms后再次双足持续承重；297等待了208ms。固定8例中触发7例，共同恢复0/8例。请求姿态下降项为右侧卧（333/336、335/336、332/336）。实际落地姿态下降项为仰卧（528/536、526/534、526/534）、右侧卧（147/150、152/153、149/153）。PPO更新0次。[首次双足承重中断阶段报告](../records/reports/getup-handoff-exit/README.md)

## 左髋目标向实测角度的传递

旧单步偏移在4ms延迟后完整到达左髋固件。297和677的平均正向力矩在20ms内分别减小0.0904、0.0966N·m，同时约束力矩向相反方向变化。积分64至100ms的实测角速度差，分别得到−0.00375、−0.00212rad新增角度差。固定8例中触发7例，共同恢复0/8例。请求姿态下降项为仰卧（216/224、217/224、215/224）、右侧卧（333/336、331/336、332/336）。实际落地姿态下降项为仰卧（528/536、528/536、525/534）、右侧卧（148/151、147/151、148/152）。PPO更新0次。[阶段报告与慢放](../records/reports/getup-left-hip-drive/README.md)

## 左脚分担与躯干转正

第103步只把左髋俯仰目标减去0.10rad；按两遍原控制、候选排序，场景297双足持续承重的起点为744／660／754ms，场景677双足持续承重的起点为822／804／846ms。固定8例触发7例，共同恢复0/8例。请求姿态分组下降项为仰卧（216/224、216/224、215/224）、左侧卧（224/224、224/224、223/224）；实际落地姿态分组下降项为仰卧（526/534、525/533、524/534）。PPO更新0次。[阶段报告](../records/reports/getup-left-share/README.md)

本轮文档目标为整理目录入口、更新电脑操作手册，并提供可用归档核对答案的学习练习。训练与实机里程碑见下表。

## 右脚首次承重对照结果

历史场景297首次右脚受力后18–26ms，头和双足的载荷同时归零。+24ms时，右膝给足底最低点带来+127.1mm/s的竖直速度分量，足底总速度为−23.5mm/s。同状态候选只在首次受力后给右膝目标增加0.06rad。固定8例触发7例，共同恢复0/8例，四姿态逐项未保持，PPO更新0次。[阶段报告与关键慢放](../records/reports/getup-postcontact-lift/README.md)

下一步先沿现有轨迹追踪左脚何时开始分担，以及随后躯干转正能否持续。用两遍原控制的波动范围筛选有区分度的信号，再确定下一项改动。

## 上一阶段的落脚几何

上一轮膝加速后的297，按控制步登记的接手推迟约40ms；按2ms求解记录实为32ms，其中首次受力晚6ms，首次受力至合格承重多等26ms。第131步，体内关节运动对最低点的竖直速度贡献由两遍原控制的向下变为向上。新对照仅在近地阶段调整右髋侧摆，297接手与较快一遍原控制持平，677提前6ms，但两例均未最终恢复。固定8例覆盖7例，共同恢复0例；请求仰卧从两遍原控制217/224降至214/224，PPO更新0次。[阶段记录与学习入口](../records/reports/getup-foot-approach/README.md)

下一项可优先核对躯干转正怎样改变落脚后的载荷分配，逐例比较第一次完整承重后的足、头与机身运动。

## 右膝指令与接手记录

归档与正式原控制均显示，指令103的右膝目标差随后体现为实际膝速和转角差。正式对照从第1步同状态恢复，仅在指令103、104将实际仰卧起身的右膝目标增加0.08rad，534/896例均收到两步完整偏移。297和677实际膝速均增加；主窗口内，297的右脚接手从两遍原控制的131步推迟至133步，677保持131步。候选累计右脚承重分别为440ms和490ms，均短于各自两遍原控制。固定8例覆盖7例、共同恢复0例；请求仰卧216/224低于原控制第一遍217/224。四姿态逐项保持未通过，PPO更新0次。[右髋膝指令与右脚持续承重](../records/reports/getup-right-knee-catch/README.md)

该阶段提出用已有轨迹比较第123步前的右足离地高度、下落速度和足底相对机身的位置，查明膝盖实际转得更快后，为何触地仍晚。

## 首条颈部指令对照记录

297和677与同姿态成功例对齐后，最早共同的载荷瞬变是指令区间10的头部承重差，持续4ms。首条主动指令100出现颈部目标差；持续的右髋、右膝目标差始于指令103，右膝实际角速度、机身z轴角速度和躯干倾角差分别始于状态104、105、112。正式三路从第1步同状态恢复，仅在实际仰卧起身首步施加精确−0.06rad颈部偏移。463/896个场景实际触发，固定8例覆盖7例、共同恢复0例，实际仰卧526/534低于第一遍原控制528/535。PPO更新0次。[首步颈部对照与复查](../records/reports/getup-early-rotation/README.md)

本阶段筛选已完成。该阶段提出检查指令103时右髋与右膝目标的持续差异，以及右脚实际承重前的姿态。

## 上一阶段结果

297和677与同姿态成功例对齐后，最早一致越过本次阈值的是第112步的躯干倾角，接着在第113步出现右髋目标角差异。第112步同状态对照仅将右髋目标提前增加0.06rad，297、677均实际作用4步，右脚接手时间均与两遍原控制相同。固定8例实际触发7例，共同恢复0例。两遍原控制及候选进入滚翻分别为885、885、886/896；实际右侧卧分别为152、152、151/153。续训门槛未通过，PPO更新0次。[实测与慢放](../records/reports/getup-right-preload/README.md)

该阶段提出的后续诊断是回到第112步之前，对齐机身倾角、角速度和支撑接触，检验倾角分歧是否源自更早的起身姿态。后续候选沿用下表的门槛。

## 待完成目标与执行顺序

截至2026年11月28日，九类单动作与摩擦1.0的42.5秒整段已有独立仿真评分。摩擦0.8仍缺少可重复通过整段的最终候选。髋膝短保持及右髋提前均已完成筛选，当前接续点见本页阶段结果。[最近一次逐例对照与慢放](../records/reports/getup-support-interruption/README.md) · [九类动作原评分与验收标准](training/full_training_plan.md)

| 顺序 | 待完成目标 | 验收与交付 |
| --- | --- | --- |
| 1．筛选起身候选 | 核对首次承重后的足、头与躯干载荷分配，结合成功例选择下一项可验证因素。428按双足接触时段未持续重叠单列，176保留两遍记录。根据最早可重复差异只选一项改动。 | 从干预前同一完整状态做两遍原控制和一组候选，核验实际触发。在固定8例中，相对两遍原控制共同恢复≥2例，仰卧、俯卧、左侧卧、右侧卧的原评分通过率各自达到两遍原控制水平。提交逐例读数和关键窗口慢放。 |
| 2．验证续训收益 | 目标1通过后，使用训练专用种子，从相同权重和优化器状态进行等预算PPO对照，只改变已验证因素。 | 记录有效干预次数、吞吐、曲线、检查点与ONNX；用原评分核对共同恢复、四姿态及非目标动作。VS Code可查看日志和阶段录像。 |
| 3．通过低摩擦整段复验 | 固定候选权重、路由和控制参数。在摩擦0.8、开发种子1257完成两遍42.5秒路线，两遍逐项达标后再用独立种子2247复验。 | 沿用四姿态各≥95%、有效支撑转角≥330°、落地持稳2秒、滚翻落地≥812/896、整段≥852/896、七项指令各≥122/128。分别报告每遍成绩及首先失分的动作。 |
| 4．冻结仿真交付 | 对通过的组合回归跌倒起身、站立、前进、后退、左转、右转、左平移、右平移和前滚翻，以及摩擦1.0标称整段。 | 将官方参照与自训练权重分别登记，关联训练配置、恢复点、策略接口、默认角、路由、哈希及复现命令。整理每项修改与对应效果，保留完整动作视频。[权重与迭代记录](../artifacts/delivery/key_model_iterations.md) |
| 5．完成原厂实机验收 | 可与仿真并行。原厂应用已完成重启自启，舵机15/15在线。优先排查IMU初始化失败，取得持续更新的采样，再逐项确认舵机身份、机械中位及IMU标定。 | 保存重启读回、标定照片、原厂站立与走停录像；核验飞智黑武士4Pro的方向、回中、卸力和断联重连。ToF有效区域为0单独记录复查。[板端实测](../records/hardware/2026-11-22/README.md) · [现场验收表](runbooks/hardware_acceptance_checklist.md) |
| 6．完成自训练策略实机对照 | 目标4和5通过后，备份本机标定及原厂配置，按换模手册依次执行卸力推理、台架默认姿势和地面短动作。 | 核对关节顺序、符号、默认角和动作限幅，记录同条件原厂与自训练表现；切回原厂复核站姿和走停，保存模型哈希、视频和回退结果。[自训练策略换模与回退](runbooks/xgo_duck_self_trained_policy_replacement.md) |

**独立硬件目标。** 自制驱动扩展板已有制作规划。待决定投板后，按制造资料核对、首件装配、分级上电、通信与负载验收推进。现有官方套机可独立完成上述实机目标。[驱动扩展板制作规划](runbooks/xgo_duck_v1_1_board_fabrication.md)

## 已完成实验与历史判断

八例双足支撑中断对照完成。六例在两遍归档轨迹中均发生头部再承重，另两例分别表现为持续交接不足和跨运行变化。第131步共用快照，对照中断侧单次髋膝目标短保持。候选实际调整5/8例，恢复0/8例。四姿态逐项通过率未全部保持。本次PPO更新0次。 [逐例时序、受力与原片](../records/reports/getup-support-interruption/README.md)


同姿态成功例与8例反复卡滞场景在第125至149步出现持续头足承重差异。第124步同状态对照将髋膝目标短时移向成功轨迹。候选实际作用于8/8例，相对两遍原控制共同恢复0例。四姿态逐项通过率未全部达到两遍参照水平。本次筛选结束，PPO更新0次。 [分歧时点、受力与三路录像](../records/reports/matched-getup-head-unload/README.md)

该同状态对照已完成，逐例结果见本页首段。

两遍原控制与候选的滚翻入口分别为886、886、886/896。候选在8例中实际作用于8例，相对两遍原控制共同恢复0例。四姿态逐项通过率达到两遍原控制水平。 [逐例倾角、四姿态评分和冻结配置](../records/reports/persistent-getup-hip-knee-pair/README.md) · [六格动作回放](../records/reports/persistent-getup-hip-knee-pair/getup-comparison.mp4)

本阶段同状态筛选已结束。八例均收到调整，恢复0例，PPO续训门槛为2例。

## 九类动作完整训练

按已有动作验收、低摩擦改进、独立复验和软件交付组织执行。现有九类单动作和摩擦1.0的42.5秒整段有独立证据。当前优先提升摩擦0.8路线的滚翻落地与动作衔接，配置、权重、恢复点、逐场景成绩和视频按运行编号归档。实机按已有现场验收表执行。[训练总计划](training/full_training_plan.md)

开发种子1257、摩擦0.8和896个场景的三路短对照已核验。原控制、双踝微调及双踝加失败后抬颈的滚翻落地分别为857、855和859/896。三路均在原22.5秒准入检查处结束，联合组左转119/128、右转121/128，逐指令准入为122/128。两种踝部改动后100ms双足同步承重时长变化的中位数均为0ms。[三路配置、实际关节目标、原评分和原片](../records/reports/nominal-skill-composition/low-friction-multi-entry-roll-bank/support-duration-paired-training/continuous-route/guarded-route/bilateral-ankle-and-failed-clearance-screen/README.md)

下一阶段优先改善低摩擦起身后的站稳。四次父权重原轨迹的共同失分有8例，其中7例实际仰卧、1例实际右侧卧。八个场景均保持头足接地并在滚翻前停留于起身模式。用独立训练种子选取同类支撑状态，比较头部支撑下髋或膝的实际载荷交接与转正时序。开发对照从改动前快照做两遍原控制和一路候选，候选相对两遍原控制均恢复至少2个反复失分场景并保持四姿态覆盖。七指令准入全部达标后，再进行两遍42.5秒完整开发和独立种子2247复验。[四次原轨迹与八个场景的复算](../records/reports/nominal-skill-composition/low-friction-multi-entry-roll-bank/support-duration-paired-training/continuous-route/guarded-route/bilateral-ankle-and-failed-clearance-screen/physical-readback.json)

两批归档权重7路已按原第600步核对。其中仰卧首次承重原奖励续训对照恢复1个反复失分场景。下一步核对同类训练状态的髋膝转正信号，再开展近时点同状态对照。[已归档权重的共同失分场景读回](../records/reports/nominal-skill-composition/low-friction-multi-entry-roll-bank/support-duration-paired-training/continuous-route/guarded-route/bilateral-ankle-and-failed-clearance-screen/archived-getup-entry-recovery.json)

四路带分支保护的对照已出分。开发种子1257、摩擦0.8，父权重与承重时长候选的滚翻及落地为867/896和844/896。父权重的左平移为121/128，候选的站立、左转和左平移分别为117/128、119/128和116/128。候选同场景恢复17例、丢失40例，其中39例首失于有效支撑转角。两遍原奖励组在第1067步和第1071步触发头部保护，均按实际触发帧结束。[四路原评分、逐场景复算与原片](../records/reports/nominal-skill-composition/low-friction-multi-entry-roll-bank/support-duration-paired-training/continuous-route/guarded-route/README.md)

配对续训已验证。两组使用训练专用种子1267与同一CUDA零步状态，各完成31次更新和3,428,352条场景转移。候选两段分别有105,287和10,374个场景控制步实际改变计酬。首次观察读取中断的5次更新及654,336条转移单独归档。两个ONNX、各组四个恢复点、曲线和四段7秒原片已核验。[配对训练与阶段记录](../records/reports/nominal-skill-composition/low-friction-multi-entry-roll-bank/support-duration-paired-training/README.md) · [配对结果](../records/reports/nominal-skill-composition/low-friction-multi-entry-roll-bank/support-duration-paired-training/observer-recovery/paired-training-results.json)

固定权重预检已通过。两个窗口分别在106,477和13,526个场景控制步改变计酬，合并覆盖全部2,647个归档入口。三个回合在6.72秒的末段持稳比例分别为94.79%、94.44%和94.51%。新奖励按5次4ms求解的无承重比例减计原转角奖励，单步最多25%。训练与开发沿各自时钟采集，独立种子2247在两遍完整开发复验通过后启用。[预检结果、配置、曲线与原片](../records/reports/nominal-skill-composition/low-friction-multi-entry-roll-bank/support-duration-preview/README.md) · [信号选择依据](../records/reports/nominal-skill-composition/low-friction-multi-entry-roll-bank/successful-roll-retention-paired-training/continuous-route/fixed-development/head-load-neck-offset/ankle-transfer/same-scene-contact-duration.json)

踝部微调的同场景复算已核验。开发种子1257、摩擦0.8，候选的左转122/128、左平移123/128，后退121/128。仅比较一边通过、另一边首个失分为有效支撑转角的场景配对时，按整个20ms内1ms载荷计算的指标在左转8/11、后退7/11对中方向与原结果一致。只看末4ms时分别为7/11、1/11。[同快照评分、原片和复算](../records/reports/nominal-skill-composition/low-friction-multi-entry-roll-bank/successful-roll-retention-paired-training/continuous-route/fixed-development/head-load-neck-offset/ankle-transfer/README.md)

颈部微调第一次重新释放的滚翻及落地为867/896，左转121/128，在22.5秒结束。左转7个失分里，3个停在起身，4个停在有效支撑转角。3个转角失分在颈部微调窗口之外仍有足以覆盖缺额的原轨迹角度，第642–646步的5个未计区间已实测足底承重。[逐场景原读数](../records/reports/nominal-skill-composition/low-friction-multi-entry-roll-bank/successful-roll-retention-paired-training/continuous-route/fixed-development/head-load-neck-offset/full-development/residual-left-turn.json)

头部承重时颈部微调的同状态三路短对照已核验。两遍原策略与微调组分别有859、856和866/896完成滚翻及落地。微调组左转122/128、左平移125/128，所有指令准入达标。实际微调覆盖886个滚翻场景，采用同一物理时钟和原评分。[三路证据和原片](../records/reports/nominal-skill-composition/low-friction-multi-entry-roll-bank/successful-roll-retention-paired-training/continuous-route/fixed-development/head-load-neck-offset/README.md)

原滚翻时序已逐例复现。种子1257、摩擦0.8的8个新增失分场景，第二遍有效支撑转角平均减少25.79°。在各自有效支撑转角峰值时刻，几何转角的配对平均差约0.002°。有效转角减少最多的是第627–638步。实际保存的1ms数据中，第二遍22个原评分点无接触的正向区间各承重15–20ms，其中11个末次求解仍为头部承重。[时序与实际载荷](../records/reports/nominal-skill-composition/low-friction-multi-entry-roll-bank/successful-roll-retention-paired-training/continuous-route/fixed-development/README.md)

固定开发复验及左转失分复算已完成。种子1257、足底摩擦0.8，第一遍867/896完成42.5秒，第二遍左转117/128并在22.5秒结束。两遍逐场景对照中新增8个失分，均因有效支撑转角不足，另有2个场景恢复准入。下一阶段对齐这8个场景的原轨迹、落点和承重时序，选择最早产生差异的时段做同状态短对照。独立种子2247保留，沿用两遍完整开发都达标的启动条件。[固定复验、逐场景复算与原片](../records/reports/nominal-skill-composition/low-friction-multi-entry-roll-bank/successful-roll-retention-paired-training/continuous-route/fixed-development/README.md) · [训练总计划](training/full_training_plan.md)

成功滚翻动作保持四路原路线对照已核验。四路均有886/896进入滚翻，续训起始权重以866/896完成42.5秒并逐指令过线。保持组前进126/128、左平移123/128，后退和左转各121/128，结束于22.5秒。上轮聚焦的右转7例和左平移3例本轮四路均准入。[四路评分、同轨迹载荷与原片](../records/reports/nominal-skill-composition/low-friction-multi-entry-roll-bank/successful-roll-retention-paired-training/continuous-route/README.md)

成功滚翻动作保持配对续训已核验。两组从同一早段末端接触策略、价值网络及Adam状态恢复，各31次更新和3,428,352条场景转移，前4次仅更新价值网络。两组后27次使用相同的540个成功动作小批次，归档中该损失均值为对照组0.35741、修改组0.03608。两套ONNX、恢复点、曲线和四段完整7秒原片已留档。[配对续训、冻结配置及媒体](../records/reports/nominal-skill-composition/low-friction-multi-entry-roll-bank/successful-roll-retention-paired-training/README.md)

低摩擦连续路线同步验收已完成。开发种子1257的896个场景从同一第600步快照出发，承重转角续训权重两遍和早期承重连续性续训权重分别完成857、854和854例滚翻及落地。左转准入依次为121、119和119/128，原门槛122/128。三路均在22.5秒准入检查处结束。[三路配置、原评分及载荷](../records/reports/nominal-skill-composition/low-friction-multi-entry-roll-bank/early-support-paired-training/continuous-route/synchronous-scoring-pair/README.md)

固定权重预检已通过。保持实际法向力计酬，只在起滚后0.54–0.76秒将端点无接触时的当步进度计酬调低25%。种子1265访问2,647个训练专用入口，1,970个实际改变计酬，两回合6.72秒持稳率为94.70%和93.92%。[固定权重数据、曲线和完整原片](../records/reports/nominal-skill-composition/low-friction-multi-entry-roll-bank/early-endpoint-reward-preview/README.md)

早段末端接触配对续训已核验，两组各31次更新和3,428,352条场景转移。前4次价值更新保持策略权重一致，最终保存点与ONNX均通过核验。两组共四段完整7秒原片。[同恢复点、计酬、检查点和原片](../records/reports/nominal-skill-composition/low-friction-multi-entry-roll-bank/early-endpoint-paired-training/README.md)

三路原路线评估已完成。开发种子1257、摩擦0.8，从同一第600步快照出发。对照两遍和修改组的滚翻落地分别为866、867和861/896，左转准入分别为120、120和122/128。修改组右转120/128、左平移121/128。三路均在22.5秒的原七指令准入处结束。右转7例和左平移3例在两遍对照均准入，修改组均因有效支撑转角不足失分。保护场景的固定轨迹复算中，两段实测承重转角合计覆盖10例角度缺额。[原路线和逐场景载荷](../records/reports/nominal-skill-composition/low-friction-multi-entry-roll-bank/early-endpoint-paired-training/continuous-route/README.md)

成功滚翻动作保持预检已通过。首次采样在第27步发现扣除编码器零偏前后的目标差异，恢复采样逐项核对原始动作、名义目标、零偏及施加目标。固定权重、种子1266，三个7秒回合访问2,647个训练专用入口，2,566个达到原330°有效支撑转角及2秒落地持稳判据。三批分别保留850、861和855个入口，两个时窗各30,792条同观测动作记录。[首次采样停点](../records/reports/nominal-skill-composition/low-friction-multi-entry-roll-bank/successful-roll-retention-preview/collection.json) · [逐批评分、数据和完整原片](../records/reports/nominal-skill-composition/low-friction-multi-entry-roll-bank/successful-roll-retention-encoder-bias/README.md)

种子1257、摩擦0.8的两遍同释放承重参照已完成。两遍通过原四姿态并分别有883/896和887/896进入滚翻，左转组均为125/128。在两遍通过的527和528个实际仰卧场景中，首次交接后32ms再次头部承重的记录均为0。每遍各有3个失分场景完成80ms实际交接并随后出现再次头部承重。场景297在两遍分别在交接确认后38ms和8ms开始再次承重。[同步载荷、髋膝和两段12秒原片](../records/reports/nominal-skill-composition/low-friction-roll-supported-landing/original-route-repeat/supine-transfer-pair/native-getup-roll-load/post-transfer-reference/README.md)

80ms双髋双膝目标保持的三路同释放对照已完成。候选实际作用于533个场景，单关节目标偏移至多0.02rad。原四姿态与各指令滚翻前准入通过，左转组依次124、125和125/128，方案相对两遍参照分别净增1例和0例，继续资格为各净增至少2例。场景574保留原准入，297、404和677三路均未进入滚翻。[三路评分、力矩和三段12秒原片](../records/reports/nominal-skill-composition/low-friction-roll-supported-landing/original-route-repeat/supine-transfer-pair/native-getup-roll-load/post-transfer-reference/target-hold-trial/README.md)

在扩展测量中，第642–643步的1ms载荷复算发现，两个续训策略的原转角失分场景分别有13/21和7/14记录到足底先承重、末4ms承重条件中断及原端点无接触。该次测量的两个左转组各125例完成滚翻。与先前四路评分对齐后，128个左转场景的根部位置差第95百分位在释放第100步为0.79mm，到滚翻第600步为19.38mm，随后转入共同快照下的同步评分。[滚翻足底载荷与入口状态差](../records/reports/nominal-skill-composition/low-friction-multi-entry-roll-bank/early-support-paired-training/continuous-route/extended-load-validation/README.md#原评分端点前的足底承重)

扩展载荷测量已完成。开发种子1257、摩擦0.8，两套续训权重共用本次第600步快照，均有885个场景进入滚翻，21秒时分别有864/896和871/896完成原滚翻及落地。两组各保存560次同步1ms位姿和法向力读数。按各组转角失分场景计算，第627–638步与第639–650步的四项结果中，原20ms评分点无接触的正向角度有84.71%至87.72%实际发生在有载荷的求解区间。[扩展实测、评分和两段21秒原片](../records/reports/nominal-skill-composition/low-friction-multi-entry-roll-bank/early-support-paired-training/continuous-route/extended-load-validation/README.md)

多入口训练库已核验，共2,647个真实滚翻入口。固定权重预检访问了全部入口，种子1260、1262和1263分别有880、884、877个不同入口实际改变计酬。两次迟段持稳率为94.40%和94.25%。[逐批载荷与预检原片](../records/reports/nominal-skill-composition/low-friction-multi-entry-roll-bank/README.md)

两组等预算续训已核验，均完成31次更新和3,428,352条场景转移。两组的ONNX、恢复点、训练曲线和四段7秒回合均已归档。摩擦0.8、种子1257的四路从同一第600步出发，滚翻落地为父策略两遍861、863/896以及承重转角续训856/896、早期承重续训861/896。四路均在22.5秒结束，早期承重续训组的左转准入为117/128，门槛为122/128。[续训证据](../records/reports/nominal-skill-composition/low-friction-multi-entry-roll-bank/early-support-paired-training/README.md) · [四路评分及原片](../records/reports/nominal-skill-composition/low-friction-multi-entry-roll-bank/early-support-paired-training/continuous-route/README.md)

左转组的4个共同起身失分均为实际仰卧，其中3例在首次符合双足接触条件后20、60和160ms开始连续头部回触。全部533个实际仰卧场景中，原起身和站稳均通过的525例中回触数为0，8例失分中的6例完成早期接触序列，随后均回触。下一阶段从同一释放状态核对首次交接后的头部与两足实际法向力、髋膝目标与力矩，并纳入原通过场景作为保护样本。滚翻沿用原330°、落地持稳和七指令门槛，两遍整段开发通过后使用独立种子2247。[转角缺额与仰卧回触](../records/reports/nominal-skill-composition/low-friction-multi-entry-roll-bank/early-support-paired-training/continuous-route/README.md#左转组的起身与滚翻缺额)

四路同释放交叉对照中，原策略866/896、仰卧首次承重与承重转角滚翻联合策略870/896完成42.5秒。联合策略两遍固定复验的左转及左平移准入均为121/128和120/128，门槛各122/128。两遍在这两个指令组各有4例滚翻转角失分，左转还有3例和4例仰卧起身失分。第600步滚翻入口的两遍根部位置差第95百分位为14.60mm。下一阶段用多个真实滚翻入口覆盖第627–638步承重时段，并核对实际仰卧的早期交接与末段持稳。保留原四姿态、滚翻、落地和七指令门槛，独立种子2247预留。[四路评分和原片](../records/reports/nominal-skill-composition/low-friction-roll-supported-landing/original-route-repeat/archived-actor-cross/README.md) · [固定复验及逐场景归因](../records/reports/nominal-skill-composition/low-friction-roll-supported-landing/original-route-repeat/archived-actor-cross/development-repeat/README.md)

低摩擦原评分滚翻载荷复验及逐场景归因已完成。两遍原策略共用第642步现场状态，均通过原四姿态起身，于22.50秒停止。左转准入各119/128，右平移为120/128和119/128，门槛均为122/128。仅补回第643步转角时，左转两遍的准入上界各为121/128，右平移第二遍同为121/128。两遍左转都包括4个实际仰卧起身失分和5个滚翻转角失分，右平移失分均为滚翻转角不足。后续分开核对仰卧承重交接与滚翻多时窗支撑，按同状态保护样本验证局部改动。独立种子2247预留。[现场状态复验、评分和两段原片](../records/reports/nominal-skill-composition/low-friction-roll-supported-landing/original-route-repeat/scoring-context/README.md)

滚翻支撑脚延续承重对照已完成。候选调整477个场景，恢复5例第643步接触，其中1例同时延长真实承重16ms。第643和644步分别丢失3和22处原策略共同地面支撑，新增头部承重为0。固定策略路线的3个左转滚翻失分场景在第643步均无接触，两遍短段参照的同编号场景均保持接触。固定路线与短段在第100步释放时只匹配705/896。下一阶段在完整路线控制器内从同一现场保存状态建立失分和保护样本，再评价局部调整。原330°、落地持稳、七指令和42.5秒门槛继续用于验收，独立种子2247预留。[足底承重对照、状态对齐和原片](../records/reports/nominal-skill-composition/low-friction-roll-supported-landing/original-route-repeat/supine-transfer-pair/native-getup-roll-load/sole-hold-trial/README.md)

仰卧起身与滚翻的同释放载荷对照使用摩擦0.8、种子1257，896个场景共用第100步状态。两路均通过原四姿态，各883个场景进入滚翻。左转组滚翻前准入为父策略124/128、首次承重时长奖励123/128。场景458第643步两路边界均无接触，边界前20次1ms求解分别有20次和19次实际承重。32ms再次承重在正式随机轨迹中触发16/1,590例，对应续训预检门槛为32例。统一偏移4ms和8ms的归档估计均保留最弱指令组74.0%的原接触机会，保护线为95%。[原生载荷、行动时序与仿真原片](../records/reports/nominal-skill-composition/low-friction-roll-supported-landing/original-route-repeat/supine-transfer-pair/native-getup-roll-load/README.md)

摩擦0.8、开发种子1257的固定策略两遍复验均通过四姿态起身，滚翻落地和再站稳各865/896，22.50秒的左转准入均为120/128。两套仰卧权重的原生4ms档案统一按2.20–3.50秒窗口复算。两套权重分别有10/13和7/13个原失分场景未完成首次承重交接，通过场景中有1/520和0/521例触发该判据。种子2247预留给完整路线独立验收。[两遍复验、归因及原片](../records/reports/nominal-skill-composition/low-friction-roll-supported-landing/README.md#固定策略425秒路线复验) · [两套权重首次交接复算](../records/reports/nominal-skill-composition/low-friction-roll-supported-landing/original-route-repeat/supine-initial-transfer-signal.json)

固定权重试采样已通过。摩擦0.8、种子5623的1,590个实际仰卧场景中，1,532个在2.20–3.50秒完成连续80ms的首次承重交接。58个未完成场景中有55个取得部分奖励，实际支付与原生4ms载荷复算一致。原奖励组和首次承重时长奖励组已分别完成17次配对训练更新，各采样1,253,376条转移。两组的ONNX、检查点、8秒原片和训练曲线已归档。[试采样结果与原片](../records/reports/nominal-skill-composition/low-friction-roll-supported-landing/original-route-repeat/supine-stochastic-preview/README.md) · [配对训练结果、权重和曲线](../records/reports/nominal-skill-composition/low-friction-roll-supported-landing/original-route-repeat/supine-transfer-pair/README.md)

种子1257的三路开发评估完成。父策略、原奖励续训和首次承重时长奖励分别有524、525、527/535个实际仰卧场景按时起身并末段持稳，三组均通过原四姿态门槛。左转组的滚翻前准入分别为124、124、125/128。首次承重时长奖励对父策略净增1例，本轮整段准入需要净增2例。三组共同失分的实际仰卧场景为297、404和677。下一阶段在共同释放后核对这些场景的真实头部与足底载荷，分别定位首次交接、再次承重和滚翻0.86秒的支撑转角，再按原门槛选择改动。[三路评分、髋膝及并排回放](../records/reports/nominal-skill-composition/low-friction-roll-supported-landing/original-route-repeat/supine-transfer-pair/README.md#同释放开发评估)

低摩擦路线的失分已定位到滚翻进入和着地交接。种子1257、摩擦0.8的两路对照中，父策略与原奖励续训的实际右侧卧按时起身且持稳为148和150/151，两路在22.5秒的七指令准入结束。续训组后退120/128，8个未准入场景中7个有效支撑转角低于330°，1个未进入滚翻。下一阶段用同状态对照验证载荷与正向转角能否同时改善，按原落地和七指令门槛验收。1ms卸载时长留作诊断，独立种子2247继续保留。[逐场景归因、曲线和两段22.5秒原片](../records/reports/nominal-skill-composition/low-friction-right-side-recovery/right-reloading-ppo/original-reward-route/README.md)

32ms重新承重候选和原奖励对照均完成17次更新，候选在105个奖励窗控制步中63步支付代价，累计0.288。种子1257同释放评估中，父策略、原奖励续训、32ms候选对150个实际右侧卧场景按时起身并持稳147、149、147例。三组均达到原四姿态门槛。[训练与三路12秒原片](../records/reports/nominal-skill-composition/low-friction-right-side-recovery/right-reloading-ppo/shorter-reload-dwell/README.md)

低摩擦右侧卧的同释放髋膝对照已完成。种子1257的三组实际右侧卧按时起身且末段持稳分别为151、151和149/153。场景428在三组中均保持约34.6°末段倾角。两遍原策略的4条实际右侧卧失分记录中，有3条先完成至少80ms的头部卸载和双足承重，随后头部再次承重。较早的左髋膝对照改变了场景9的扭矩与重新承重时长，该场景仍未持稳。[两次同释放对照与12秒回放](../records/reports/nominal-skill-composition/low-friction-right-side-recovery/README.md)

两组右侧卧奖励配对各完成3,072场景、17次更新，四份保存点、两份ONNX及两段8秒原片均已核验。候选在活动窗内有377个实际右侧卧场景，新增代价累计为0。固定父权重按正式PPO的随机路径复测，在378个实际右侧卧中只有1个达到80ms再次承重并支付代价。[原生4ms载荷核验](../records/reports/nominal-skill-composition/low-friction-right-side-recovery/native4ms-supported-reloading/README.md) · [奖励配对、权重和运行记录](../records/reports/nominal-skill-composition/low-friction-right-side-recovery/right-reloading-ppo/README.md)

种子2246的低摩擦独立验收共855/896落地持稳，实际右侧卧起身133/143，门槛136/143。前进117/128、左转120/128，在第22.5秒结束。复算已区分未进入滚翻与有效支撑转角不足。完整路线继续用原四姿态、330°有效支撑转角、滚翻落地812/896、整段852/896和逐指令122/128验收。下一次独立确认预留种子2247。[独立评分、逐场景归因和原片](../records/reports/nominal-skill-composition/low-friction-roll-native-load/independent-route/README.md)

种子1257同入口对照中，原厂滚翻第一遍通过42.5秒路线869/896，七指令均达到122/128。两组训练滚翻落地持稳为860和865/896，承重转角奖励组前进准入120/128。两组各完成30次更新并导出ONNX，原片、曲线和权重随阶段记录归档。[同入口开发四段原片](../records/reports/nominal-skill-composition/low-friction-roll-native-load/continuous-route/README.md) · [训练结果、曲线与权重](../records/reports/nominal-skill-composition/low-friction-roll-native-load/paired-learning/README.md)

滚翻训练入口已用训练采集种子1260核验881个场景，4,608场景CUDA重置对照已通过。承重转角奖励的原生4ms载荷、奖励支付和重置已逐步复核。[样本、连续承重与CUDA重置](../records/reports/nominal-skill-composition/low-friction-head-support-continuity/README.md) · [原生4ms固定权重核验](../records/reports/nominal-skill-composition/low-friction-roll-native-load/README.md)

总任务覆盖跌倒起身、站立、前进、后退、左转、右转、左平移、右平移和前滚翻，以及这些动作的连续切换。仿真各阶段保留可在VS Code查看的状态、曲线、视频、配置、逐场景结果和关键权重。实机试装按已有现场验收流程推进。[九类动作训练总计划](training/full_training_plan.md)

## 此前的低摩擦开发记录

低摩擦滚翻支撑对照已完成。共同起身通过四姿态原门槛，两个原厂分支及低摩擦滚翻训练权重的落地持稳分别为861、865和860/896。两遍原厂有34个场景结果不同，唯一共同转角失分的场景36在早段出现头部承重时点差异。下一阶段以重复参照中稳定重现的失分为依据，验证头部连续承重及原330°有效支撑转角。各组沿用原滚翻落地、逐指令和42.5秒整段门槛。独立种子2246留待开发验收通过。[同入口评分、支撑载荷与原片](../records/reports/nominal-skill-composition/low-friction-roll-support-recovery/README.md)

低摩擦起身权重同释放对照中，种子1257的摩擦分布续训权重按时起身并末段持稳885/896，通过原四姿态起身门槛。前进和左转分别有125、123/128个场景准入，左平移120/128。左平移未准入的8个场景中有5个滚翻有效支撑转角低于330°，另3个未入滚翻。该权重用于随后的共同起身。进入完整路线后沿用0.115m/s内部前进输入。[起身及滚翻分项和同期录像](../records/reports/nominal-skill-composition/low-friction-getup-weight-comparison/README.md)

低摩擦滚翻步长对照已归档。整段1ms候选的拟左平移入口121/128，门槛122/128。完成42.5秒的参照组总体862/896，前进整段117/128，其中6个场景在进入前进后单独因偏航失分。下一阶段分别评估前进单脚支撑中的偏航和滚翻实际支撑转角，达到原局部及整段开发门槛后推进续训与独立确认。[阶段报告、视频与偏航复算](../records/reports/nominal-skill-composition/low-friction-full-roll-clock/README.md)

前进右脚单支撑同状态反馈对照已完成。摩擦0.8、种子1257的两遍原反馈和候选的前进整段通过数分别为118、119、118/128。候选相对两遍原反馈的配对平均绝对偏航分别下降0.002165和0.001947rad/s。下一阶段优先检查滚翻首1.2秒的支撑交接，57条支撑转角失分轨迹中有39条在滚翻开始后0.84或0.86秒出现最大扣角。结合物理载荷验证该时窗，再比较候选与同状态原方案。独立低摩擦种子2246继续保留。[前进对照报告和回放](../records/reports/nominal-skill-composition/low-friction-forward-right-feedback/README.md) · [滚翻支撑时窗](../records/reports/nominal-skill-composition/low-friction-full-roll-clock/roll-support-window-readback.json)

低摩擦滚翻支撑交接实测与短回放已完成。种子1257、摩擦0.8的滚翻及落地持稳为849/896，22.5秒处结束于七指令准入。28个实际支撑转角失分场景的148个末端无接触区间均有内部承重，90.3%的正向子步转角发生于承重时。40ms固定输入回放的两遍参照均未达到0.15mm末端复现容差。下一阶段从完整CUDA状态对照，逐4ms记录执行器写回的关节摩擦和阻尼，再按原330°有效支撑转角和落地持稳核验闭环效果。完整路线满足总体852/896、各指令122/128后，进入2246独立验收。[载荷、几何、短回放和22.5秒原片](../records/reports/nominal-skill-composition/low-friction-roll-contact-load/README.md)

完整状态的低摩擦足底交接对照已完成。首轮第638步保存点跨三时点校准为595/896，修正参照结果写入后，从第640步恢复并在第642与643步得到859/896个配对场景。双踝目标短调在两个时点恢复8次评分接触、新增14次失接触，候选留作交接诊断。下阶段按实际承重变化选择接手足，比较单侧控制在连续载荷与原评分上的效果，再推进符合门槛的完整路线。低摩擦独立种子2246留到开发验收后。[原始记录、三段原片与受力曲线](../records/reports/nominal-skill-composition/low-friction-roll-sole-support/README.md)

左足单侧控制已完成。摩擦0.8、种子1257的854/896个场景通过评分时点的配对校准。37个左足接手事件中，5个的最长无承重间隔短于两遍参照，3个更长。候选恢复9次评分接触、新增16次失接触。滚翻交接继续以实际承重与原评分同时改善为准入条件。[单侧对照、运行记录与原片](../records/reports/nominal-skill-composition/low-friction-roll-receiving-sole/README.md)

低摩擦前进输入的42.5秒路线对照已完成。种子1257的两遍原输入各通过858/896，0.115m/s内部输入通过863/896。候选在原0.15m/s评分下通过全部121个准入前进场景，两遍参照均为116/121。前进与左转进场各121/128，各缺1个场景。下一阶段提高起身和滚翻后的指令准入，重点核对首1.2秒的真实承重与有效支撑转角。完整路线达到总体852/896且各指令122/128后，使用保留种子2246独立确认。[完整路线、偏航复算和运行原片](../records/reports/nominal-skill-composition/low-friction-forward-input-route/README.md)

滚翻前双髋下探对照的候选，相对两遍原髋目标的首次连续承重配对中位数均提前1ms，持续时间中位数变化均为0ms，该轮左转准入最高119/128。此前42.5秒路线中，15个未进入滚翻的场景在起身末3秒始终以头部和双足接地，其中13个为实际仰卧释放。这些场景已纳入本轮起身权重同释放复核。[双髋对照、承重与起身复算](../records/reports/nominal-skill-composition/low-friction-roll-prelanding/README.md)

## 首次双足承重的髋膝支撑交接

已完成八个场景的同状态髋膝对照。较轻侧和较重侧方案的实际双关节扭矩均在8/8个场景达标，两组主观察通过均为0/4，保护通过均为3/4。续训门槛未达，原权重与独立种子2246保留。[冻结配置、四路视频和结果](../records/reports/getup-first-bilateral-load-transfer/README.md)

下一阶段聚焦有头部持续承重或卸载后重新承重的场景，在回落前对齐髋膝输出和足底支撑。场景779四路均在快照后64ms确认头部重新承重。[实际载荷与再承重时点](../records/reports/getup-first-bilateral-load-transfer/load-window-readback.json)

## 仰卧起身接地后转正

已完成种子1257的四路接触和电机测量，以及三路同权重颈部目标限幅对照。限幅组实际修改18个场景，滚翻前准入为876/896，拟前进分组为123/128。两遍参照分别为881/896与879/896，拟前进为126/128与127/128。限幅方案留作开发证据，独立种子2246保留。[阶段报告、曲线与原片](../records/reports/getup-post-contact-uprighting/README.md)

颈部限幅结果用于确定首次双足持续承重的髋膝对照。连续路线保持总体852/896、七分组各122/128、拟前进相对两遍参照均净增至少2例及左转保护条件。真机换模按原现场验收推进。[VS Code训练与仿真记录](../records/training-current.md)

## 自训练策略替换与仿真续训

已完成电脑端换模验证及仰卧起身仿真续训。原厂适配器已加载替换后的行走槽，并验证本轮起身ONNX的输入输出和14关节顺序。运行时默认姿态和候选元数据相差约2°，试装前对齐两处使用的关节默认角。真机换模以标定和原厂走停验收为前提。[自训练策略换模与回退](runbooks/xgo_duck_self_trained_policy_replacement.md)

上一阶段两组归档了固定0.8与分布0.75–0.85的配置、最终权重、恢复点、VS Code逐次曲线及原始录像。该次场景779的分布组双足接地比固定组早280ms，固定组在第153步头部离地并转正。这条轨迹为接地后载荷测量提供了观测时窗。[足底摩擦分布训练归档](../records/reports/getup-friction-exposure-ppo/README.md)

## V1.1驱动扩展板制作

已固定官方V1.1生产资料、原理图、贴装和物料入口，整理了首板询价、装配、限流上电和功能验收顺序。后续按板厂工艺确认和实际物料推进，新板沿用现有UNO Q的原厂运行环境，并单独核对IMU。[V1.1驱动扩展板制作规划](runbooks/xgo_duck_v1_1_board_fabrication.md)

## 用户现场操作与部署记录

XGO Duck AI原厂全量包首装与UNO Q重启自启均已验证。重启后驾驶舱和控制台返回HTTP 200，国内区域和中文设置保留，15台舵机在线且报告卸力。实机先排查IMU反复初始化失败，静态复测ToF有效测距，再完成15台舵机机械中位、IMU标定、默认姿势、低速走停和飞智黑武士4Pro验收。仿真续训按本页的新目标推进。[现场部署记录](../records/hardware/2026-11-22/README.md)

## 全量包准备与工程整理

在本机准备原厂真机安装、回退、训练环境恢复及阶段续训所需的文件，逐项核对来源和校验值。盘点项目根目录及各类工程文件，记录归档位置、重复占用和可重建缓存，整理已验证可恢复的中间文件。根目录README说明分类，训练进度README记录已完成动作、对照结果、关键权重和下一阶段起点。

本机安装与恢复包已准备并核验，工程恢复包的独立解包测试通过。以当前训练进度README和续训清单创建下一次训练目标。[工程分类](../README.md) · [全量包清单](../artifacts/packages/README.md) · [训练进度README](training/README.md)

## 原厂套机现场目标记录

该阶段集中完成精简交付和真机部署准备。GitHub的`main`保留复现工程所需的源码、配置和部署步骤，以及关键权重、评估和代表性媒体。完整日志、录像、原始轨迹和历史保存点留在本机。实物为已装配的XGO-Duck官方套机，机械零点待设。现场依次核对板端程序、15台舵机和IMU，完成机械中位、IMU标定、原厂默认姿势与低速走停，最后验证飞智黑武士4Pro的方向、回中、卸力和断联。[精简交付](../records/handoff/2026-11-22/README.md) · [本机完整阶段归档](../records/handoff/2026-11-21/README.md) · [首次部署和遥控手册](runbooks/xgo_duck_first_deployment_and_vader4pro.md)

精简交付与离线预检均已核验，真机操作按现场验收表收集证据。仿真训练进度见本页首节。[主分支发布记录](../records/handoff/2026-11-22/publication-receipt.json) · [现场验收表](runbooks/hardware_acceptance_checklist.md)

## 仿真暂停时的状态

**0.8低摩擦连续路线保留为仿真恢复项。** 四路同释放4ms采集已验证，场景439和779都具备早段双足承重，候选在头部卸载确认后分别64ms、76ms重新承重。承重前约40ms开始的两种局部扭矩调整已完成短回放，最大转正增益为0.30°，门槛3°。后续沿用15°与25步持稳、七指令逐项122/128和总体852/896。开发种子完成全路线后，使用尚未调用的2246独立确认。[4ms接触、关节扭矩与短回放](../records/reports/nominal-skill-composition/low-friction-forward-support/README.md)

四路足底与质心复算、释放后360ms和420ms的有界扭矩回放均已归档。420ms调整的最大转正增益为1.99°。同批完整轨迹的400–640ms联合信号在第一遍4ms参照中得到13/15对正向排列，父策略为10/13，各自准入要求为14/15和12/13。该信号保留为诊断证据，实时采样和训练待重新授权及协议审核。[首次承重前复算与完整轨迹配对](../records/reports/nominal-skill-composition/low-friction-forward-support/pre-support-geometry/README.md)

400–480ms固定状态筛查已复核19种调整。左髋横滚候选在26个同初态短回放中最多让目标场景的右脚承重提前4ms，原准入样本11/13满足保护判据，该候选已结案。右脚首次持续承重后80ms的双足承重转正量，通过13对归档场景、本机CUDA计分预检及实际求解载荷复算。[舵机扭矩、短回放与承重转正指标](../records/reports/nominal-skill-composition/low-friction-early-transfer-authority/README.md)

实时采样三档均已完成，3,072场景的保守采样吞吐为24,645条/秒。两组各完成17次更新、1,253,376条转移。种子1257同释放的父策略、原奖励组和候选准入为880、882和881/896，前进分组为125、126和125/128，左转为122、123和123/128。候选距前进净增门槛分别差2和3例，权重与保存点已进入实验归档。[采样、训练与正式评价](../records/reports/nominal-skill-composition/low-friction-early-transfer-authority/loaded-upright-ppo/README.md)

**供电和舵机时延对照已完成。** 在摩擦系数1.0、独立种子2258中，7.4V组和8ms组分别通过881/896和891/896条完整路线。标称参照的右转入口为121/128，结束于第1125步。保留两个因素组的逐项评分与原片；低摩擦优先定位支撑和逐指令入口。[综合评分、曲线与录像](../records/reports/nominal-skill-composition/closed-loop-voltage-delay/README.md)

**标称连续路线的滚翻横向扰动已通过。** 独立种子2257从第608步分支，885个场景符合扰动条件。无扰动、左向0.08m/s和右向0.08m/s的完整路线分别通过874、867和873/896，三组各跑满42.5秒。左向组右转122/128，达到单项门槛。[三组评分与42.5秒原片](../records/reports/nominal-skill-composition/closed-loop-roll-lateral-disturbance/README.md)

**低摩擦首次承重的髋膝扭矩已复算。** 固定姿态下，13对失分样本在至少一个时点通过转正加速度检验，两个时点均满足成功保护判据的配对为8/13，门槛12/13。保留方向和位移读数，关闭当前髋膝方案的动态准入。[髋膝扭矩响应](../records/reports/nominal-skill-composition/low-friction-hip-knee-authority/README.md) · [首次承重对齐复算](../records/reports/nominal-skill-composition/low-friction-first-support-effort/README.md)

**低摩擦起身步长对照已复核。** 两遍4ms参照和首1.2秒2ms候选的滚翻完成及落地持稳依次为855、859和859/896。候选按请求仰卧的起身结果达到213/224，前进入口达到122/128，左转入口为119/128，距原门槛差3例。三组在22.50秒的七指令入口结束。[评分、曲线与原片](../records/reports/nominal-skill-composition/low-friction-release-integrator/README.md) · [七批失分复算](../records/reports/nominal-skill-composition/low-friction-failure-recurrence/README.md)

**低摩擦起身承重交接奖励已完成配对训练和动作对照。** 两组采用3,072个并行场景，各完成17次更新和1,253,376条场景转移。种子1257同释放快照的父策略、原奖励和候选滚翻前准入依次为885、878和880/896。三组前进分组均为126/128，候选进入实验归档。候选12个仰卧未准入场景在末25步均持续头部与双足接地。[容量实测、模型、训练过程与动作结果](../records/reports/nominal-skill-composition/low-friction-support-effort/support-credit-ppo/README.md)

**低摩擦起身载荷与奖励预检。** 种子1257固定策略的起身评分和滚翻前准入均为880/896。13个实际仰卧未准入场景在第7–8秒持续三点承重，头部载荷占标称机重的场景中位数为20.4%，固件占空比最高为限值的42.9%。新增承重交接奖励在三批归档上分别有6/6、11/14及13/13对由原准入场景得分更高。基于保存姿态重算的五组活跃接触中，GPU与CPU法向合力的最大绝对差为1.91×10⁻⁶N。[实测、候选预检与原片](../records/reports/nominal-skill-composition/low-friction-support-effort/README.md)

低摩擦起身恢复两轮对照已完成。29个归档姿态中，25个可在只调腿部时达到12°倾角并双足支撑。第550步交还队列三组滚翻前准入均为881/896。第450步交还队列的两遍参照为878/896，候选879/896，净增1个左平移场景。三组原起身评分均为878/896，左转准入均为123/128。两个候选的全部31个实际调整场景在各自交还前末25步持续头部接地。下一阶段核验原第8秒起身期限前的足底与头部荷载转移，再冻结控制或学习改动。保留低摩擦独立种子2246及原动作门槛。[目标可达性](../records/reports/nominal-skill-composition/low-friction-upright-target/README.md) · [第550步交还对照](../records/reports/nominal-skill-composition/low-friction-upright-recovery/README.md) · [第450步交还对照](../records/reports/nominal-skill-composition/low-friction-upright-early-return/README.md)

**仰卧起身奖励训练已完成。** 候选与原奖励组各17次更新及1,253,376条训练转移，训练曲线、权重、可恢复保存点和原片已重新核验。标称同快照前进分组的滚翻前准入由124/128至125/128，低摩擦对照两组均为125/128，左转由124/128至122/128。候选留作实验权重。[候选训练与两种工况的对照](../records/reports/nominal-skill-composition/early-getup-load/support-progress/low-friction-action-comparison/README.md)

低摩擦闭环步长对照已完成。种子1257的共同入口为881/896，两遍2ms参照及首1.20秒使用1ms的候选完成滚翻和落地853、862和870/896。候选前进分组为124/128，左转为120/128，左转的6个滚翻前失分均为实际仰卧释放且持续前倾接地，另外2个在滚翻中有效支撑转角不足。用带噪声的控制输入复算，保存完整观测的三个开发轨迹共识别42/42个滚翻入口失分，原通过的2,646个场景未触发。下一阶段先核验恢复动作的关节可达性和足底、头部接触，再做有界同快照对照。种子2246留作独立确认。[闭环评分与原片](../records/reports/nominal-skill-composition/closed-loop-low-friction-roll-window/README.md) · [控制观测复算](../records/reports/nominal-skill-composition/closed-loop-low-friction-roll-window/observed-tilt-readback.json)

**2ms连续路线已通过独立标称确认。** 开发种子1257的两遍完整动作各873/896。保留种子2256的滚翻及后续完整动作通过872/896，四种实际释放姿态和七项指令均逐项过线。已归档七个实际策略、五份可恢复保存点、冻结配置及原片。[独立确认与证据](../records/reports/nominal-skill-composition/closed-loop-timestep-confirmation/README.md) · [标称仿真交付清单](../artifacts/delivery/nominal-continuous-simulation.json)

低摩擦开发评估和准入复算已完成。种子1257仅将两脚滑动摩擦降至0.8，滚翻并落地859/896。前进和左转入口为120/128和121/128，均低于单项122/128。前进8个失分中5个有效支撑转角不足，左转7个失分中6个在滚翻前。下一阶段优先用这些轨迹核对低摩擦的滚翻前站稳与滚翻触地，按相同动作判据选择后续对照。种子2246保留，扰动阶段待低摩擦开发结论后推进。[零步核验](../records/reports/nominal-skill-composition/closed-loop-timestep-low-friction-preflight/README.md) · [低摩擦动作评分与原片](../records/reports/nominal-skill-composition/closed-loop-timestep-low-friction-development/README.md)

低摩擦逐帧复算中，9个滚翻前失分场景在第576–600步只超出倾角上限，末步为32.04°至34.24°。6个滚翻中失分场景的20ms采样漏计转角为34.55°至43.43°，发生在滚翻最初1.20秒。以两遍同种子标称轨迹提供重复波动参照，并按原动作评分限制后续对照。[站稳和接触复算](../records/reports/nominal-skill-composition/closed-loop-timestep-low-friction-development/standing-and-roll-mechanisms.json)

仰卧起身站稳带奖励训练、同释放快照对照和旧2ms滚翻失分对账均已完成。父策略、原奖励组和候选的滚翻前准入为877/896、882/896和884/896。前进分组分别为122/128、124/128和125/128，候选相对原奖励净增1个，晋级门槛为2个。候选进入实验归档，父策略用于标称重复评估及独立确认。[训练、动作结果及关键帧](../records/reports/nominal-skill-composition/early-getup-load/support-progress/README.md) · [旧2ms路线对账](../records/reports/nominal-skill-composition/early-getup-load/support-progress/action-comparison/timestep-forward-readiness.json)

仰卧起身4ms足底载荷已补采并复算。两批实际仰卧进入滚翻者持续双足承重的中位数均为596ms，未准入者分别为696ms和656ms。按相近释放状态配对后，未准入者在承重确认前80ms的倾角分别高5.42°和13.87°，确认后80ms的差异扩大到16.98°和21.31°。下一项在原仰卧策略及保存点上预检交接窗口内的持续转正训练信号，再确定等样本训练对照。最终留出种子2256和2246继续保留。[两批载荷、配对结果与原片](../records/reports/nominal-skill-composition/early-getup-load/README.md) · [训练信号预检草案](../configs/experiments/nominal_supine_support_progress_preflight.json)

仰卧起身足部实际响应对照已完成。同状态的两条原策略和候选均为880/896通过第600步滚翻前站稳判据，前进分组各122/128。57个场景实际改变动作目标，仅1个场景在共同离地窗口内前移比参照重复差多出至少1mm。三份归档中513、535和533个实际仰卧释放在第108步或更早均曾读到足地接触。滚翻段2ms积分保留作后续连续评估，滚翻、转场和七指令沿用冻结判据。[归档复算、足部响应与三段原片](../records/reports/nominal-skill-composition/supine-pre-bilateral-support/README.md)

仰卧起身早段策略接手已复核。两组滚翻准入分别为885/896和884/896，前进分组分别为126/128和125/128。18个实际接手场景中，原策略10个准入，接手组8个准入。原15°、连续25步及后续七指令门槛继续执行。[同状态短测与早段支撑](../records/reports/nominal-skill-composition/supine-early-support/README.md)

仰卧起身末段三组短测均有881/896进入滚翻，12个触发场景的滚翻准入均为0/12。第400步共用快照中，11/12个触发场景的重心已位于足地接触区域前缘之外。联合候选有10/12先失去双足接触，再开始腿部修正。[起身末段对照](../records/reports/nominal-skill-composition/supine-terminal-stance/README.md)

种子1257的同状态闭环步长对照已完成。两条4ms参照与滚翻段2ms候选分别完成855/896、851/896与872/896次滚翻并落地持稳。候选前进准入120/128，原门槛122/128。5个未进入滚翻的仰卧场景在第600步倾角为32.11°–33.54°，末25步均超过15°。另有3个场景有效支撑转角不足，种子2256和2246保留作最终确认。[评分、录像和VS Code观察](../records/reports/nominal-skill-composition/closed-loop-timestep/README.md) · [起身末段姿态读回](../records/reports/nominal-skill-composition/closed-loop-timestep/forward-pre-roll-admission.json)

仰卧起身后滚翻已完成4ms载荷对齐与数值短回放。对称腿部动作估算下压量最高为头部间隙中位数的3.76%，头部姿态补偿方案为2.24%。在4ms回放能复现原支撑顺序的仰卧失分事件中，改用2ms积分后，同一中间时刻卸载数由34/34变为26/34，12ms内卸载时间的配对变化中位数为0ms。CUDA的16场景预先验证两次2ms求解共用同一份4ms电机输入。[支撑取样、短回放与CUDA核验](../records/reports/nominal-skill-composition/support-sampling-audit/README.md)

更新于2026-11-21。起身后滚翻启动状态课程完成了两组各4,608个并行环境、各30次更新的训练。种子1257同状态评估中，官方模型、原始站立重置训练组和课程训练组滚翻并落地分别为853/896、848/896和847/896。候选入口合计847/896，原门槛852/896。两份自训权重进入实验归档。下一项以官方权重为参照，核对仰卧起身后头足支撑交接。候选已进入滚翻的32个失分场景均为有效支撑转角不足，其中实际仰卧19个。种子2256和2246留作最终确认。[训练曲线、分姿态评分与原片](../records/reports/nominal-skill-composition/post-getup-roll-curriculum/README.md)

仰卧滚翻后0.54–0.92秒的20ms边界复算已完成。候选相对官方的无接触正向转角配对差，在新增通过的15个场景中为−22.59°，在转为失分的19个场景中为+25.46°，均为场景中位数。下一项将用已有4ms载荷证据与本轮20ms结果核对支撑交接过程，再选定最小动作调整及原门槛复评。[匹配场景的支撑窗口](../records/reports/nominal-skill-composition/post-getup-roll-curriculum/action-comparison/supine-support-window.json)

此前颈部下调对照的两次原策略为855/896和859/896，候选为856/896。候选的前进、左转和右转入口分别为121、120和121/128，每项门槛122/128。该对照提供了官方滚翻在相同物理起点的重复波动范围。[颈部对照、原片与启动状态溯源](../records/reports/nominal-skill-composition/neck-descent-pair/README.md)

此前低摩擦滚翻的相位颈部候选在两个开发种子分别为108/128和115/128，均低于116/128。头部到足部接棒的1,536条归档轨迹已复核。[相位对照、完整原片及曲线](../records/reports/roll-forward-input-integration/endpoint-progress-training/observed-neck-support/current-evaluation.md) · [接棒复算](../records/reports/roll-forward-input-integration/endpoint-progress-training/head-to-foot-handoff.json)

4,608环境曾在本机容量对照中取得4.94%的保守净吞吐增益。滚翻配对两组各完成50次更新、5,529,600条环境转移及ONNX核验。12轮同场景评估已复核，其中当时的低摩擦加权训练候选两个种子均达到滚翻完成门槛，随后前进均触发偏航门槛。[容量对照](../records/reports/roll-friction-ppo-capacity-live/README.md) · [正式配对](../records/reports/roll-friction-paired-training/README.md) · [动作结果与偏航复算](../records/reports/roll-friction-paired-development/README.md)

站立接前进四组已复核。种子1247、1248的标称直接前进均通过127/128，低摩擦直接前进均为0/128，256个场景均仅因偏航失分。种子1247的关节修正上限从0.030 rad提高到0.035 rad后仍为0/128。仅替换为归档的行走教师约束权重后仍为0/128，20秒偏航组内中位数为0.22656 rad/s，原上限为0.20 rad/s。[直接前进与滚翻后对照](../records/reports/roll-friction-stand-forward/README.md) · [关节修正上限检查](../records/reports/forward-correction-limit-probe/README.md) · [教师约束权重评分](../records/reports/forward-teacher-actor-probe/README.md)

低摩擦前进偏航奖励配对使用同一官方行走父点、训练种子、场景、样本数及动作约束。候选增加前进偏航代价。奖励先用保存的运动轨迹定标，再核对CUDA零步初态及训练规模。两组以相同20秒仿真、原偏航和速度门槛、关节与接触检查和通过数对照。VS Code可查看进度、曲线、原片及逐轮记录。独立留出用于最终确认。

前进偏航代价已用512,000条保存样本定标。4,096环境初始化峰值15,760 MiB，触发85%显存上限。3,072环境两组的初态逐项一致，四轮短测保守净吞吐增益为14.39%。正式配对各完成24次更新、1,769,472条转移，ONNX、保存点和四段训练原片均已复核。种子1247的四组动作评价均完整，摩擦0.8与1.0的自训两组均为0/128，唯一失分项为偏航。候选在两种摩擦下分别比同样本对照减小0.02342和0.02358 rad/s。[训练过程与完整评分](../records/reports/forward-low-friction-yaw-reward/README.md) · [容量选择](../records/reports/forward-low-friction-yaw-reward/capacity/selection.json)

补充对照已完成。候选前进从官方站立起步后仍为0/128，20秒偏航组内中位数由0.29516变为0.29477 rad/s。[官方站立对照与原片](../records/reports/forward-official-stance-probe/README.md)

前进探索对照已复核。种子1247、脚底摩擦0.8。官方站立1秒后，候选的确定性推理和高斯探索组各完成128次20秒前进，均为0/128，唯一失分项为偏航。两组20秒平均绝对偏航速度的场景中位数分别为0.29468和0.28916rad/s，原上限为0.20rad/s。第8次更新的actor与官方行走父点相同，其原低摩擦评估为0/128。[配对复算与原片](../records/reports/forward-action-sampling/README.md)

观测输入对照已完成。20秒确定性轨迹按32个时点和128个场景取得4,096组输入。固定归档偏航反馈时，训练观测噪声引起候选关节目标RMS变化的样本中位数为0.01307rad，同一批干净输入上候选与官方权重的关节目标RMS差中位数为0.01353rad。[归档环境核对](../records/reports/forward-action-sampling/environment-contract.json) · [固定状态读回](../records/reports/forward-action-sampling/observation-noise-readback.json)

闭环观测噪声对照已复核。种子1247、摩擦0.8，从第51个控制步起向策略和反馈共用的观测加入训练噪声，动作仍取确定性均值。新增组完整采样1,050步，128/128进入前进，原门槛通过0/128。确定性参照和加噪组的20秒平均绝对偏航速度场景中位数分别为0.29468和0.28219rad/s。复算核验128,000组实际加噪输入、动作历史、电机目标及21.04秒原片。[闭环对照与原片](../records/reports/forward-observation-noise-trial/README.md)

早期筛查已用11批、1,408个归档场景校准。前8秒偏航筛查和20秒完整验收的批次判定一致，均保留2批标称官方参照并标记其余9批；个体场景存在2处判定差。下一轮以官方仿真权重为共同起点，准备同预算候选和对照，按保存点检查确定性前进。用8秒筛查标记明显退化，再按原20秒动作、速度、姿态和接触门槛评估标称及低摩擦场景。[早期窗口复算](../records/reports/forward-observation-noise-trial/early-screen-calibration.json)

前进输出层配对共用官方actor与同一价值网络、3,072并行环境、种子1250、物理偏航代价和初始0.05rad固定探索幅度。前8次只更新价值网络，随后4次同时更新策略与价值网络。对照更新全部策略层，候选仅更新最后一个线性输出层，两组各最多884,736条训练转移。先验证策略冻结、实际CUDA零步及VS Code观察入口，再运行两组。在首个策略保存点评价标称1.0和低摩擦0.8下的确定性前进，固定官方站立起步。记录首8秒偏航筛查及原20秒联合评分，独立留出保留给最终确认。

两组训练各完成12次更新及884,736条转移。实际CUDA零步的根关节状态、策略和价值观测、目标及随机状态逐项一致。保存点复算确认候选只变更最后一层，两个ONNX已通过独立动作读回。两组第12次保存点的原20秒评分已复核。标称下官方、全层组和输出层组分别通过127、46和12/128，低摩擦下均为0/128，四组自训评分的唯一失分项为偏航。两份训练权重用于复现实验。[训练记录、独立评分与原片](../records/reports/forward-output-layer-pair/README.md)

下一项对照从官方策略出发。512个归档场景均具备左右脚单独接触期间的髋偏航±0.01rad目标余量。先核对同一物理、执行器延迟和观测状态，再分别施加零脉冲、正脉冲和负脉冲，比较后续物理偏航速度；三组沿用原关节区间及0.03rad整体修正上限。[脉冲范围草案](../configs/experiments/forward_hip_yaw_pulse_draft.json) · [实际目标余量](../records/reports/forward-output-layer-pair/hip-yaw-pulse-bounds.json)

四个种子与摩擦组合各使用128场景和5秒共同路线。左右侧各在首个至少64场景同时满足单脚接触和正负指令余量的时刻分支，从同一仿真状态采零、正、负及第二次零脉冲，每条分支跟踪8步。以最初60毫秒的平均绝对偏航变化为主要指标，用双零差异核对数值重复性。预算各314个批量控制步，不进入学习和独立留出。

四组首个支撑脉冲已复核。两个低摩擦种子下，负脉冲在前60毫秒降低左侧平均绝对偏航0.00409至0.00423rad/s，右侧降低0.00063至0.00065rad/s。以上为各场景降幅的中位数。160毫秒窗口的降幅低于双零差第95百分位。旧识别器在整段归档轨迹上达到原门槛，最早左侧分支的识别覆盖为57%至67%。[首个支撑脉冲复算](../records/reports/forward-hip-yaw-pulse/paired-response.json) · [传感器选向复算](../records/reports/forward-hip-yaw-pulse/pulse-adaptive-sign-readback.json)

前进2秒后，识别器与实际接触一致的四组脉冲已复核。低摩擦左脚在正脉冲下的前60毫秒降幅为0.000092至0.000098rad/s，右脚在负脉冲下为0.000760至0.000891rad/s。四组左右侧在160毫秒窗口的降幅均低于各自的双零差第95百分位。两项对照合计321,536条物理转移，使用官方权重，保存8段共同路线原片。[可识别支撑对照](../records/reports/forward-observed-hip-yaw-pulse/README.md)

前进共同支撑关节对照已完成四组，共177,152条物理转移。两个低摩擦种子的左脚负脉冲、右脚正脉冲均达到髋俯仰的160毫秒筛选门槛。全部脉冲场景在传感器开始识别相应单脚支撑后的前3步内。[前进共同支撑关节对照](../records/reports/forward-support-joint-pulse/README.md)

髋俯仰规则已通过四条官方20秒轨迹的离线预检。闭环对照沿用种子1247、1248的标称与低摩擦场景和重置初态，各运行128个场景，站立1秒、前进20秒。前进满2秒后，按编码器与IMU识别、陀螺仪符号和关节余量触发20毫秒髋俯仰脉冲。保留原平均绝对偏航上限0.20rad/s、每组至少116/128场景通过及原速度、姿态与接触条件。每组保存全部物理与目标轨迹、独立评分及完整录像。[髋俯仰方案和离线预检](../records/reports/forward-phase-hip-pitch/README.md) · [运行记录](../records/reports/forward-phase-hip-pitch/current-evaluation.md)

闭环采样和独立复算已完成四组。两个标称组均通过128/128，两个低摩擦组均为0/128，唯一失分项是20秒偏航上限。右脚支撑中段归档预检在两个低摩擦种子中分别匹配118和124个场景，均超过64个门槛。下一项从同一物理、执行器和控制器状态比较追加单步与持续到第8步的右髋俯仰修正。[闭环评分](../records/reports/forward-phase-hip-pitch/current-evaluation.md) · [右脚支撑修正时长预检](../records/reports/right-support-hip-pitch-duration/README.md)

右脚支撑时长对照共80,384条物理转移，两个低摩擦种子均达到160毫秒筛选门槛。随后完成两组低摩擦和两组标称摩擦的20秒同快照闭环对照，共998,400条完整采样转移。低摩擦两条路线均为0/128，标称两组候选分别为128/128、126/128。当前连续路线仍使用已验收的仿真参考。下一阶段在同一快照加入重复参考轨迹，以左右各完整支撑周期的平均绝对偏航变化和双参考差值复核新的修正条件。整段验收沿用每场景0.20rad/s上限、原速度和姿态接触条件，以及每组至少116/128通过。[时长对照](../records/reports/right-support-hip-pitch-duration/README.md) · [整段对照评分、原片与观察记录](../records/reports/forward-right-support-continuation/README.md)

完整步态周期对照共256,000条环境转移。0.130m/s和0.115m/s模型输入均通过两个低摩擦种子的3秒筛选，0.115m/s按配对降幅入选。完整20秒同快照评估四组共947,200条环境转移，候选四组各128/128通过原门槛。两个低摩擦组的参照均为0/128，两个标称组的参照均为128/128。外部前进指令为0.15m/s，候选各组实际20秒速度中位数约0.134m/s。[完整步态周期对照](../records/reports/forward-stride-yaw-response/README.md) · [完整20秒独立评分与原片](../records/reports/forward-input-full-route/README.md)

滚翻→站立→前进的连续路线已冻结。逐场景前进计时已与四组20秒候选的实际ONNX输入逐项对齐，自训滚翻模型和对应保存点已核对。两条路线恢复第300控制步的同一CUDA状态及滚翻落地锁存，沿用第500步滚翻至少116/128与每组完整路线至少116/128的原门槛。独立留出种子2246按原方案保留。[连续路线运行记录](../records/reports/roll-forward-input-integration/README.md)

首组种子1247、脚底摩擦0.8的两条路线均完成120/128次滚翻。完整路线从0/128提高到120/128，按场景20秒平均绝对偏航速度取中位数为0.230056→0.137129rad/s。第二组种子1248在第500步达到112/128次滚翻，低于116/128的门槛，顺序评估结束。16个失分场景均达到至少330°几何转角，有效支撑转角为312.58°至329.46°。下一步依据既存轨迹定位头部离地与脚部接地之间的支撑损失，再为滚翻建立针对性对照。独立留出种子2246保留。[首组复算](../records/reports/roll-forward-input-integration/s1247-friction-low-low-friction/trajectory-readback.json) · [第二组逐场景复算](../records/reports/roll-forward-input-integration/remaining/s1248-friction-low-low-friction/roll-prefix-readback.json)

同种子4毫秒载荷核验已完成。原滚翻评分111/128。失分场景中，83个评分点无接触的正向转动区间各有4或5个子步承重，汇总正向子步转角的90.86%发生在承重时。保存姿态上，颈部俯仰目标增加0.02rad在68个头部承重区间中的54个同时出现间隙缩小和预期方向力矩变化。下一阶段先核对小幅颈部俯仰干预的目标范围、首步恢复和停止条件，再与两条同状态参照比较原500步滚翻评分。[逐场景转角](../records/reports/roll-forward-input-integration/support-window-force/contact-sample-timing.json) · [关节与力矩核验](../records/reports/roll-forward-input-integration/support-window-force/head-contact-authority.json) · [后续对照方案](../configs/experiments/roll_forward_input_integration/neck_support_probe_draft.json)

支撑交接对照已按原门槛结束。种子1247的两条参照均为118/128，候选114/128。种子1248的参照均为110/128，候选108/128。候选在两组均没有达到原116/128和相对双参照净增4个的要求，累计348,160条环境转移及六段原片已复核。[支撑交接对照](../records/reports/roll-forward-input-integration/neck-support-pair/README.md)

同次低摩擦训练第30次更新的保存点已完成CPU导出，以及与第50次保存点在768条保存滚翻观测上的本机CUDA输入和关节输出核验。后续从第49控制步同状态恢复，切换两个训练保存点的滚翻策略，沿用两次参照和原滚翻门槛。独立留出种子2246保留。[保存点导出](../records/reports/roll-friction-paired-training/low-friction/checkpoint-comparison/assessment.json) · [CUDA输出核验](../records/reports/roll-friction-paired-training/low-friction/checkpoint-comparison/cuda-policy-readback.json) · [配对方案](../configs/experiments/roll_forward_input_integration/roll_checkpoint_selection_draft.json)

低摩擦保存点对照已完成358,912条仿真转移。第30次更新保存点在种子1247通过121/128，两次第50次保存点参照为116/128和113/128。种子1248候选为111/128，两次参照为117/128和111/128。候选只通过一组开发门槛，两份权重继续用于复现。[逐组评分、VS Code观察记录和六段原片](../records/reports/roll-forward-input-integration/checkpoint-selection/README.md)

下一阶段只比较滚翻进度奖励的接触取样时点。固定轨迹复算中，改用末端接触后，17个滚翻未通过场景的该项奖励全部下降，场景配对变化中位数为−0.382；111个通过场景的配对变化中位数为+0.117。候选和对照共用官方策略初始化、低摩擦抽样和训练预算。先用CUDA测量奖励差值、场景重置和净吞吐，再按原门槛评估两份模型。独立留出种子2246继续保留。[奖励复算](../records/reports/roll-forward-input-integration/support-window-force/endpoint-progress-payment-replay.json) · [下一组训练方案](../configs/experiments/roll_forward_input_integration/endpoint_progress_training_draft.json)

CUDA固定策略核验完成46,080条转移，128次自动重置全部通过。候选正式训练沿用已实测的4,608环境，并使用已完成的同种子、同行为接口、同采样预算的归档原奖励组作对照。正式训练的逐次指标、曲线和完整录像写入VS Code可打开的工作区文件。[阶段训练与评估记录](../records/reports/roll-forward-input-integration/endpoint-progress-training/README.md)

候选已完成50次更新和5,529,600条训练转移，保存点、最终ONNX和两段7秒原片已复核。共同站立快照下，种子1247的两次原奖励自训参照为119/128和116/128，候选为111/128。种子1248的两次参照为110/128和114/128，候选为112/128。候选两组均低于116/128，归档供复现。[训练、对照评分和原片](../records/reports/roll-forward-input-integration/endpoint-progress-training/README.md)

当前复盘两组各12个场景的支撑时序。这些场景在两次原奖励参照中均通过、在末端接触候选中失分。按首次达到330°几何前翻角及原有效支撑峰值对齐，分别核对离地、侧倾扣减、反转和已施加的关节位置目标，逐场景复现原角度账目。全样本和两次原奖励参照用于对照波动。当前只读取保存的开发数据，独立留出种子2246继续保留。[场景编号和逐组测量](../records/reports/roll-forward-input-integration/endpoint-progress-training/action-evaluation/paired-roll-support-analysis.json) · [复盘口径](../configs/experiments/roll_forward_input_integration/endpoint-progress-evaluation/support-loss-localization.json)

768条保存轨迹已复算。两个种子各12个配对失分场景的主要端点离地缺口落在180°–270°，候选比两次参照多扣的角度中位数为16.79°至20.49°。24个候选场景中，21个最大离地段前后均是头部单独触地。下一项冻结同快照的4ms子步载荷与力矩实测，区分控制步端点采样和实际失去承重，并保留原动作评分。[支撑角度复算](../records/reports/roll-forward-input-integration/endpoint-progress-training/action-evaluation/support-loss-localization.json) · [分阶段差值图](../records/reports/roll-forward-input-integration/endpoint-progress-training/action-evaluation/support-loss-phases.png)

4ms载荷和力矩测量已结束。两个开发种子记录142,080条场景子步证据，候选沿用原判据取得115/128和109/128。24个新测配对失分场景的94个未计分间隔中，93个在末次子步求解测到承重，之后一次求解均未测到高于阈值的载荷。下一步先在这些时间边界检查头部俯仰和颈部关节目标的实际可达性，寻找能延长真实承重的控制改动，再按原滚翻、落地与连续路线门槛验证。独立留出种子2246继续保留。[逐子步复算](../records/reports/roll-forward-input-integration/endpoint-progress-training/head-recontact-load-recovery/physical-contact-clock-audit.json) · [修复与停止记录](../records/reports/roll-forward-input-integration/endpoint-progress-training/head-recontact-load-recovery-admission.json)

关节目标预检复算了1,045条卸载记录。实际力矩复算的最大绝对误差为1.89×10⁻⁷N·m。颈部俯仰目标上调0.02rad时，候选配对失分组分别有37/45和40/48条同时满足有效力矩变化、静态头部离地间隙减小和无接触约束下的法向加速度向下。该计算限于归档姿态，接触载荷变化由原滚翻判据下的动态对照测量。[冻结预检方案](../configs/experiments/roll_forward_input_integration/head-recontact-load-recovery/target-authority-review.json) · [逐关节复算](../records/reports/roll-forward-input-integration/endpoint-progress-training/head-recontact-load-recovery/target-authority-review.json)

基于观测相位的颈部对照已复核。候选与两次参照使用同一低摩擦自训模型及共同站立快照。归档两次参照的674条事件均能在卸载前一控制步收到至少0.01rad的目标变化。动态候选在两个种子的配对净增分别为−5／−9和+1／0，均未达到各净增至少4个的门槛。全体场景的180°–270°头部承重时长配对中位变化为0、0、−2、0ms。[冻结动态协议](../configs/experiments/roll_forward_input_integration/observed-neck-support/master.json) · [逐组评分和原片](../records/reports/roll-forward-input-integration/endpoint-progress-training/observed-neck-support/current-evaluation.md)

按实际4ms载荷复算接棒，两个方案各两个种子，全部128场景的头足交接间隔配对中位变化均为0ms。两次参照均通过而候选失分的场景中，间隔的配对中位变化介于−2和+4ms。现有证据未显示系统性足部接棒延迟。[冻结接棒口径](../configs/experiments/roll_forward_input_integration/head_to_foot_handoff_review.json) · [接棒逐场景复算](../records/reports/roll-forward-input-integration/endpoint-progress-training/head-to-foot-handoff.json)

标称连续路线已完成模型来源检查。七份ONNX均通过CPU读取和推理，输入61维、输出14维，关节顺序一致。切换时按目标策略的关节默认位姿和原始动作历史构造观测。来源协议数值为起身接站立过渡25步、官方滚翻路线过渡0步。组合控制器编写完成后，先核对实际CUDA初态和切换入口，再做同场景动态验证。[模型、门槛和切换参数](../records/reports/goal-review/nominal-skill-composition-sources.json)

标称路线拟采用896个场景，四类请求起身姿态分别为112、224、224和336个。每条路线在同一物理回合依次经过跌倒、起身、站立、官方前滚翻和落地站立，再执行一条预分配的指令，七条指令各128场景。保留起身接站立25步过渡和官方滚翻的0步过渡。滚翻落地后先按原条件站立，再用25步换回七指令的站立策略。末段每条指令保持原20秒及动作门槛。[连续动作方案](../configs/experiments/nominal_skill_composition_design.json)

组合接口通过CPU和实际CUDA零步。首次CUDA检查在0个物理步退出，随后隔离了方向预测器加载对CPU随机数状态的影响。实际初态每份模型用32条输入复算，七份ONNX的最大输出差为2.15×10⁻⁶rad。动态采集沿用恢复协议及原起身、滚翻和七指令门槛。[组合运行记录](../records/reports/nominal-skill-composition/README.md)

第1125步停止后，原轨迹复盘确认，31个未进入七指令的场景中有10个未进入滚翻，21个有效支撑转角不足。落地后换站立模型的865个场景均达到指令前的站立条件。下一项同快照试验保持每条指令128场景，单独对比滚翻前的站立模型。[丢失场景归因](../records/reports/nominal-skill-composition/zero-recovery/pre-command-handoff-analysis.json)

896场景的CUDA零步预检确认336项物理与随机数状态可精确恢复。第575步的实测快照包含346项状态，三条分支的物理和控制器读回均一致。候选右转组的5个场景达到了几何转动，未达到330°有效支撑转角。继续用原站立策略作参照，后续按原动作门槛确定是否消除了各组的滚翻失分。[CUDA预检](../records/reports/nominal-skill-composition/pre-roll-stand-snapshot-preflight.json) · [逐场景失分](../records/reports/nominal-skill-composition/pre-roll-stand-pair/handoff-review.json)

[候选组训练与同步组对照](../records/reports/getup-monitored-authorization-20261116/README.md) · [独立起身留出](../records/reports/getup-monitored-pair-holdout-s4268/README.md) · [滚翻两次标称对照](../records/reports/roll-matched-factor-report-capture-s1242/README.md) · [低摩擦组停止记录](../records/reports/roll-matched-factor-report-capture-s1242/friction-low/result.json) · [VS Code中的训练记录](../records/training-current.md) · [全流程报告](reports/development_report.html) · [目标历史](current_goal_history.md)

首组在采集前因观察确认路径不一致而停止：`records/evaluations` 是指向归档目录的联接，状态页显示了解析后的目录，而确认程序要求原始路径。没有物理步或学习更新；两种路径指向同一文件，确认检查已通过，新运行方案已单独冻结，旧记录保留。[停止记录](../records/reports/roll-matched-factor-dynamic-s1242/nominal-a/result.json) · [路径检查](../records/reports/roll-matched-factor-dynamic-s1242/view-confirmation-path-check.json) · [新运行入口](../records/reports/roll-matched-factor-observed-s1242/README.md)

新首组通过观察确认后，在零步初态指纹写入目录检查处停止：指纹函数要求报告目录，动态入口传入了评估目录。已保存的启动与执行器记录均显示零物理步；报告优先、哈希核对的适配通过离线检查，新对照已单独冻结。[停止与适配检查](../records/reports/roll-matched-factor-observed-s1242/README.md) · [新对照入口](../records/reports/roll-matched-factor-report-capture-s1242/README.md)

同种子滚翻对照在第500步的完成数分别为118/128、123/128和112/128。低摩擦组未达到116/128，按原规则结束，保存64,000条环境转移和10.04秒原片；完整路线成绩只报告两次标称。 [低摩擦对照](../records/reports/roll-matched-factor-low-continuation-s1242/README.md) · [标称对照](../records/reports/roll-matched-factor-report-capture-s1242/README.md)

起身共同跌落开发评估中，父模型、同步组和监控候选组分别为 1,003、998、1,006／1,024；候选通过开发门槛。独立留出中候选为 2,737／2,816，但请求仰卧 244／264，低于 251／264 门槛，因此完整留出未通过，不替换现有交付模型，也不利用留出挑参数。改善与退化案例、12 段留出原片和两份训练权重已归档。[开发记录与案例](../records/reports/getup-monitored-pair-action-s3267/README.md) · [留出结果](../records/reports/getup-monitored-pair-holdout-s4268/README.md)

3,072环境留出因观察器读取错误在1,275/1,450控制步停止。修复后使用新种子完成2,816环境独立留出，复算结果见上文。两批记录分别保留。 [当时的停止与修复检查](../records/reports/getup-monitored-pair-holdout-s4267/README.md)

## 总目标

在可复现的仿真环境中完成摔倒后站起、站立、前进、后退、左转、右转、左平移、右平移和前滚翻，并验证动作之间的连续切换与有界扰动。以官方模型为参照，保留有价值的自训模型和对应可恢复保存点；每个模型按实际动作、场景和门槛说明用途，不把多个组件说成一个已通过全部门槛的模型。

交付内容包括官方原始权重、自训 ONNX 与对应 `.pt`、可复现环境与命令、训练曲线和真实录像、每次修改与结果、独立评价、源码和模型哈希。仿真达标且具备现场条件后，再依次完成舵机顺序与方向、零位、IMU、通信、官方基线、自训策略迁移和回退准备。 [权重与迭代记录](../artifacts/delivery/iteration_record.md) · [真机标定手册](runbooks/hardware_commissioning.md)

## 最近进展

本机网页无法访问，现已在原 VS Code 窗口实际核验本地训练状态、曲线和录像；窗口大小和位置保持不变。网页访问不再是查看训练记录的前提。

最新监控开销对照两组均完成 17 次更新、各 1,253,376 条转移；训练过程总耗时 172.19→133.13 秒，吞吐提高 29.3%，GPU 利用率中位数 35%→45%。保存点、ONNX 和完整 8 秒原片均通过独立核验。两组间隔约三小时，性能结果为单次顺序对照，尚不能证明稳定收益；动作开发与留出结果见上文。[对照分析与关键帧](../records/reports/getup-monitored-authorization-20261116/README.md) · [本地训练记录](../records/training-current.md)

两组均已完成，每组采集 1,253,376 条转移。3,072 环境组的训练过程总耗时为 209.13 秒，1,536 环境组为 229.33 秒，包含初始化、导出和收尾；按该范围的吞吐约为 5,993 和 5,465 转移/秒，前者提高约 9.7%，多用约 5.16 GiB 峰值显存。从采样开始至最后一次指标发布的窗口另算，吞吐提高约 11.3%；两种计时范围分别保留。两组保存点、ONNX 和完整 8 秒录像均通过独立复核；GPU 利用率中位数仅 33% 和 31%，尚未达到充分利用算力的目标。[本轮方案、结果与修复](../records/reports/getup-observed-throughput-20261116/README.md)

首次运行因 Python 元组写入 JSON 后成为列表而误报观察数据不一致，在 24 控制步后关闭；只发生 120 次价值网络小批量更新，策略梯度更新为 0。独立入口只统一序列化表示，仍严格检查数值、进度和来源；旧失败、部分保存点和不完整片段保留。[复现检查](../records/reports/getup-observed-throughput-20261116/publication-verification.json)

此前的环境规模对照用于核验真实训练记录与吞吐，其对应模型没有另做动作改善的独立评估，不替换现有交付模型。此前官方标称连续路线为 123/128；多参数配对初态、扰动和最终技能组合仍需继续。[官方路线录像](../records/reports/duck_roll-native_nominal_s1241_20261115T230228/README.md) · [此前观察准备](current_goal_history.md)

固定路径对照现已完成：同父点、种子、3,072 环境，每组 17 次更新、1,253,376 条转移。训练过程总耗时从 209.16 秒降为 153.18 秒，对应吞吐提高 36.5%；两组各 2,075 次检查回调，累计耗时从 80.20 秒降为 32.50 秒。每次暂停判断、文件读取及哈希校验保留，118 份冻结来源未变。GPU 利用率中位数为 33% 和 33.5%，仍未充分利用本机算力。[方案、代码与结果](../records/reports/getup-canonical-path-20261116/README.md)

两组保存的初态一致，但第一控制步已出现约 10⁻⁷ 的数值差异，最终模型也不同；差异来源尚未确定。本轮只有一次顺序对照，尚未独立评价最终动作效果，两份模型作为诊断材料保留，不替换交付权重。暂停后仅重新读取模型、日志并完整解码两段 8 秒录像，没有新增学习或物理步。[暂停复核](../records/reports/pause-archive-20261116/saved-evidence-readback.json)

## 全部动作与阶段

| 阶段 | 已有仿真结果 | 剩余工作 |
| --- | --- | --- |
| 来源与流程 | 环境、官方参照、导出、过程观察和停止流程已有验证记录。 | 新方案需重新核对冻结来源、观察入口和运行条件。 |
| 七种行走指令 | 共同接口的最终留出中，站立、前进、后退、左右转和左右平移各 **32/32**；方案使用多个策略组件和反馈。 | 在共同场景继续验证连续切换、扰动和最终模型组合。 [行走清单](../artifacts/delivery/walking-simulation.json) |
| 四姿态起身 | 独立留出 **2,983/3,072**，实际右侧 **179/183**，右侧相对两组参照分别净增 **4、5** 例，原留出门槛通过。 | 总体相对参照分别少 4、5 例；保留参照与失败样本，继续验证完整技能组合。 [原评分与原片](../records/reports/getup-right-robustness/holdout/README.md) · [门槛核对](../records/reports/getup-gate-clarification/README.md) |
| 前滚翻 | 官方策略在独立开发和留出中均为 **117/128**，单动作门槛通过。 | 分别完成连续切换和扰动验收。 [滚翻评分](../records/reports/roll-endpoint-confirmation/README.md) |
| 连续动作与扰动 | 标称种子2256完整通过872/896。种子2257的滚翻横向扰动对照中，三组完整路线为874、867和873/896，七指令逐项过线。 | 完成低摩擦完整路线并验证其他供电、时延工况。 [标称确认](../records/reports/nominal-skill-composition/closed-loop-timestep-confirmation/README.md) · [滚翻横向扰动](../records/reports/nominal-skill-composition/closed-loop-roll-lateral-disturbance/README.md) · [低摩擦起身步长对照](../records/reports/nominal-skill-composition/low-friction-release-integrator/README.md) |
| 真机准备 | 已完成离线模型接口、软件关节映射、标定模板和回退材料。 | 实物 ID、机械零位、方向、IMU、通信、供电和使能尚未现场验证。 [准备审计](../records/hardware/deployment-preparation/s19-readiness.md) |

已有自训权重按各自用途保留。路线感知短训的候选在同种子对照中为 **28/128**，官方父模型为 **125/128**，因此停止该学习线；教师约束候选与官方父模型两种子合计均为 **243/256**，差异不稳定，候选未晋级。 [短训对照](../records/reports/route-aware-pilot-parent-compare-s1225/README.md) · [教师约束对照](../records/reports/route-aware-teacher-anchor-parent-compare-s1232/README.md) · [模型选择](../artifacts/delivery/simulation-model-selection.json)

## 后续顺序

起身候选的开发和留出对照已完成，现按以下顺序继续；不重启已经关闭的试验。新评估仍须事先核验模型接口、预算、本机观察和停止条件，训练记录不能替代独立评分。

1. **核验持续前倾时的支撑转移。** 已用陀螺仪和投影重力确认持续前倾，已检验两种腿部目标交还时点。下一项用有效电机输入和物理接触读数核对头部、双足与躯干的荷载转移，按原第8秒起身时限以及第600步滚翻准入完成同快照试验。按原门槛决定何时使用低摩擦留出种子。[目标跟踪复算](../records/reports/nominal-skill-composition/low-friction-upright-early-return/target-tracking.json) · [实际控制输入核验](../records/reports/nominal-skill-composition/closed-loop-low-friction-roll-window/observed-tilt-readback.json)
2. **逐步评估并停止无效运行。** 先进行名义与单因素有界对照，按原动作门槛、头部穿透与关节范围检查，并在每臂结束后检查能否进入下一臂。异常、无效数值、预算耗尽或门槛已不可达时保留证据并停止，不自动重启或追加预算。若需要完整失败诊断，事先单列条件和预算。
3. **继续定位性能与数值差异。** 本轮同步检查回调耗时 34.18→0.93 秒；候选监控线程另有并行开销。候选环境控制步计时 56.87 秒，计时范围存在嵌套，不能相加。首步物理输出已有微小差异，最终网络也有差异；不把单次训练内持稳当作动作改善。后续复测负载及不同种子，并优先定位控制步和同步等待。[分析与来源](../records/reports/getup-runtime-review-20261116/README.md) · [本轮结果](../records/reports/getup-monitored-authorization-20261116/README.md)
4. **再决定训练修改。** 从同一父保存点做等样本对照，记录改动原因、配置与影响。小规模学习对照每组最多 50 次更新；单次运行不超过 250 次，有证据支持的分段累计最多 1,000 次，具体范围以新冻结协议为准。原官方 ONNX 是推理参照，不等于包含优化器、价值网络和历史的 PPO 保存点。
5. **独立复验并交付。** 保持各动作原门槛，用未用于挑参的留出场景和多个训练种子核验，记录成功数、比例及失败原因；再验证共同场景切换和扰动。达标后交付官方参照、自训 ONNX 与对应 `.pt`，核对导出一致性、恢复能力和来源哈希。
6. **真机后置。** 达到仿真门槛并具备现场条件后，再按标定手册逐项核对。舵机只调整顺序时先验证软件映射；型号、几何或动力学变化需要重新评估。实际写入、使能和部署当前不进行。

## 本机训练与观察

已完成的同父点规模短测中，行走 1,024、2,048、4,096 环境分别约为 **9.86–10.05k、16.08–16.30k、23.98–24.58k 转移/秒**，4,096 档最高显存约 4,630 MiB、CPU 约 100%。这是已测范围内的结果，并不证明更大规模一定更快。观察器 D3D12 + 4 Hz 的两遍吞吐约 **18.35–18.38k 转移/秒**，实际状态采样约 2.25–2.29 Hz。 [规模和观察器记录](../records/reports/throughput-selection/README.md)

恢复后优先使用已核验的 WSL、本机 CUDA 和上述行走配方；起身使用已记录的独立配方，并在固定父点、样本量和动作门槛下比较。分开记录采样、更新、录像、CPU、显存和磁盘开销，以达到同一动作门槛的总时间选择方案。若 WSL 成为瓶颈，再与原生 Ubuntu 做同机同预算对照；两遍均提速、综合提升至少 15% 且动作指标稳定时再考虑迁移。

训练过程须在用户可打开的页面或工具中显示真实运行名、状态、进度和曲线，并按动作保存完整原片；VS Code 终端可选。默认不打开卡顿的持续实时窗口，约每三分钟在动作起点安排录像：起身训练约 8 秒、评估约 11 秒，滚翻和切换覆盖实际完整过程，异常或中断片段明确标记。不得为录像额外推进物理步。 [训练手册](runbooks/pc_training.md) · [录像规则](../configs/environments/action_recording.json)

## 文件与证据入口

- [全流程报告](reports/development_report.html)：环境部署、训练、修改原因、结果、截图、视频和真机准备；[完整过程记录](reports/development_history.html)保留逐次历史。
- [本次暂停进度归档](../records/reports/pause-archive-20261116-monitored/README.md)：当前结果、过程文件、保留模型、暂停核验及快照说明；[此前固定路径归档](../records/reports/pause-archive-20261116/README.md)保持原字节。
- [权重与迭代记录](../artifacts/delivery/iteration_record.md)：官方参照、自训组件及保存点；[模型选择](../artifacts/delivery/simulation-model-selection.json)注明哪些候选没有晋级。
- [训练记录归档](../records/training-archive/README.md)和[暂停进度归档](../records/reports/progress-archive-20261114/README.md)：按批定位方案、日志、轨迹、原片和快照。快照不是脱离工程目录的完整备份。
- [此前暂停进度归档](../records/reports/pause-archive-20261115/README.md)：当时的暂停状态、阶段结论、评估、模型入口和快照；权重、轨迹和原片仍按原路径保留。[更早快照](../records/reports/progress-archive-20261115/README.md)保留本机观察、零步失败、修复和独立核验。
- [观察与监督准备归档](../records/reports/pause-archive-20261115/supervision-preparation.zip)：暂停后整理的相关源码、记录和当前文档；大文件仍按原路径保留。[归档清单](../records/reports/pause-archive-20261115/supervision-preparation-manifest.json)
- [起身接七指令完整原片](../records/evaluations/duck_switch_routed-turn-gyro_holdout-zero-recovery_s2175_20261110T230520/restored-gyro/clip-step-0.mp4) · [左转关键帧](../records/reports/stage-media/cards/N628.jpg) · [全部录像总览](reports/assets/all-video-overview.jpg)。它们是已保存的评估画面，不是当前直播。
- [工程导航](project_structure.md) · [目标历史记录](current_goal_history.md) · [原文保全记录](../records/reports/goal-review/goal-organization-source.json)：历史内容仅供追溯，以本页和实际证据为准。

清理前先核对绝对路径、来源哈希、引用、保留价值和恢复依赖；保留官方归档、最终或已评价模型、恢复父点、代表性失败与审计输入。安装优先使用可用镜像源并记录过程，保持官方依赖锁定；代理断线时先检查现有进程与缓存。新运行必须先冻结对应方案并通过观察及运行准入，不自动重启中断评估或追加旧预算。

</details>

## 前进组在滚翻后还差几例

开发种子1257第一遍在前进指令入口达到119/128，门槛为122/128。未进入滚翻4例，已进入滚翻但未获准前进5例，合计9例。第二遍因观察器心跳超时停在第200拍。固定8例的站立交接继续单独复验。打开[逐组数据和录像](../records/reports/measured-rise-live-planning-route/README.md)，可复算该门槛的3例缺口。

## 起身首拍交接和滚翻首拍观测

起身候选在896例中通过893例，固定8例通过6例，共同新增0例。四姿态双口径保持，本轮保留原权重。[按场景复查](../records/reports/getup-first-supported-handoff/README.md)

滚翻实例从场景94的第60毫秒开始读图：左脚接触点由2变为0，机身继续转动，支撑转角曲线出现平台。再看两遍历史释放同一拍的左脚接触点。基于重力观测的单项离线重放，下一组物理对照只修改首拍重力输入的取样方式。[图与复查步骤](../records/reports/measured-rise-live-planning-route/README.md)

## 同一滚翻入口的三组复验

首拍重力取三拍均值后，滚翻落地871/896，原控制两遍为866/896和868/896。站立和左平移各121/128，距离准入标准各差1例。录像中的场景94三组均成功。按场景编号对照，还可看到候选中有15例在原控制两遍均成功、本次未成功。[三组录像、逐场配对和指令结果](../records/reports/roll-entry-gravity-comparison/README.md)

### 双脚着地后的转速检查

有24个控制包通过执行器目标回读，固定8例共同新增0例。本阶段保留现有权重，继续分析首次失稳时刻。[逐例复查、曲线和慢放](../records/reports/getup-pitch-hold-development/README.md)

同一快照下，俯仰修正令176的总转速略降、404的总转速略升。执行器回读确认24个修正包，固定8例共同新增1例。四姿态限时覆盖门槛达到，与原路线和两遍原控制相比，各姿态通过数均保持。[对照慢放与读数步骤](../records/reports/getup-first-pitch-packet/README.md)

### 站立交接结束时的倾角

同快照单包试验完成后，开始开发种子1257的896场景复验。只调整首次交接的倾角预报条件；评分前先核对实际下发目标。[执行方案](../records/experiments/getup-blend-end-tilt/protocol.md) · [历史观测和预测逐行比较](../records/reports/getup-first-pitch-packet/blend-end-forecast.csv)

站立接管末端倾角复验完成。共延后0个控制包，0个场景的目标发生可回读的改变。固定8例共同新增0例。请求姿态与实际落地姿态的限时通过率均达到95%。各姿态限时通过数保持。[观察接管时刻与动作结果](../records/reports/getup-blend-end-tilt/README.md)

当前进入低摩擦连续路线开发评估。用首次合格即接管的既有规则，在当前姿态和接触载荷上在线规划，按顺序复核起身、滚翻落地和七指令准入。权重固定。[两遍路线协议](../records/experiments/live-first-support-full-route/protocol.md)


### 前滚翻后回倒的同场景复查

第216号场景几何转角达到358.84°，按支撑条件计入的角度最高323.24°。第710步触发头部保护，记录截至第709步。完整路线与续训仍待验收。[查看三栏慢放、逐步数据和复查方法](../records/reports/live-first-support-full-route/README.md)


第216号场景完成首拍头部偏航电机对照。两遍原控制和一遍候选从同一重建状态出发，右脚最后一次超过1%体重均在284ms。保持冻结权重，下一步核对改变接触时序的入口条件。[同步慢放、判读和逐毫秒复算](../records/reports/live-first-support-full-route/README.md#同一入口只换头部偏航右脚会多撑多久)


滚翻入口复核：第216号历史成功场景在第615步右脚仍贴地，单场景重建时脚底却高出4.88mm。入口姿态、速度的交换试验已完成，下一项从原并行场景的完整快照验证接触时序。[观看三栏慢放并复核入口状态](../records/reports/live-first-support-full-route/README.md#怎样判断入口重建能否代表原来的成功动作)


已核验两项原并行快照试验：六条分支记录中，第216号均在第615步保持右脚与头部接触，随后均获得下一段指令的准入。后续对照需同时复现回倒分支。


### 从完整滚翻快照复查回倒

回放相同的500步关节目标后，从新采集的同一完整入口跑两遍原控制。第216号在第709步分别为354.10°和358.16°，旧记录为274.53°。下一项在完整在线路线中逐遍保存真实入口与保护触发帧。[同步慢放、数据与复查方法](../records/reports/recorded-entry-native-return/README.md)


磁盘恢复练习：两条轨迹在第615步都是右脚离地、头部接触，到第709步却分别为274.53°和358.04°。用四行筛选结果复核这个差别。[双画面录像和PowerShell复查](../records/reports/online-route-with-entry-snapshots/README.md)
