# 当前训练与评估记录

## 从同一快照复查站立交接

两组训练场景均先出现左脚持续减载，然后头部受力，随后右脚持续减载。缩短站立策略混合时间、改变第一次输入的动作历史，都未使两例持续站稳。[官方与自训练对照](reports/getup-training-standing-actors/README.md) · [交接时长](reports/getup-training-standing-blend/README.md) · [动作历史](reports/getup-training-standing-history/README.md)。

当前固定8例比较第335拍前的等待，保留后移重心前的完整稳定时间。[冻结方案和验收入口](reports/getup-early-settled-dwell/README.md)。

[缩短起身路径中的等待](reports/getup-dwell-timing/README.md)。从第331拍共用快照移除32拍重复目标，核验404和428能否连续站稳满3秒。

[放宽站立接手时的倾角](reports/getup-transfer-tilt/README.md)。从第400拍共用快照，只比较8°与15°接手条件，站立评分保持原值。候选886/896例通过，固定8例共同新增0例。404和428均获滚翻准入，末段分别连续站稳2.38秒和2.52秒。

[双脚接住后让站立策略接手](reports/getup-upright-transfer/README.md)。从第400拍共用状态比较两遍后移路径与一次有条件的站立接手。候选886/896例通过，固定8例共同新增0例。

[抬头前预留后移距离](reports/getup-rearward-reserve/README.md)。在第375至400拍对照规划位移与实际质心位置。场景428在开始抬头时规划后移6.74毫米，实际后移6.27毫米。候选886/896例完成起身并进入滚翻，固定8例共同新增0例。

[双踝修正方向的同状态对照](reports/getup-ankle-polarity/README.md)。223和428的前向越界分别延后80和40毫秒，固定8例仍通过3例。配合逐拍表和慢放复查。

[抬头时用双踝抑制机身前倾](reports/getup-forward-support/README.md)。5例踝角均发生变化，第414拍的质心前向速度均高于两遍原控制，223前向越界提前40毫秒。固定8例仍通过3例。

[在双脚支撑下把颈部转回站立姿态](reports/getup-supported-neck-return/README.md)。第400拍后颈部成功回正，但5例在260至360毫秒时质心已越过双脚前缘。固定8例仍通过3例，保留原权重。

[双膝跟踪余量对起身和交接的影响](reports/getup-knee-reserve/README.md)。9例实际收到修改，固定8例共同新增0例。223连续站稳由两遍2.24秒缩短至1.10秒，请求与实际仰卧的限时通过数均比两遍原控制少1例。

[相同腿部跟踪下的末段目标姿态对照](reports/getup-settled-target/README.md)。428连续站稳3.68秒，切换到站立控制后左脚在第557拍离地；176的切换观测有9/25拍倾角超限。固定8例仍通过3例，沿用原权重。

[末段双足承重时的腿关节跟踪](reports/getup-settled-leg-tracking/README.md)。固定8例仍通过3例。428连续双脚承重且头部离地由20毫秒延至2020毫秒，第550拍倾角15.65°，仍超过15°。可沿逐拍数据复查。

[起身末段的躯干倾角](reports/getup-terminal-tilt/README.md)。在同一存档上，末段倾角规划收紧约5.5度，223和428实测均只减少约0.8度。固定8例共同新增0例。

[用同一个存档复查起身](reports/getup-disk-fork/README.md)。第175拍保存物理状态和控制器历史，用新的进程恢复，比较随后26拍。

[沿前后方向找出428离地前的偏差](reports/getup-planted-ankle-feedback/README.md)。按同一阈值测量，前后方向的偏差比侧向早360毫秒。练习用实测与计划的同方向夹角复算。

[把起身终点抬高8毫米后，脚和头怎样接地](reports/getup-terminal-height-reserve/README.md)。从223的第265拍开始，分别读规划高度、实测倾角和双脚接触，再自己复算固定8例的成绩。

[按跌倒姿态选择滚翻模型](reports/supine-release-roll-actor/README.md)：在相同入口比较两遍自训练滚翻和按姿态切换官方模型，候选完成滚翻落地865/896。

[先移重心再抬头的动力学复验](reports/getup-head-release-balance-physical/README.md)：按同一第175拍复核，固定8例共同新增0例。[复查颈部目标与实测角](reports/getup-neck-target-handoff/README.md)可解释开始起身时关节目标为什么还在机械范围外。

[自身碰撞约束的四组动力学复验](reports/getup-self-contact-physical/README.md)：候选在固定8例中共同新增0例，四组对照的每个场景均已逐项复核。

[起身路径自身碰撞复查](reports/getup-support-path-physical/README.md)中，三组共用第175拍状态。候选在8个场景实际触发，固定8例共同新增0例；223和428规划时头部与躯干严重重叠，实际关节未能跟上。

[双踝调平的同快照复验](reports/getup-pivot-ankle-level/README.md)中，两遍原控制和候选分别有888、888和886例完成起身并进入滚翻。候选实际只触发428，固定8例共同新增0例，保留原权重。

[转正阶段双脚压力中心复查](reports/getup-pivot-pressure-response/README.md)显示428两遍都在第207拍由头部持续承担超过半个体重，第244拍双脚完全卸载。按第299拍的脚底受力位置复查它为什么转正后仍靠头支撑。

[两例起身时的头部重新承重](reports/getup-223-428-load-response/README.md)记录了223和428的两遍2ms回放。先在慢放里找双脚同时承重，再看头部何时重新压地。428在晚段能够转正，但机身仍低于站立下限。

[滚翻颈部动作提前40ms](reports/roll-neck-pulse-timing/README.md)完成三路短程对照。两遍参照和候选分别有860、864、851例完成滚翻落地（各896例）。候选停在短程门槛，继续复查起身与滚翻阶段的失分。

[颈部候选的完整路线复验](reports/neck-contact-full-route/README.md)已归档。两遍左平移准入均为120/128，下一组把颈部脉冲提前40ms，保持幅度和时长。

## 低摩擦起身的近期复验

|修改|固定8例共同恢复|两种姿态口径均保持|记录|
|---|---:|---|---|
|仰卧转正时限制颈部目标|1/8（404）|否|[指令与实测](reports/getup-neck-limit/README.md)|
|回倒600ms后释放颈部|0/8|否|[回倒时序](reports/getup-rebound/README.md)|
|35°附近增加右髋偏航|0/8|否|[成功参照与单项对照](reports/getup-35-transfer/README.md)|
|固定足底支点的质心路径预检|3/10例满足几何条件|动力学同快照评估进行中|[支撑区与25个中间姿态](reports/getup-planted-shift/README.md)|
|仰卧单帧指令与已训练右侧卧模型四组对照|4/8（152、297、404、439）|实际四姿态保持，请求右侧卧少1例|[四组慢放与两种姿态交叉复核](reports/getup-paired-route/README.md)|
[滚翻中段颈部俯仰对照](reports/roll-midpoint-neck-contact/README.md)记录同一快照的两遍原控制和一组候选。三路落地依次为865、864、873例（各896例），候选七项指令中最低准入123/128。

[最新低摩擦路线复验](reports/getup-guidance-full-route/README.md)按每项指令记录准入与完成情况。[全局目标](../docs/training/full_training_plan.md)列出固定8例起身、两遍开发回归与独立验收的先后顺序。
|冻结权重后复核仰卧起身|两种续训权重均共同恢复0/8。固定输入下297目标误差下降，真实轨迹仍未站稳|采用已通过起身门槛的组合做两遍原低摩擦连续路线|[四组结果、逐帧动作与同步慢放](reports/getup-release-guidance-evaluation/README.md)|
|仰卧释放动作的等预算续训|两组各17次更新、每组1,253,376条转移；362条训练观测的腿部误差为对照0.11830rad、候选0.10119rad|已核验恢复点、ONNX和完整录像，进入四组同释放物理评估|[训练曲线、原片与核验](reports/getup-release-guidance/README.md)|
|转正后由站立策略接手|固定8例恢复297和439，双口径保持；428切换后最高117.98mm|仰卧分支进入等预算续训，开发路线待复验|[慢放、实际载荷与训练准入](reports/getup-pivot-stand-entry/README.md)|
|转脚后由双脚接住机身|428和863转正，均未站稳；固定8例共同恢复297和439|两种右侧卧口径均比第二遍原控制少1例，继续冻结权重，检验站立策略接手|[轨迹、慢放与四姿态计数](reports/getup-planted-pivot/README.md)|
|右侧卧倾角仍高时由原厂起身策略接管1秒|0/8|两例实际接管，均仍由头和双足支地|[接管慢放与跨种子复查](reports/getup-side-retry/README.md)|
|右侧卧两遍原控制的420ms物理步重放|4个场景各210帧|562和836在2ms出现约束行地址与速度差|[物理步曲线和复查命令](reports/getup-right-replay/README.md)|
|增加关节速度条件再替换起身指令|3/8（152、297、439）|实际右侧卧148/152，原控制两遍150/152|[分组结果、慢放与恢复点核验](reports/getup-release-velocity/README.md)|
|释放后60ms替换一帧整身指令|3/8（152、297、439）|两种仰卧口径均比第二遍原控制少1例|[转正动量、慢放与逐姿态结果](reports/getup-momentum-balance/README.md)|
|最早卸载控制帧给右脚10mm前摆目标|0/8|否|[物理步落点与32组轨迹复查](reports/getup-swing-step/README.md)|
|回倒600ms后短时切换官方起身策略|0/8|否|[同帧换模、整段结局与足底几何](reports/getup-official-retry/README.md)|

以上均为开发种子1257的固定权重对照，学习更新为0。下一项检验右脚摆动时的实际前移和着地位置。



首次学习从[仿真训练到实机验证学习手册](../docs/training/sim2real_learning_guide.md)进入。要复查当前结果，先播放[颈部与左脚的50倍慢放](reports/getup-neck-order/neck-order.mp4)，按[逐帧练习](../docs/training/getup_learning_path.md)读取2、14和84ms的同次仿真数据。

| 阶段 | 确认的结果 |
| --- | --- |
| [头部最近点切换](reports/getup-head-edge/README.md) | 第137步快照中，改变头俯仰后297仍在90ms切换最近点、94ms失去右脚支撑。 |
| [释放后的转正](reports/getup-release-turn/README.md) | 成功例先在头部支撑期间短暂转得更快，随后头部与左脚共同承重。降低倾倒速度的时间窗早于持续转正。 |
| [接触力矩](reports/getup-support-moment/README.md) | 两对成功例截至观察终点的左脚外倾角冲量都较小，颈部相对运动也影响躯干转速。 |
| [颈部指令与左脚力矩](reports/getup-neck-order/README.md) | 第100步同一快照，两原一候选，各896例。候选仅在第103步增加0.10rad颈部俯仰，持续20ms。固定8例触发7例，共同恢复0例，仰卧通过数下降，PPO更新0次。 |

**下一处复查。** 297的候选在82ms就产生左脚外倾力矩。对齐80–84ms的左脚间隙、落地速度和力臂，再决定是否修改控制。续训要求固定8例共同恢复至少2例，且请求姿态与实际落地姿态的四姿态通过率均保持。[逐例评分](reports/getup-neck-order/verification.json)

**实机接续。** 已登记原厂App自启和15台舵机在线。上次现场记录显示IMU初始化失败，机械中位待标定。恢复传感器反馈后，按顺序完成标定、原厂走停、手柄验收和单槽换模。[硬件现场记录](hardware/2026-11-22/README.md) · [换模与回退](../docs/runbooks/xgo_duck_self_trained_policy_replacement.md)

本次发布保留当前教材、最近四阶段的诊断与评分、代表性媒体、实验配置和关键分析代码。教材中的入门复查可直接使用已发布的数据。全量仿真快照、原始求解器轨迹、训练缓存及长日志按原运行编号保存在本机。原厂与自训练模型沿用既有交付；本次对照没有产生新权重。[此前关键交付](handoff/2026-11-22/README.md)

