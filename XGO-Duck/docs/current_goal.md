# XGO-Duck当前进度与目标

**2026年12月15日进度。** 固定8例中只有677号两遍原控制均未通过。左髋单拍对照共改令4次，共同恢复0例。按时起身、末段持稳与滚翻准入三项均通过的原控制为888/896和887/896，左髋对照为886/896和887/896。两套仰卧分组均低于原控制较高值。保留原控制和权重，实机继续暂停。

[左髋转向单拍对照](../records/reports/rise-before-unload/README.md) · [离线逐拍复查](../records/reports/rise-before-unload/review.html) · [四组慢放](../records/reports/rise-before-unload/trial.mp4) · [历史重复运行](../records/reports/rise-before-unload/repeats.png)

[前倾与右踝对照](../records/reports/rise-sagittal-return/README.md) · [离线逐拍复查](../records/reports/rise-sagittal-return/review.html) · [四组慢放](../records/reports/rise-sagittal-return/matched.mp4) · [持稳成绩](../records/reports/rise-sagittal-return/comparison.png)

[交接后转速与持稳](../records/reports/rise-early-spin/README.md) · [六格同步慢放](../records/reports/rise-early-spin/aligned.mp4) · [转速与俯仰曲线](../records/reports/rise-early-spin/comparison.png) · [第395步](../records/reports/rise-early-spin/step-395.png)

[左膝预警与评分时机](../records/reports/rise-second-spin/README.md) · [两段慢放](../records/reports/rise-second-spin/aligned.mp4) · [转速曲线](../records/reports/rise-second-spin/comparison.png) · [全批第401步](../records/reports/rise-second-spin/batch-401.png)

[逐次求解](../records/reports/rise-spin-steps/README.md) · [四路同步慢放](../records/reports/rise-spin-steps/solves.mp4) · [交换运行顺序](../records/reports/rise-spin-order/README.md) · [站稳评分](../records/reports/rise-spin-order/comparison.png) · [左脚中断慢放](../records/reports/rise-spin-order/contact.mp4)

[交接后100ms](../records/reports/rise-first-hundred/README.md) · [右膝单拍复验](../records/reports/rise-second-knee/README.md) · [载荷与转速曲线](../records/reports/rise-second-knee/comparison.png) · [同步慢放](../records/reports/rise-second-knee/phase.mp4) · [第401步](../records/reports/rise-second-knee/step-401.png)

[交接前60ms](../records/reports/rise-unload-duration/README.md) · [接触时序](../records/reports/rise-unload-duration/comparison.png) · [动作慢放](../records/reports/rise-knee-feedback/phase.mp4) · [短暂离地与模型回退](../records/reports/stand-brief-lift/README.md) · [位移偏差](../records/reports/stand-brief-lift/comparison.png)

[固定姿态接触复查](../records/reports/rise-contact-translation/README.md) · [原位与平移对照图](../records/reports/rise-contact-translation/comparison.png)

[固定输入对照](../records/reports/rise-replay-momentum/README.md) · [接触慢放](../records/reports/rise-replay-momentum/contacts.gif) · [角动量曲线](../records/reports/rise-replay-momentum/comparison.png)

[头部受力分解](../records/reports/rise-feedback-head/README.md) · [高度与接触点](../records/reports/rise-feedback-head/comparison.png) · [原始慢放](../records/reports/rise-knee-feedback/phase.mp4)

[同姿态交接配对](../records/reports/rise-handoff-peers/README.md) · [双膝反馈对照](../records/reports/rise-knee-feedback/README.md) · [同步慢放](../records/reports/rise-knee-feedback/phase.mp4) · [第355步](../records/reports/rise-knee-feedback/step-355.png) · [头部载荷](../records/reports/rise-knee-feedback/contact.png)

[677号左脚受力区](../records/reports/rise-sole-regions/README.md) · [分区曲线](../records/reports/rise-sole-regions/comparison.png) · [同步慢放](../records/reports/rise-fixed-sole-677/replay.mp4) · [连续路线反馈停更](../records/reports/stand-route-freshness/README.md) · [逐拍示例](../records/reports/stand-route-freshness/comparison.png)

[677号左踝对照](../records/reports/rise-fixed-sole-677/README.md) · [同步慢放](../records/reports/rise-fixed-sole-677/replay.mp4) · [受力位置与支撑](../records/reports/rise-fixed-sole-677/comparison.png) · [踝轴力矩与实测角度](../records/reports/rise-fixed-sole-677/moment.png)

[677号右踝增量复验](../records/reports/rise-ankle-677-repeats/README.md) · [同步慢放](../records/reports/rise-ankle-677-repeats/ankle.mp4) · [载荷与转速](../records/reports/rise-ankle-677-repeats/comparison.png) · [反馈停更复查](../records/reports/stand-repeated-frame/README.md)

[七阶段进度](#七阶段进度) · [恢复顺序](#本轮安排) · [零基础学习手册](training/sim2real_learning_guide.md) · [开发与部署报告](reports/development_report.md)

## 当前基准与验证范围

|要判断的问题|依据|结论|
|---|---|---|
|哪个方案可以继续作基准|[低摩擦连续路线独立验收](../records/reports/standing-transfer-independent/README.md)和[42.5秒录像](../records/reports/standing-transfer-independent/route.mp4)|摩擦系数0.8、7.7V、独立种子2247，完成869/896例，完成率96.99%。整批覆盖九动作，每例在起身和滚翻后只接一条末段指令。|
|为什么还要查起身|[标称摩擦复验](../records/reports/accepted-route-nominal/README.md)|摩擦系数1.0时，左转组首遍仅120例获准进入，复遍全程计121例，门槛为122/128。复遍297号在起身阶段失分。|
|能否采用新控制|[双膝交接全批复验](../records/reports/rise-knee-batch/README.md)|297号通过的候选甲没有实际改令，候选乙第356步才交接，合格0拍。677号两遍均在第401步因转速超限失去1拍。保留原控制和权重，续训与实机操作暂停。|
|是否可以换到实机|[三槽回退](../records/reports/slot-runtime-recovery/README.md)和[全批支撑判断](../records/reports/stand-foot-batch/README.md)|原厂状态包没有头部接触标志，姿态外推可能漏报。继续做电脑端验证。|

677号按同一步号比较，机身z轴转速从第396步起连续3拍分开。按接手后拍数比较，从第40拍起分开，对应全批甲第394步、乙第395步。同一标准下，左右脚总载荷均未持续分开。

677号按同一步号和接手时刻对齐，右脚掌绝对转速均从全批甲第380步起持续分开。扣除躯干转动后，右腿关节贡献在第380步仍有重叠。把复查间隔减半，脚掌与躯干按步号均从第380步分开。

[677号右脚掌转速分解](../records/reports/rise-turn-history/README.md) · [两种对齐曲线](../records/reports/rise-turn-history/spin.png) · [逐拍分量](../records/reports/rise-turn-history/spin.csv)

[接触力矩补录](../records/reports/rise-turn-wrench/README.md) · [两场景慢放](../records/reports/rise-turn-wrench/handoff.mp4) · [297号交接后对齐](../records/reports/rise-turn-wrench/paired297.png) · [677号角冲量](../records/reports/rise-turn-wrench/impulse.png)

297号对齐站立接手后，补录甲右脚力矩从第12拍持续偏离三条通过轨迹，躯干转速从第14拍持续偏离。三档判据的起点均相差2拍。

[右脚水平力与关节响应](../records/reports/rise-shear-terms/README.md) · [分解曲线](../records/reports/rise-shear-terms/terms.png) · [40条交接筛查](../records/reports/rise-shear-terms/proposal.csv)

297号补录甲、乙在接手后第12拍的右脚力矩差为23.42mN·m，水平力项为+25.42mN·m。左髋侧摆和右髋偏航目标从第9拍出现持续偏离，右踝实测转速从第10拍偏离。40条交接记录中，双膝条件延后交接且第9拍右踝目标上调的共有10条，其中5条已合格150拍。改动效果需要同状态对照。

[反转前后的双脚力矩](../records/reports/rise-spin-reversal/README.md) · [四遍对齐图](../records/reports/rise-spin-reversal/reversal.png)

439号与677号分别在第367、371步转向反转。反转后第5、6拍，677号四遍地面合力矩均转正，439号均为负。第5拍右脚力矩差主要来自水平力。439号右膝在反转当拍先下调目标，实测关节仍朝正方向运动。

[右膝下调对照](../records/reports/rise-knee-brake-probe/README.md) · [同步慢放](../records/reports/rise-knee-brake-probe/knee.mp4) · [两轮起点对照](../records/reports/rise-knee-brake-probe/prefix.csv)

[677号接触求解与439号左脚支撑](../records/reports/rise-head-onset-677/README.md) · [接触慢放](../records/reports/rise-head-onset-677/contacts.mp4) · [头部读数曲线](../records/reports/rise-head-onset-677/onset.png)

**第四阶段当前任务**　先对齐439号原控制甲乙与两遍左髋对照，从交接后第19拍之前追踪右脚载荷、左髋转速和目标差的先后。用297号复核。对465和167号检查未改令时的波动。优先验证改令前同状态能否重复，再做单因素对照，保持固定8例和两套四姿态门槛。

固定8例中至少共同恢复2例、原通过例保持、按请求和实际落地分组的四姿态均达到原门槛后，再复验九动作全程和速度跟踪，按结果决定是否续训。

[双膝交接全批复验](../records/reports/rise-knee-batch/README.md) · [逐拍复查页](../records/reports/rise-knee-batch/review.html) · [同步慢放](../records/reports/rise-knee-batch/batch.mp4) · [对照曲线](../records/reports/rise-knee-batch/comparison.png)

[头部接触复算](../records/reports/rise-head-query/README.md) · [局部试验](../records/reports/rise-knee-phase/README.md) · [局部同步慢放](../records/reports/rise-knee-phase/phase.mp4)

[接触与转向复查](../records/reports/rise-pivot-contact/README.md) · [297号四路慢放](../records/reports/rise-pivot-contact/pivot.mp4) · [转向前20ms](../records/reports/rise-pivot-contact/before.png) · [逐段评分](../records/reports/rise-pivot-contact/scores.csv) · [第349步交接](../records/reports/rise-pivot-contact/handoff.csv)

[左膝首拍保持对照](../records/reports/rise-contact-pair/README.md) · [五场景慢放](../records/reports/rise-contact-pair/knee.mp4) · [297号转速分解](../records/reports/rise-contact-pair/turn.png) · [两踝与脚底运动](../records/reports/rise-contact-pair/sole.png) · [4ms离线复查页](../records/reports/rise-contact-phase/review.html) · [头部与左脚接触时序](../records/reports/rise-contact-phase/README.md)

[按载荷等待对照](../records/reports/rise-load-timing/README.md) · [五场景同步慢放](../records/reports/rise-load-timing/wait.mp4) · [逐拍评分](../records/reports/rise-load-timing/windows.png) · [677号头部接触](../records/reports/rise-load-timing/head.png) · [297号左脚载荷](../records/reports/rise-load-timing/phase.png) · [历史交接复算](../records/reports/rise-ready-alignment/README.md)

[右踝下调量对照](../records/reports/rise-patch-pair/README.md) · [同步慢放](../records/reports/rise-patch-pair/wait.mp4) · [左脚分区受力](../records/reports/rise-patch-pair/sole.png) · [两轮重复范围](../records/reports/rise-patch-pair/repeat.png) · [历史反例](../records/reports/rise-patch-pair/direction.png) · [左脚受力点定位](../records/reports/rise-sole-patch/README.md)

[右髋限幅与左脚接触](../records/reports/rise-early-pair/README.md) · [同步慢放](../records/reports/rise-early-pair/wait.mp4) · [左脚接触细节](../records/reports/rise-early-pair/gap.png) · [累计角冲量差](../records/reports/rise-early-pair/reversal.png) · [历史受力重建](../records/reports/rise-early-wrench/README.md) · [重力读数时序](../records/reports/stand-gravity-clock/README.md)

[左膝历史输入对照](../records/reports/rise-left-knee-blend/README.md) · [同步慢放](../records/reports/rise-left-knee-blend/wait.mp4) · [左髋与持稳曲线](../records/reports/rise-left-knee-blend/comparison.png) · [历史复算](../records/reports/rise-history-switch/README.md) · [早期旋转与膝部切换](../records/reports/rise-history-switch/timing.png)

[右踝首拍对照](../records/reports/rise-entry-ankle/README.md) · [四场景同步慢放](../records/reports/rise-entry-ankle/wait.mp4) · [载荷与膝角](../records/reports/rise-entry-ankle/handoff.png) · [旋转与接触](../records/reports/rise-entry-ankle/spin.png) · [右膝位移分解](../records/reports/rise-entry-forces/README.md)

[交接首拍复查](../records/reports/rise-knee-ankle-entry/README.md) · [膝角、右脚载荷与俯仰转速](../records/reports/rise-knee-ankle-entry/entry.png) · [48次历史交接](../records/reports/rise-knee-ankle-entry/entry.csv)

[实测角保持对照](../records/reports/rise-neck-hold/README.md) · [四场景同步慢放](../records/reports/rise-neck-hold/wait.mp4) · [指令与载荷](../records/reports/rise-neck-hold/response.png) · [下颌触地与转速](../records/reports/rise-neck-force/README.md) · [固定8例历史触发记录](../records/reports/rise-neck-hold/coverage.csv)

[颈部单刻度对照](../records/reports/rise-neck-tick/README.md) · [四场景同步慢放](../records/reports/rise-neck-tick/wait.mp4) · [头部间隙分解](../records/reports/rise-neck-tick/response.png) · [固定电机输入](../records/reports/rise-motor-replay/README.md) · [脚部接触复核](../records/reports/stand-contact-refresh/README.md)

[统一3拍同步慢放](../records/reports/rise-wait-transfer/wait.mp4) · [四份快照的成绩](../records/reports/rise-wait-transfer/README.md) · [297号头部间隙](../records/reports/rise-contact-split/clearance.png) · [固定指令复查](../records/reports/rise-contact-split/README.md) · [惯性延迟](../records/reports/stand-imu-shift/README.md)

[677号同步慢放](../records/reports/rise-wait-third/wait.mp4) · [实测与观测转速](../records/reports/rise-wait-third/rates.png) · [提前一拍对照](../records/reports/rise-wait-third/README.md) · [四份快照复核](../records/reports/rise-wait-pair/README.md)

[六组交接复核](../records/reports/rise-wait-floor/README.md) · [甲组同步慢放](../records/reports/rise-wait-floor/rise.mp4) · [乙组同步慢放](../records/reports/rise-wait-floor/watch-rise.mp4) · [等待时间和合格拍数](../records/reports/rise-wait-floor/timing.png)

[正式名单与覆盖范围](../records/reports/rise-roster-audit/README.md) · [六组同步慢放](../records/reports/rise-switch-response/handoff.mp4) · [按延迟修正的同步慢放](../records/reports/rise-lag-pair/handoff.mp4) · [第406、408步接触与载荷](../records/reports/rise-lag-pair/contact.png)

[预测条件与误差分解](../records/reports/rise-prediction-gate/README.md) · [465号关节误差图](../records/reports/rise-prediction-gate/gate.png) · [扩展窗口逐次结果](../records/reports/rise-prediction-gate/extra-windows.csv)

[关节目标与失稳时间](../records/reports/rise-policy-input/README.md) · [同步曲线](../records/reports/rise-policy-input/response.png) · [双路外推逐次结果](../records/reports/rise-policy-input/pair.csv)

[方向与采样时间](../records/reports/rise-tilt-direction/README.md) · [第397步对照图](../records/reports/rise-sole-tilt/direction.png) · [脚底几何与误差范围](../records/reports/rise-sole-tilt/README.md)

[末段支撑与转速](../records/reports/rise-support-tail/README.md) · [同步慢放](../records/reports/rise-hip-trial/trial.mp4) · [支撑时长对照](../records/reports/rise-support-tail/support.png) · [头部接触复核](../records/reports/stand-sole-reference/README.md) · [两种输入的间隙图](../records/reports/stand-sole-reference/gap.png)

[远侧承重对照图](../records/reports/rise-hip-momentum/contact.png) · [角动量分解与复算](../records/reports/rise-hip-momentum/README.md)

[髋部动作顺序](../records/reports/rise-hip-order/README.md) · [三路同步慢放](../records/reports/rise-hip-trial/trial.mp4) · [前80ms载荷和转速](../records/reports/rise-hip-trial/early.png) · [末段评分曲线](../records/reports/rise-hip-trial/speed.png) · [对照结果与复算](../records/reports/rise-hip-trial/README.md)

[执行器响应](../records/reports/rise-right-pitch-drive/README.md) · [阈值对照](../records/reports/rise-turn-clock/README.md) · [等待余量的慢放](../records/reports/rise-turn-room/room.mp4) · [评分与复算](../records/reports/rise-turn-room/README.md) · [两种时钟对齐图](../records/reports/rise-turn-room/peer.png)

[同状态对照](../records/reports/rise-right-pitch-response/README.md) · [同步慢放](../records/reports/rise-right-pitch-response/response.mp4) · [整机与关节分解](../records/reports/rise-right-pitch-momentum/README.md) · [接触分布图](../records/reports/rise-right-pitch-impulse/impulse.png) · [4ms复查](../records/reports/rise-right-pitch-impulse/README.md) · [计算方法](../records/experiments/rise-right-pitch-impulse/analysis.md)

**右髋反馈**　[读数和指令复算](../records/experiments/rise-pitch-repeat/rate-method.md)

**转速方向复查**　[计算目的](../records/experiments/rise-pitch-repeat/analysis.md)

**第349步重复复查**　[结果和转速方向](../records/reports/rise-pitch-repeat/README.md) · [四对顺序与验收](../records/experiments/rise-pitch-repeat/protocol.md) · [首批同步慢放](../records/reports/rise-pitch-fork/fork.mp4)

**297号同状态局部对照**　[触发条件与验收](../records/experiments/rise-pitch-fork/protocol.md)

**接触时刻复查**　[结果和载荷曲线](../records/reports/rise-contact-clock/README.md) · [记录范围和验收要求](../records/experiments/rise-contact-clock/protocol.md)

**左髋单拍对照**　[成绩和同步慢放](../records/reports/rise-pitch-guard/README.md) · [条件与验收](../records/experiments/rise-pitch-guard/protocol.md)

**左髋指令复查**　[记录范围和验收要求](../records/experiments/rise-pitch-delivery/protocol.md)

**交接后复查**　[同拍对齐与配对结果](../records/reports/rise-after-transfer/README.md) · [载荷与转速](../records/reports/rise-after-transfer/transfer.png)

**短段诊断**　[固定整批输入](../records/reports/rise-fixed-input/README.md) · [4ms载荷与转速](../records/reports/rise-fixed-input/loads.png)

**前期结果**　[左膝角计时](../records/reports/rise-knee-clock/README.md) · [原控制首次差异](../records/reports/rise-knee-clock/paired.csv) · [指令与接触](../records/reports/rise-knee-clock/same-entry.png)

**电脑端并行复查**　[足底相对运动与滚翻落地判定](../records/experiments/roll-sole-motion/protocol.md)

**电脑端复查**　[膝角读数与交接时间](../records/reports/rise-knee-clock/sensitivity.csv) · [第632步滚翻接地](../records/reports/handoff-path-origin/roll.png)

**分段记录**　首遍左转组第1125步准入121/128，5例未进滚翻，774号和885号有效转角不足330°。首遍没有末段速度样本，复遍全程完成876/896例。

**本轮实验**　[左膝角决定何时结束等待](../records/experiments/rise-knee-clock/protocol.md)

**本轮路径复查**　[起身路径与滚翻入口](../records/experiments/handoff-path-origin/protocol.md)

**上次全程复验**　[标称摩擦九动作复验](../records/reports/support-delay-route/README.md) · [交接逐拍复查](../records/reports/support-delay-margin/README.md)

**交接对照**　[支撑与等待](../records/experiments/rise-support-delay/protocol.md) · [交接前的可用信号](../records/experiments/rise-readiness-signal/protocol.md)

**历史复查**　[固定8例历史覆盖](../records/experiments/rise-gate-coverage/protocol.md)

**历史试验**　[右髋侧摆单拍对照](../records/experiments/rise-right-roll-pulse/protocol.md) · [足底切向力与转速](../records/experiments/rise-ground-torque/protocol.md)

**转动复查**　[转动时间窗](../records/experiments/rise-rotation-window/protocol.md)

**本轮复查**　[单拍左踝增量](../records/experiments/rise-ankle-increment/protocol.md) · [分歧与转动方向](../records/experiments/rise-shift-onset/protocol.md) · [起身闭环](../records/experiments/rise-shift-feedback/protocol.md) · [交替顺序复查](../records/experiments/rise-shift-repeat/protocol.md) · [平面位置复查](../records/experiments/rise-plane-shift/protocol.md) · [原生接触与受力复查](../records/experiments/rise-native-head/protocol.md)

**已完成复查**　[头部接触与左髋限速复核](../records/experiments/rise-head-boundary/protocol.md)

**本轮归档**　[膝踝响应](../records/experiments/rise-pitch-spill/protocol.md) · [单髋输出](../records/experiments/rise-pitch-only/protocol.md) · [原控制重复差](../records/experiments/rise-pitch-only/repeat-check.md) · [逐层限速](../records/experiments/rise-pitch-only/limits.md) · [状态包时间](../records/experiments/stand-packet-clock/protocol.md)

**归档位置**　此前已核验的[右踝对照提交](https://github.com/FTP-LI/RL-Project/commit/07210efb576f52d38938a8dfa5c228d937a89200)包含关键代码、报告、图表及复查数据。完整原始记录和模型包保留在本机。以下历史实验的后续安排以七阶段进度为准。

### 同一快照两次起身能否重复

第175步六组复验中，按支撑等待两遍共同恢复439号，增加倾角条件后两遍共同恢复0例。两套四姿态通过率保持。保留原控制与权重，续训和实机暂停。

[六组交接复核](../records/reports/rise-wait-floor/README.md) · [甲组同步慢放](../records/reports/rise-wait-floor/rise.mp4) · [乙组同步慢放](../records/reports/rise-wait-floor/watch-rise.mp4) · [等待时间和合格拍数](../records/reports/rise-wait-floor/timing.png)

**电脑端迁移。** [单脚接触复查](../records/reports/stand-foot-history/README.md)中，297号第408步已经卸载左脚，前两拍仍然双脚接触。扩大到六组896例后，连续确认并检查惯性读数的5376个窗口与仿真接触、转速和倾角三项判断一致，逐拍仍有2次错误确认和5次漏确认。详见[全批支撑判断](../records/reports/stand-foot-batch/README.md)。[三槽回退演练](../records/reports/slot-runtime-recovery/README.md)中，只恢复原厂文件时旧推理对象继续沿用先前模型。重新加载后3150个关节请求值与原厂参考逐项一致。实机仍暂停。

### 677号为什么第二遍差两拍

[临界区渐增修正](../records/reports/rise-switch-response/README.md)使677号两遍分别合格131和148拍。改为[只在两路都延迟时渐增](../records/reports/rise-lag-pair/README.md)，第353步同一快照下两遍原控制均为0拍，候选分别为150和148拍。第二遍第406、408步左脚接触标志为0。载荷显示取自刷新后的状态，评分取自此前的接触记录。保持每拍均需合格的要求。

**名单更正。** 此前四轮局部对照把重点观察组误称为固定8例。正式8例中只有223、297、439、677号闭环运行，只有677号实际应用修正。152、176、404、428号仅回放，346号单列观察。保留原权重。参见当时的[第175步全批交接](../records/reports/rise-support-delay/README.md)。

[正式名单与覆盖范围](../records/reports/rise-roster-audit/README.md) · [六组同步慢放](../records/reports/rise-switch-response/handoff.mp4) · [按延迟修正的同步慢放](../records/reports/rise-lag-pair/handoff.mp4) · [第406、408步接触与载荷](../records/reports/rise-lag-pair/contact.png)

### 677号站起后为什么还差一拍

465号第376步左踝和第378步头部侧倾的目标偏差主要来自角速度外推。将送给控制器的角速度预测增量减半后，离线48组中37组误差缩小、11组保持原输入。随后在GPU中分别恢复两批仿真，原权重、限速和持稳要求保持不变。

第349步同快照对照中，双路都滞后才考虑预测的方案恢复677号。改到第353步首次应用前重新保存状态，双路方案在677号通过149/150拍，唯一失分是第407步左脚失去接触。增加仅角速度滞后时的处理后，分路方案下观察组346号合格150拍，677号为0拍。各轮只统计局部持稳。保持现有权重，续训和实机暂停。

[第353步同状态复核](../records/reports/rise-gyro-fork/README.md) · [四组同步慢放](../records/reports/rise-gyro-fork/handoff.mp4) · [677号载荷曲线](../records/reports/rise-gyro-fork/timing.png) · [第349步三组对照](../records/reports/rise-gyro-trial/README.md) · [关节误差分解](../records/reports/rise-prediction-axes/README.md)

### 哪些时刻适合向前预测一拍

先检查同一角速度轴是否连续两次同向变化且都超过0.12rad/s，再要求预测前后对倾角增减的判断一致。原窗口中677号两段共16组的触发拍目标误差均缩小，465号末段8组保持原输入。

向前复查465号第355至395步，24组中18组改善，3组保持，2组误差区间重叠，1组误差增加。第376步角速度预测更接近参考，关节目标误差却增大，左踝差异最突出。保留原控制。以上均为固定状态离线复查。

[预测条件与误差分解](../records/reports/rise-prediction-gate/README.md) · [465号关节误差图](../records/reports/rise-prediction-gate/gate.png) · [扩展窗口逐次结果](../records/reports/rise-prediction-gate/extra-windows.csv)

### 关节指令是在失稳之前变化的吗

297号第3组限幅在第397步只换重力方向，14个模型输出都有变化，限速后只剩右髋偏航和头部俯仰。第398步右脚载荷归零，躯干总角速度从0.963升至1.058rad/s。677号原控制首遍在第398步对齐角速度时左膝目标相差0.08rad，但头部上一拍已经受力。8次回放中，覆盖第401步的连续超速均始于第369步。

只用两拍观测同时外推重力与角速度，677号第352至368步的指令误差缩小，但新增2次方向误判。465号第396至400步的8次回放中，14关节平均绝对目标误差均值从2.303增至5.985mrad。运动和噪声的影响见上方误差分解。此次为固定状态离线复查，训练和实机保持暂停。

[关节目标与失稳时间](../records/reports/rise-policy-input/README.md) · [同步曲线](../records/reports/rise-policy-input/response.png) · [双路外推逐次结果](../records/reports/rise-policy-input/pair.csv)

### 297号和677号的观测误差来自哪里

第397步，297号第3组右髋限幅后实际正在回正，倾角变化率为−7.97°/s。原观测推算为+5.71°/s，单换重力真值为−11.05°/s，单换角速度真值为+8.00°/s。677号在第396至400步的角速度比重力旧20ms。两项均来自仿真记录。

同一批455个时刻中，原观测误判68次，五拍重力估计误判42次，另用两脚最低点等高估计误判33次。等高估计在439号双脚接触时新增1次误判。保留原控制。关节响应见上方对照。

[方向与采样时间](../records/reports/rise-tilt-direction/README.md) · [第397步对照图](../records/reports/rise-sole-tilt/direction.png) · [脚底几何与误差范围](../records/reports/rise-sole-tilt/README.md)

### 站稳之前能从哪些信号看出差别

297号右髋限幅后，第1、2组在第401步前各持续双脚承重608和572ms。第1组末段转速峰值低于两遍原控制，第2组高于两遍原控制。5批51条开发轨迹中，评分前5拍的平均倾角在每批都与末段峰值和超速拍数正相关，但只判对本轮4组中的3组。第3组第397步出现观测与实际回正方向相反的情况。保留已验收方案。

电脑端另用9条起身轨迹复查头部接触。每20ms更新一次姿态、按舵机刻度取整、以较高脚底为参照，按编号轮流留出并用另外两个编号设阈值，39个接触时刻中9次被误判离地。保持原接触保护。本次仅读取存档，未运行新训练或连接实机。

[末段支撑与转速](../records/reports/rise-support-tail/README.md) · [同步慢放](../records/reports/rise-hip-trial/trial.mp4) · [支撑时长对照](../records/reports/rise-support-tail/support.png) · [头部接触复核](../records/reports/stand-sole-reference/README.md) · [两种输入的间隙图](../records/reports/stand-sole-reference/gap.png)

### 为什么要看左脚的承重位置

对齐第362步后的56ms。4组中每路左脚都有4个受力点。第1、2、4组右髋限幅后，左脚远侧比两遍原控制晚4ms承重，压力中心相对质心的Y坐标小约28mm。随后一次求解，躯干总角速度相对原控制均值的差增加约0.041至0.045rad/s，主要来自整机绕水平两轴的角动量变化。第3组远侧同步承重，速率差变化约−0.0008rad/s。第1、2组的末段峰值变化方向相反，继续按末段实际表现寻找改动依据。

[远侧承重对照图](../records/reports/rise-hip-momentum/contact.png) · [角动量分解与复算](../records/reports/rise-hip-momentum/README.md)

### 限制右髋侧摆能否让297号站稳

第365步前44ms，297号右髋侧摆速度已超过0.30rad/s，再过104ms左脚首次零载。按同一步号和控制器接手后的时间分别对齐，297号第362步右髋侧摆目标增量都高于3个仰卧成功例的范围。

从第362步同组快照分三路，保留两遍原控制，只把当拍右髋侧摆正向增量上限从0.04降到0.02rad。4组都在8ms测到右髋减速，40ms开始出现躯干总角速度变化方向不一致。第401至420步各组分别合格13、0、6、11拍，连续20拍合格0/4组。保留现用控制，学习更新0次。

[髋部动作顺序](../records/reports/rise-hip-order/README.md) · [三路同步慢放](../records/reports/rise-hip-trial/trial.mp4) · [前80ms载荷和转速](../records/reports/rise-hip-trial/early.png) · [末段评分曲线](../records/reports/rise-hip-trial/speed.png) · [对照结果与复算](../records/reports/rise-hip-trial/README.md)

### 达到触发条件后右髋有没有执行

8个快照逐4ms补录，右髋均在4ms出现力矩差，8ms测出角速度差。随后把右髋触发转速从−0.60提前到+0.30rad/s，4次都在第392步遇到每拍限速，实际调整0次。保留余量不足时的调整机会后，4次均在第393步下发−0.02rad。第401至420步分别合格11、4、6和4拍，均未连续合格20拍。保持原方案。

此前左髋试验的4次重复中，297号在第365步已出现左髋偏航和右髋侧摆的差异。与167、223和465号的12条同姿态成功轨迹比较，持续转得更快的起点按接手时刻对齐为第369步，按同一步号为第371步。髋部运动与支撑的先后关系见上方复查。

[执行器响应](../records/reports/rise-right-pitch-drive/README.md) · [阈值对照](../records/reports/rise-turn-clock/README.md) · [等待余量的慢放](../records/reports/rise-turn-room/room.mp4) · [评分与复算](../records/reports/rise-turn-room/README.md) · [两种时钟对齐图](../records/reports/rise-turn-room/peer.png)

### 右髋减小一拍后能慢多久

297号从同一第349步快照恢复4次，每次分别取早晚两个起点。每个起点均有两遍对照，调整组只在第一拍把右髋俯仰目标减小0.02rad。早触发60ms时，首次和补录各有4/4个起点绕竖直轴转得更慢。200ms时分别只有2/4和1/4仍明确减速。首次24条短轨迹在第401步起的观测范围内均有总转速超过1rad/s的记录。

补录的第1次早触发和第2次晚触发中，右脚仍有载荷，脚底远端却晚4ms接地。前者主要在60至140ms积累高差，后者在接地前40ms高差还在增加。两例前60ms的执行器输出见上方复查。

[同状态对照](../records/reports/rise-right-pitch-response/README.md) · [同步慢放](../records/reports/rise-right-pitch-response/response.mp4) · [整机与关节分解](../records/reports/rise-right-pitch-momentum/README.md) · [接触分布图](../records/reports/rise-right-pitch-impulse/impulse.png) · [4ms复查](../records/reports/rise-right-pitch-impulse/README.md)

### 第349步同状态的左髋对照

297号从左髋指令改变前的同一状态运行，首次两遍原控制和候选末段合格0、0、145拍。另做4对重复试验，原控制分别合格0、0、129、0拍，候选合格142、143、136、139拍。两组重复试验均为0/4次达到150拍。候选39拍转速超限中，35拍仅看绕竖直轴转速的绝对值已超过1rad/s。当前右髋反馈取另一方向的转速。右髋响应方向见上面的单拍对照。

[首次对照](../records/reports/rise-pitch-fork/README.md) · [同步慢放](../records/reports/rise-pitch-fork/fork.mp4) · [重复试验](../records/reports/rise-pitch-repeat/README.md) · [四对评分](../records/reports/rise-pitch-repeat/repeat.png) · [转速方向](../records/reports/rise-pitch-repeat/feedback.png)

### 297号第409步还有左脚载荷吗

第409步刷新后左脚有3个接触点，载荷约为体重的15.7%。只在原轨迹上替换接触读数，297号末段合格数从143变为144拍，仍有6拍转速超限。三组最终通过名单均保持。后续对照从第349步保存的完整状态开始。

[接触时刻复查](../records/reports/rise-contact-clock/README.md) · [双脚载荷和转速](../records/reports/rise-contact-clock/clock.png) · [逐例对照](../records/reports/rise-contact-clock/scenes.csv)

### 左髋只改一拍后，297号还差哪几拍

[重建左髋目标](../records/reports/rise-pitch-delivery/README.md)后，从第175步同一快照运行两遍原控制和一组左髋单拍候选。标称摩擦下，按时起身、末段持稳和滚翻准入三项均过的分别为888、886、885例，每组896例。297号在最后150拍合格143拍，6拍转速超限、1拍左脚接触判定失分。固定8例共同恢复0例，两套姿态中的右侧卧和仰卧通过数都低于原控制较高值。保留已验收方案，学习更新为0。

[三组结果与复查](../records/reports/rise-pitch-guard/README.md) · [起身慢放](../records/reports/rise-pitch-guard/rise.mp4) · [额外观察慢放](../records/reports/rise-pitch-guard/watch-rise.mp4) · [转速与逐拍评分](../records/reports/rise-pitch-guard/hold.png)

电脑端另用1778次滚翻入口检查[脚底相对运动](../records/reports/roll-sole-motion/README.md)。理想角度下，增加变化量限制后与原判据同步切换的例数从1724降到1706。893号仍提前180ms，17号到原切换时只积累99拍。保留原接触保护。

### 交接后先变的是哪个关节

677号两条候选轨迹都在第353步交接。第363步足底载荷差短暂增大，第384步右膝目标差达到0.068rad，但直到第401步，右膝实测角差最大仅0.036rad。第395步躯干转速差达到0.917rad/s。现有轨迹不足以把转速变化归因于右膝。

[交接后49拍](../records/reports/rise-after-transfer/transfer.png) · [配对方法和结论](../records/reports/rise-after-transfer/README.md) · [同侧膝角复查](../records/reports/rise-after-transfer/orders.csv)

### 固定整批输入的起身复查

**固定整批目标后，677号两遍在第204步的右脚承重过程相同。** 第一次求解时约为体重的12%，之后4次均为0。297号与439号仍出现右脚承重差异。现有证据支持继续检查交接后的躯干转速。 [载荷和转速曲线](../records/reports/rise-fixed-input/loads.png) · [固定输入报告](../records/reports/rise-fixed-input/README.md)

### 从左膝角到站稳

**保留已验收方案，续训和实机暂停。** [交接计时对照](../records/reports/rise-knee-clock/README.md)使用种子1257、摩擦系数1.0和第175步同一快照。原控制首次符合条件就交接，候选至少等1拍，左膝达到0.705rad或等满4拍后，满足全部原条件才交接。两遍原控制各通过887/896例，候选889/896例。此处统计按时起身、最后150拍持续站稳和第600步滚翻准入三项全过。

请求姿态和实际落地姿态各四组均保持通过率。固定8例中，两遍原控制各通过6例，候选通过7例。两遍原控制共同失分的只有677号，候选也未恢复它。297号与439号各有一遍原控制通过，均不计入共同恢复。因此共同恢复0例，要求至少2例。

[第353步交接的两条轨迹](../records/reports/rise-knee-clock/same-entry.png)中，677号在第204步右脚接触已不同，目标角在第300步才首次不同。第401步，按支撑等待与按膝角等待的躯干转速分别为0.813和2.867rad/s。另做的[读数延迟复查](../records/reports/rise-knee-clock/sensitivity.csv)显示，膝角晚20ms使8次交接中2次在原交接拍仍需等待。

[三例同步慢放](../records/reports/rise-knee-clock/rise.mp4) · [另外三例慢放](../records/reports/rise-knee-clock/watch-rise.mp4) · [逐拍站稳曲线](../records/reports/rise-knee-clock/hold.png) · [滚翻第632步接地复查](../records/reports/handoff-path-origin/README.md)

### 标称摩擦下的九动作复验

**保留原方案，暂不续训。** [按支撑等待的两遍全程](../records/reports/support-delay-route/README.md)使用开发种子1257和摩擦系数1.0。首遍滚翻通过882例，左转组仅121/128例获准进入末段，提前结束。复遍滚翻通过878例，全程完成876/896例，七组均达到要求。只有复遍通过。

首遍左转组有5例没进入滚翻，774号和885号的有效转角分别为326.76°和329.19°。677号初筛站稳150拍，全程两遍都为0拍。首遍等待时第348步倾角超限，随后3拍头部接地。[读数复查](../records/reports/support-delay-margin/README.md)显示，模拟载荷偏差和单拍延迟均未改变677号的等待分档。

[四例起身慢放](../records/reports/support-delay-route/rise.mp4) · [三例滚翻慢放](../records/reports/support-delay-route/roll.mp4) · [有效转角](../records/reports/support-delay-route/roll.png) · [速度误差](../records/reports/support-delay-route/tracking.csv)

### 交接时多等几拍

[交接前5拍的载荷](../records/reports/rise-readiness-signal/README.md)能区分历史对照里439号和677号的支撑状态。首次允许交接时，若两脚在这5拍始终各承担至少40%的体重，至少等4拍，否则至少等1拍。每拍20ms，交接时重新检查原条件。

[第175步同快照对照](../records/reports/rise-support-delay/README.md)中，原控制甲、乙、候选通过起身、持稳和滚翻准入的数量分别为887、886、888例，每组896例。固定8例从两遍各5例到7例，439号和677号共同恢复，297号仍未通过。固定组外346号新增失分。两套四姿态达到要求，权重保持不变。

[起身同步慢放](../records/reports/rise-support-delay/rise.mp4) · [346号等三例慢放](../records/reports/rise-support-delay/watch-rise.mp4) · [转速与合格拍数](../records/reports/rise-support-delay/hold.png) · [第401步对照](../records/reports/rise-support-delay/step-401.png)

### 估计姿态能区分头部接触吗

[电脑端反馈对照](../records/reports/stand-feedback-sensitivity/README.md)复算了9条历史轨迹。62拍交接窗口中，基准漏报6/39拍、误报7/23拍。只给俯仰估计增加0.1°会将全部23拍离地误判为接触。减少0.1°则漏掉全部39拍接触。这里的角度偏差是合成试验条件。保留原仿真接触保护。

[原厂姿态融合离线复查](../records/reports/stand-fusion-reference/README.md)中，10ms回包但隔次重复惯性时间戳的结果与20ms更新相同。在理想重力方向输入、当前关节刻度条件下，两组在交接窗口均漏报19/39拍、误报12/23拍。该对照单独评估更新频率。

### 固定8例与起身交接时机

**保留当前权重和验收条件。** [历史共同恢复复查](../records/reports/rise-gate-coverage/README.md)逐批核对了14份记录。13份有候选，其中9份有至少2例被两遍原控制共同漏掉。每批实际共同恢复至多1例。677号在11份候选记录中共同失分，439号和297号各有7份。据此选择交接前的双脚载荷做对照。

[三组转速曲线](../records/reports/rise-gate-coverage/transfer.png)显示，推迟交接的两种方案都让439号连续站稳150拍，677号却在第401、402步超速。早期腿部补偿减半后，677号连续站稳150拍，167号和465号又失分。不同批次的成功例分别记录。

[足底力矩复查](../records/reports/rise-ground-torque/README.md)中，439号原位置两遍的右脚负向角冲量均大于左脚。[第391步右髋侧摆对照](../records/reports/rise-right-roll-pulse/README.md)在第一份快照中改变目标0.02rad，20ms后实测角仅相差约0.0000077rad，第二份快照没有触发。两份都未满足扩展条件。

[六组慢放](../records/reports/rise-right-roll-pulse/right-hip.mp4) · [第401步截图](../records/reports/rise-right-roll-pulse/step-401.png) · [左右脚力矩](../records/reports/rise-ground-torque/force.png) · [逐批判定](../records/reports/rise-gate-coverage/summary.csv)

<details>
<summary>首拍复核、速度跟踪与起身对照</summary>

### 什么时候开始转动

[起身转速曲线](../records/reports/rise-rotation-window/rotation.png)与[逐拍对照](../records/reports/rise-rotation-window/README.md)显示，移近原点后，439号两遍都在第401步前持续转动，677号两遍的总角速度则在评分开始后第407和409步才首次超限。原位置的677号两遍分别只有0拍和1拍超速。接下来回到原位置核对脚底切向力和绕竖直轴的力矩。

### 左脚短暂接住后能否持续承重

**保留现有控制和权重。** [677号单拍左踝对照](../records/reports/rise-ankle-increment/README.md)在第353步只减少0.001rad。移近原点后，候选第358步的左脚载荷由两遍原控制的零提高到0.520倍体重，16ms后再次低于门槛。90次求解中双足达标次数依次为88、87、88，候选与原控制较好的一遍持平。[载荷曲线](../records/reports/rise-ankle-increment/curve.png)和[逐例结果](../records/reports/rise-ankle-increment/results.csv)可复查这个差别。

[接触点复查](../records/reports/rise-native-head/README.md)和[平面位置对照](../records/reports/rise-plane-shift/README.md)发现，临界接触对水平位置敏感。[固定指令重复试验](../records/reports/rise-shift-repeat/README.md)中，两位置各比较4160次，移近原点后头部受力有无不一致的次数由104降到0。换成[实时反馈控制](../records/reports/rise-shift-feedback/README.md)后，第401至550步连续站稳的固定8例在原位置为6例、5例，移近后为6例、6例。223号改善，677号合格拍数减少。原坐标和完整验收规则保持。

[四遍同步慢放](../records/reports/rise-shift-feedback/standing.mp4) · [第401步截图](../records/reports/rise-shift-feedback/step-401.png) · [首次差异与转速分解](../records/reports/rise-shift-onset/README.md)

### 头部接触与左髋限速复查

[关键曲线](../records/reports/rise-head-boundary/jaw.png)和[逐帧复查](../records/reports/rise-head-boundary/README.md)显示，297号152ms和439号40ms出现了3帧网格间隙与求解承重不一致的情况。234个决策时刻的接触标志都与实际受力有无对应。677号三组均在第350至371步连续22拍达到左髋俯仰限速。保留接触判据和限速。

### 单独改变左髋俯仰，能否帮助站稳

**三组均通过887/896例，保留原控制和权重。** 固定8例中，原控制甲通过5例，乙通过7例，候选通过6例。两遍原控制共同失分的只有677号，候选也在这例失分。共同恢复0例，要求至少2例。两种四姿态统计均保持。本次只验收到第600步滚翻准入。

[上轮膝踝响应](../records/reports/rise-pitch-spill/README.md)显示，只改模型输入会同时影响多个关节。本次沿用同一第342步快照，只采用新推理中的左髋俯仰。在677号，24拍中只有前两拍改变了实际下发角。其余22拍两种请求都达到同一单拍限速。297、439号两遍原控制的头部载荷在候选改动前已经分开。

[本次试验报告](../records/reports/rise-pitch-only/README.md) · [三组同步慢放](../records/reports/rise-pitch-only/rise.mp4) · [第401步截图](../records/reports/rise-pitch-only/step-401.png) · [载荷与下发角](../records/reports/rise-pitch-only/support.png) · [两套姿态统计](../records/reports/rise-pitch-only/postures.csv)

[状态包时间戳复查](../records/reports/stand-packet-clock/README.md)用3132个合成包检查时间对齐。模拟采样早于打包12ms、传输4ms的条件下，62个交接窗口采样中有45个出现接触判断分歧。保留原接触保护。

### 左髋动作记忆与起身结果

**候选共通过887/896例，固定8例共同恢复0例，要求至少2例。** 同一第342步快照的两遍原控制分别有885、886例通过按时起身、末段连续站稳和滚翻准入。候选保持了请求姿态和实际落地姿态两套通过率，多恢复了固定名单外的346号。297、439、677号的末段合格拍数仍均为0/150。保留已验收控制与权重。

唯一输入改动是在站立交接后的24拍，用上次已下发的左髋俯仰目标替代模型原请求的动作记忆。8例中7例首次改动时，变化最大的电机目标是左膝。297、439、677号在24拍内的最大目标差均出现在踝关节。

[联合结果与复查](../records/reports/rise-pitch-memory/README.md) · [三组慢放](../records/reports/rise-pitch-memory/rise.mp4) · [第401步截图](../records/reports/rise-pitch-memory/step-401.png) · [左髋请求、下发与实测曲线](../records/reports/rise-pitch-memory/pitch.png) · [分姿态统计](../records/reports/rise-pitch-memory/postures.csv)

### 头部接触与交接输入

[接触刷新复查](../records/reports/rise-contact-refresh/README.md)核对了783组读数。接触力按积分前的姿态求解，随后身体运动4ms，控制器在新姿态下读取刷新后的接触标志。297号第351步，原控制甲的头部最低点距地面−0.25μm，乙为+2.28μm。两遍选择了不同的交接时刻。

[固定输入复算](../records/reports/rise-pitch-feedback/README.md)只替换左髋俯仰的上一拍动作记忆。24条轨迹中23条的平均请求偏差变小。600拍中，154拍的左髋目标改变超过0.00002rad。[电脑端角速度补偿](../records/reports/stand-contact-timing/README.md)在12ms延迟假设下减少误报，但交接窗口内39个有接触的时刻漏掉26个。继续使用原接触保护。

**连续三拍读到头部离地，仍有7/8个候选交接窗口出现短暂受力。** 从第342步同一快照复跑，原控制甲、乙和三拍候选同时通过按时起身、末段站稳、滚翻准入的分别为886、887、886例，每组896例。固定8例中共同恢复0例，要求至少2例。按请求和实际落地统计的仰卧起身均比原控制乙少1例。保留原控制和权重。

297号在原控制乙中站稳149/150拍。第428步双脚仍有载荷、头部已卸载，躯干角速率达到1.269rad/s，超过1rad/s。第427至428步的竖轴转速增量为0.369rad/s，整机角动量项占0.352rad/s。见[转动分解和逐步复查](../records/reports/rise-turn-at-428/README.md)及[交接和转速曲线](../records/reports/rise-turn-at-428/turn.png)。对齐297号第351步和677号第345步，核对求解结束到控制器取数之间接触数据的刷新顺序，用439号复核。区分同一步的采样差和物理轨迹差，再决定单项对照。

[交接前的差异](../records/reports/rise-count-onset/README.md) · [三拍离地对照](../records/reports/rise-head-free-streak/README.md) · [接触慢放](../records/reports/rise-head-free-streak/contact.mp4) · [五例起身慢放](../records/reports/rise-head-free-streak/rise.mp4) · [采样时刻复核](../records/reports/stand-head-sampling/README.md)

**站立交接时只把关节转速换成整数读数，固定8例共同恢复1例，要求至少2例。** 以第341步同一快照复跑，原控制甲乙各887/896例通过起身、末段持稳和滚翻准入，量化组888/896例。两套四姿态按时起身率保持。439号站满150拍，但量化前的接手时刻已经不同。297号从146拍降到0拍，677号仍为0拍。继续保留现用方案，权重和实机状态不变。

上次双膝试验中，439号与677号都先出现持续转动，再出现左脚持续减载和头部受力。用四批96条交接轨迹复核，转动提示适合定位录像，仍会误报和漏报。

[转速量化闭环结果](../records/reports/stand-velocity-counts/README.md) · [三组同步慢放](../records/reports/stand-velocity-counts/rise.mp4) · [暂缓屈膝后的支撑](../records/reports/rise-after-hold/README.md) · [对齐首次改动的慢放](../records/reports/rise-after-hold/after.mp4) · [转动提示复核](../records/reports/rise-spin-screen/README.md)

**双膝对照让346号站稳，固定8例共同恢复0例。** 从第341步同一快照恢复，候选仅在双膝连续反向运动且支撑满足条件时，暂缓一侧屈膝最多两拍。按时起身、末段站稳和滚翻准入同时通过的场景为原控制甲886/896、乙887/896、候选888/896。346号在固定名单外。名单内的439号和677号均收到修改，120ms后膝更直，但最后都没有站稳。两种姿态统计保持，恢复门槛仍差2例。保留原控制和权重，九动作复验与续训待起身达标，实机暂停。

电脑端已复算78400个关节目标。固定身体轨迹、让策略逐拍使用自己的历史输出时，10ms插值反馈晚读10ms，目标角相对及时读取的最大差值为0.040305rad。下一步在仿真中检查身体实际响应。

[膝和踝对高度的影响](../records/reports/rise-knee-height/README.md) · [双膝对照结果](../records/reports/rise-knee-balance/README.md) · [接手慢放](../records/reports/rise-knee-balance/entry.mp4) · [同步全景](../records/reports/rise-knee-balance/rise.mp4) · [转速反馈时序](../records/reports/stand-feedback-period/README.md) · [模型包推理复查](../records/reports/stand-packet-replay/README.md)

**保留原有线性混合，权重保持不变。** 从第341步同一快照恢复，只改变站立策略在25拍内接手的速度。按时起身、末段持稳与滚翻准入三项同时通过的场景为原控制甲889/896、乙887/896、平滑混合885/896。固定8例里两遍原控制共同失分的只有677号，候选没有恢复它，另失去167号和346号。两套仰卧成绩均下降，九动作全程复验和续训仍待起身通过。实机继续暂停。

按各自站立接手时刻对齐，前40ms内头部重新受力的轨迹，甲乙各0/8，候选7/8。电脑端对照原厂换算常数，假定速度取最近的整数计数时，16次结束等待中12次会提前20至80ms。现场数据仍待测量。

[交接前后载荷](../records/reports/rise-support-return/README.md) · [平滑混合验收](../records/reports/rise-blend-ramp/README.md) · [同步慢放](../records/reports/rise-blend-ramp/entry.mp4) · [从角度估计转速](../records/reports/stand-rate-estimate/README.md) · [原厂状态包复算](../records/reports/stand-state-packet/README.md) · [舵机计数精度](../records/reports/stand-servo-resolution/README.md)

**起身多等一拍，346号站稳，固定8例共同恢复0例。** 从第317步同一快照出发，候选只把提前结束等待的条件改成连续两拍达标。标称摩擦下，按时起身、末段持稳、滚翻准入三项同时通过的场景，原控制甲为884/896，乙为885/896，候选为886/896。两种姿态统计均保持。346号在固定组外，固定组要求至少共同恢复2例。保留现用控制和权重，尚未进入九动作复验，实机继续暂停。

8个实际改变指令的场景均在决定多等一拍的20ms后才收到不同目标。297号甲有147拍达标，候选为0拍。电脑端用观测关节角和重力方向估算头部是否离地，在原本16次交接中，5次时机一致、3次提前、8次遗漏。继续保留原有头部保护。

[等待条件](../records/reports/rise-second-wait/README.md) · [同快照验收](../records/reports/rise-wait-confirm/README.md) · [三组同步慢放](../records/reports/rise-wait-confirm/rise.mp4) · [可用信号](../records/reports/stand-observed-gates/README.md) · [头部高度差](../records/reports/stand-head-clearance/README.md)

**两遍原控制均通过886/896例，共同通过885例。** 标称摩擦下，从第175步恢复同一快照，按时起身、末段持稳和滚翻准入三项同时计分。346号仅甲通过，465号仅乙通过。固定8例中，297、439、677号仍是两遍共同失分的场景。保留现用模型，未续训，实机继续暂停。

第176至220步，223、297、439、677号两遍关节目标完全一致。4ms后约束力和速度已出现微小差异，力矩随后分开。223号第203步两遍右脚接触标志不同，最后都站稳。电脑端从20条规划路径复算了16次站立交接。混合阶段5376个最终目标的最大绝对误差约0.00000197rad。载荷仍取自仿真。

[逐步求解复查](../records/reports/rise-restore-steps/README.md) · [两遍原控制慢放](../records/reports/rise-restore-steps/rise.mp4) · [223号载荷曲线](../records/reports/rise-restore-steps/solver.png) · [如何计算关节目标](../records/reports/stand-package-blend/README.md) · [重建交接时刻](../records/reports/stand-package-rise/README.md)

**相同指令下，速度差先于接触差出现。** [交接前后的48条记录](../records/reports/rise-blend-window/README.md)显示，现用控制通过的11条记录里，9条也曾在交接的前24拍快速旋转。223号现用甲与候选第176步已有微小速度差，第200步右脚接触标志不同，第300步下发目标才不同。[查看转速和载荷曲线](../records/reports/rise-blend-window/timeline.png)

**双髋限制生效前，机身已经快速旋转。** 标称摩擦下，从第175步同一快照恢复，每组896例。按时起身、末段持稳、获准滚翻三项同时通过的数量，现用甲为885例，现用乙为886例，候选为884例。固定8例共同恢复0例。按请求和实际落地统计，仰卧按时起身率都下降。保留现用控制，暂缓续训，实机继续暂停。

223、297、439、677号首次实际改写指令比绕竖直轴转速首次超过1rad/s晚340至660ms。223号在改写前已与现用甲转向相反。另用1212个仿真采样点复查，双脚高度差在1mm内仍可能有一脚未承重。

[双髋限制对照](../records/reports/rise-pitch-sum/README.md) · [同步慢放](../records/reports/rise-pitch-sum/rise.mp4) · [倾角曲线](../records/reports/rise-pitch-sum/tilt.png) · [677号旋转与卸载](../records/reports/rise-return-axes/README.md) · [脚底高度与承重](../records/reports/rise-support-gap/README.md)

**同一步交接也可能得到不同结果。** [6对现用控制的固定8例](../records/reports/rise-late-window/README.md)共96条重复记录，67条通过起身、末段持稳和滚翻准入。其余29条中，25条在末段出现倾角超限，另4条都来自297号。下方成绩只覆盖起身至滚翻准入。

677号两遍原控制均在第353步交接。乙在第403至407步短暂达标，第408步再次超速，第415步左脚短暂卸载，第418步评分标志才记录到左脚断触。另一项[右髋侧摆短段对照](../records/reports/rise-right-roll/README.md)实际改写9拍，右脚远侧接触时刻保持168ms，计分段仍超速两次。保留现用方案，尚未续训。实机继续暂停。

[两遍原控制慢放](../records/reports/rise-late-window/comparison.mp4) · [逐步曲线](../records/reports/rise-late-window/pair-677.png) · [4ms足底分析](../records/reports/rise-right-edge/README.md) · [右髋对照慢放](../records/reports/rise-right-roll/comparison.mp4)

**677号从第388步同一状态重放。** [左髋侧摆与偏航对照](../records/reports/rise-yaw-fork/README.md)各跑两遍单独等待和一遍限速。六条轨迹第401、402步均超过1rad/s。两项改动都未采用。现用权重保持，尚未续训。

[逐4ms补录偏航实验](../records/reports/rise-yaw-impulse/README.md)发现，第394步两遍等待组右脚各卸载4ms，限速组卸载12ms。第396步限速组的合力矩晚4ms转向制动。短段用于判断机制，固定8例共同恢复至少2例、请求姿态与实际落地姿态各四项保持、九动作复验等条件仍按原计划执行。

[六画面慢放](../records/reports/rise-yaw-fork/comparison.mp4) · [20ms控制曲线](../records/reports/rise-yaw-fork/comparison.png) · [4ms接触曲线](../records/reports/rise-yaw-impulse/contact.png) · [整机角动量分解](../records/reports/rise-yaw-momentum/README.md)

**左髋限速对照完成。** [四组同快照复查](../records/reports/rise-hip-slew/README.md)中，原控制甲、乙、单独等待、等待加限速分别有888、887、885、888例同时通过按时起身、末段持稳和滚翻准入，每组896例。两套四姿态保持。固定8例中两遍原控制共同遗漏0例，本轮无法验证至少共同恢复2例。保留现用模型，续训待验收。

只有677号在第400和401步触发限速，末段150步中144步合格。两组在触发前右脚支撑已有明显差异。后续复查已在首次实际修改前另存快照。

[四组同步慢放](../records/reports/rise-hip-slew/rise.mp4) · [载荷与转速](../records/reports/rise-hip-slew/comparison.png) · [交接信号时刻](../records/reports/rise-gate-timing/README.md) · [站立模型包复核](../records/reports/stand-package-feedback/README.md)

**站立交接多等至少80ms，固定8例共同恢复1例，续训要求至少2例。** [标称摩擦同快照对照](../records/reports/rise-entry-wait/README.md)中，两遍原控制分别有885/896和886/896例同时通过按时起身、末段持稳及滚翻准入，候选为888/896。请求姿态和实际落地姿态的四项通过率均保持。固定名单中只有439号计入共同恢复。保留现用方案。

677号第392步转速先超过1rad/s，第394步右脚载荷才降至零。第396步右脚重新受力，第401、402步仍因转速失分。[五条轨迹对齐](../records/reports/rise-rebound-sequence/README.md)后，两条失分轨迹从交接后第30、31拍开始持续请求左髋正向侧摆。左膝随后沿原方向加速，躯干转速分别在第36、38拍越过1rad/s。

[三组同步慢放](../records/reports/rise-entry-wait/rise.mp4) · [677号载荷与转速图](../records/reports/rise-entry-wait/onset.png) · [左髋请求与实际动作](../records/reports/rise-hip-request/README.md) · [单拍与五拍倾角比较](../records/reports/rise-observed-tilt/README.md)

**站立交接对照完成，固定8例中确认共同恢复1例，要求至少2例。** [从交接时刻对齐18条轨迹](../records/reports/rise-hold-alignment/README.md)后，只在原交接条件上增加仿真机身倾角≤15.5°的判断。[本轮对照](../records/reports/rise-entry-tilt/README.md)两遍原控制各通过886/896，候选通过888/896，按时起身、末段连续持稳和滚翻准入同时计分。两套四姿态均保持。439号计入恢复，297号未触发，677号在第401和402步转速超限。保留现用方案，续训待验收。

[三组同步慢放](../records/reports/rise-entry-tilt/rise.mp4) · [倾角、转速与持稳图](../records/reports/rise-entry-tilt/hold.png) · [677号关节差异](../records/reports/rise-late-rebound/README.md)

**刷新时也排列接触行，整体重复性提高，重点场景仍有波动。** [第176步刷新前后](../records/reports/rise-refresh-trace/README.md)，297号和677号先出现约束力和加速度差异，电机输出差异随后出现。[独立重放到第300步](../records/reports/rise-refresh-horizon/README.md)，转速差超过0.00002rad/s的场景由855/896降至712/896。297号和439号末步差异增大。保留现用求解方式和模型，继续按原标准评估起身。

**只在积分时排序，首拍改善在2.5秒后已很小。** [第175至300步固定动作复查](../records/reports/rise-order-horizon/README.md)中，第176步转速差超出复查阈值的场景由192例降至26例，第300步由860例降至856例。297号和439号末步转速差增加。保留原求解和权重。

**排序后起身首拍的重复性提高。** [两组均重新生成计算图的复核](../records/reports/rise-matched-graph/README.md)中，20ms时躯干角速度分量差超过0.00002rad/s的场景从206/896降至25/896。该数值只衡量两次重放之间的差异。保留已验收模型，续训待评估。

**第175步目标相同，第一次4ms物理更新后已有速度差异。** [历史六次输入核对](../records/reports/rise-restore-boundary/README.md)和[两遍逐次求解记录](../records/reports/rise-first-solver/README.md)显示，固定8例的492行约束输入可以逐项配对，行顺序及求解后力值仍有差别。

**旧补偿保留九成的候选未通过，继续使用原控制。** [标称摩擦同快照对照](../records/reports/rise-memory-pair/README.md)中，原控制甲、乙及候选分别有886、887、883例通过起身、持稳与滚翻准入，共896例。[六次原控制复查](../records/reports/rise-original-variance/README.md)发现最新一对共同遗漏的固定场景只有439号。下一步查第175至176步的求解过程。[297号和677号慢放](../records/reports/rise-memory-pair/rise.mp4) · [167号和465号慢放](../records/reports/rise-memory-pair/watch-rise.mp4)

**8ms模拟执行延迟下，九动作两遍完成883/896和876/896。** [294号起身慢放和成绩](../records/reports/route-lag-full/README.md)、[325号左转慢放](../records/reports/route-drive-tracking/turn325.mp4)与[相同场景的逐秒速度](../records/reports/route-drive-tracking/README.md)显示，前进后15秒误差较大，左右平移前5秒误差较大。

**7.4V模拟供电下的两遍九动作都达标。** [完整成绩与四画面慢放](../records/reports/route-supply-full/README.md)显示，低摩擦开发集两遍分别完成883/896和885/896。相对7.7V两遍均通过的场景，297号两遍起身受阻，325号两遍左转未完成。实机暂停。

**旧补偿保留九成通过固定历史复算。** [两种累计方式对照](../records/reports/rise-integral-memory/README.md)覆盖30条路径、755拍。按原记录复算，297号与677号在首次允许跳过等待前均低于0.12rad。动态评分见旧补偿保留九成的同快照对照。

</details>

### 七阶段进度

|阶段|状态|成果与接续点|
|---|---|---|
|1．滚翻差异定位|已复查|[77号求解边界](../records/reports/roll-boundary-77/README.md)，并追踪196号和775号的接地与支撑|
|2．滚翻重复性|两个快照入口通过|[按接稳时刻调整双髋](../records/reports/roll-stance-amplitude/README.md)，保留原有效转角、头部保护和落地要求|
|3．运动速度|配对复验通过|[前进和左右平移](../records/reports/walk-speed-retest/README.md)及[左转限幅](../records/reports/turn-left-instant/cap-decision.json)，整段另验|
|4．九动作全程|进行中|[全批双膝目标对照](../records/reports/rise-knee-batch/README.md)中，固定8例共同恢复0例。随后[左脚受力区复查](../records/reports/rise-sole-regions/README.md)显示换区与持续有力的改善方向不一致。最新[双膝反馈局部复验](../records/reports/rise-knee-feedback/README.md)仅覆盖名单内3例和名单外参照465号，共同新增0例。保留原控制与权重。|
|5．续训与独立验收|待第四阶段结果|根据可重复的速度偏差决定是否等预算续训。新方案用未参与调参的独立初态验收|
|6．电脑端迁移验证|待补验|已核对[反馈误差](../records/reports/stand-feedback-sensitivity/README.md)，已复放[原厂姿态融合](../records/reports/stand-fusion-reference/README.md)，已查[足底相对运动](../records/reports/roll-sole-motion/README.md)，已查[头部相对脚底间隙](../records/reports/stand-sole-reference/README.md)，已查单脚识别和三槽回退，已查[旧帧误确认](../records/reports/stand-repeated-frame/README.md)。已查[连续路线重新确认](../records/reports/stand-route-freshness/README.md)。[短暂离地和异常包回退](../records/reports/stand-brief-lift/README.md)已离线复核。在电脑仿真中接入只记录判定的包检查器，核对第550至600步完整反馈流、实际动作历史与模式切换。比较正常与异常的同快照结果，检查动作限速和回退后的连续响应。保留原保护，实机暂停。|
|7．现场验收|按要求暂停|保留[原厂标定、手柄、换模与回退清单](runbooks/hardware_acceptance_checklist.md)，等待明确恢复|

[原方案独立验收](../records/reports/standing-transfer-independent/README.md) · [训练记录](../records/training-current.md) · [学习手册](training/sim2real_learning_guide.md) · [开发与部署报告](reports/development_report.md)

### 本轮安排

[评分前第二次超速复查](../records/experiments/rise-early-spin/protocol.md)

[第二段转速提醒和左脚支撑复验](../records/experiments/rise-second-spin/protocol.md)

[677号交换运行顺序](../records/experiments/rise-spin-order/protocol.md)

[677号每4ms重放方案](../records/experiments/rise-spin-steps/protocol.md)

[右膝单拍复验](../records/experiments/rise-second-knee/protocol.md) · [运行进度](../records/experiments/rise-second-knee/monitor.md)

右膝对照已完成，见[按场景统计的结果](../records/reports/rise-second-knee/pairs.csv)。

[交接后100ms复查](../records/experiments/rise-first-hundred/protocol.md)

[第六阶段短暂离地核对](../records/experiments/stand-brief-lift/protocol.md) · [按反馈包恢复计时](../records/experiments/stand-brief-lift/recovery.md) · [切换时的异常包与回退](../records/experiments/stand-brief-lift/slots.md)

[连续卸载与交接保护](../records/experiments/rise-unload-duration/protocol.md)

[第349步可读反馈](../records/experiments/rise-contact-translation/feedback.md)

[固定姿态接触点复查](../records/experiments/rise-contact-translation/protocol.md) · [查询进度](../records/experiments/rise-contact-translation/monitor.md)

[固定指令重放与角动量](../records/experiments/rise-replay-momentum/protocol.md) · [运行进度](../records/experiments/rise-replay-momentum/monitor.md)

[头部受力分解](../records/experiments/rise-feedback-head/protocol.md) · [几何复查](../records/experiments/rise-feedback-head/query.md)

[双膝反馈对照](../records/experiments/rise-knee-feedback/protocol.md) · [运行进度](../records/experiments/rise-knee-feedback/monitor.md)

[全批起身配对复查](../records/experiments/rise-handoff-peers/protocol.md) · [进度](../records/experiments/rise-handoff-peers/monitor.md)

[第六阶段连续路线反馈停更复查](../records/experiments/stand-route-freshness/protocol.md)

[左脚受力区与发令前反馈](../records/experiments/rise-sole-regions/protocol.md) · [当前进度](../records/experiments/rise-sole-regions/monitor.md)

[677号左踝对照](../records/reports/rise-fixed-sole-677/README.md) · [同步慢放](../records/reports/rise-fixed-sole-677/replay.mp4) · [受力位置与支撑](../records/reports/rise-fixed-sole-677/comparison.png) · [踝轴力矩与实测角度](../records/reports/rise-fixed-sole-677/moment.png)

[第365步左踝单项对照](../records/experiments/rise-fixed-sole-677/probe.md) · [发令前共同恢复](../records/experiments/rise-fixed-sole-677/exact.md)

[677号左脚接触与固定目标回放](../records/experiments/rise-fixed-sole-677/protocol.md) · [当前进度](../records/experiments/rise-fixed-sole-677/monitor.md)

[677号右踝增量复验](../records/reports/rise-ankle-677-repeats/README.md) · [同步慢放](../records/reports/rise-ankle-677-repeats/ankle.mp4) · [载荷与转速](../records/reports/rise-ankle-677-repeats/comparison.png) · [反馈停更复查](../records/reports/stand-repeated-frame/README.md)

上次复查已结束，详见本轮左踝对照。

另用6组历史轨迹复查反馈停更，6种停更组合造成整段误确认，都来自历史倾角乙组677号第410步。识别旧帧后需要重新积累连续读数。已查[连续路线重新确认](../records/reports/stand-route-freshness/README.md)。[短暂离地和异常包回退](../records/reports/stand-brief-lift/README.md)已离线复核。在电脑仿真中接入只记录判定的包检查器，核对第550至600步完整反馈流、实际动作历史与模式切换。比较正常与异常的同快照结果，检查动作限速和回退后的连续响应。保留原保护，实机暂停。

[677号右踝跨前段复验](../records/experiments/rise-ankle-677-repeats/protocol.md)

[677号接触求解与439号力矩复查](../records/experiments/rise-head-onset-677/protocol.md)

[右踝单拍对照](../records/reports/rise-ankle-ninth/README.md) · [同步慢放](../records/reports/rise-ankle-ninth/ankle.mp4) · [转速与左脚载荷](../records/reports/rise-ankle-ninth/timing.png)

阶段顺序为先验证起身，再复验九动作全程，按结果决定续训与独立验收。电脑端迁移验证可并行，现场验收单独安排。

**惯性时序复算**　原交接时刻复现48/48。仅让重力读数晚20ms，4条提前、6条仍在等待、38条时刻相同。[复查方法](../records/experiments/stand-gravity-clock/protocol.md)

**电脑端迁移复查**　[脚底参照对照](../records/experiments/stand-sole-reference/protocol.md) · [跨场景复核](../records/experiments/stand-sole-reference/transfer.md) · [交接载荷分档复查](../records/experiments/support-delay-margin/protocol.md) · [原厂姿态融合](../records/experiments/stand-fusion-reference/protocol.md) · [交接反馈误差单项对照](../records/experiments/stand-feedback-sensitivity/protocol.md)。已分别检查合成姿态偏差、关节回包滞后及传输抖动。已复放原厂姿态融合并核对双脚载荷分档，已验证电脑端三槽重新加载。六组记录刷新前后有3拍改变双脚、转速与倾角的联合判断，5376段整段结论相同。恢复677号原控制复遍第348步和按支撑等待乙组297号第350步分歧前的状态，闭环只改变重力读数时序，检查提前交接、整段持稳和回退。现场验收继续暂停。

**反馈精度核对**　[角度精度与反馈时刻](../records/reports/stand-contact-timing/README.md)保留了783个决策时刻的原始判断及逐项对照。

1. 从第175步同一快照对全部896例复验原控制和双膝交接候选各两遍，检查按时起身、连续持稳、滚翻准入、同例保持和双口径四姿态。
2. 起身改动要求固定8例中实际触发且相对原控制两遍共同恢复至少2例。按请求和实际落地各四姿态逐项保持，核对现用路线与总通过数，再复验完整九动作。
3. 已完成[模拟供电和执行延迟预检](../records/reports/route-drive-preflight/README.md)。已核对[跌倒释放时的带载电压与延迟](../records/reports/route-drive-release/README.md)，[7.4V模拟供电整段路线](../records/experiments/route-supply-full/protocol.md)两遍完成883和885例。已完成[8ms执行延迟](../records/reports/route-lag-full/README.md)和[相同场景的起步与稳态速度比较](../records/reports/route-drive-tracking/README.md)。保留落地判据。已完成[附加20ms关节速度延迟复验](../records/reports/roll-velocity-delay/README.md)。已完成[左右侧扰、供电和摩擦](../records/reports/roll-factor-check/README.md)与[躯干附加质量](../records/reports/roll-center-mass/README.md)的短段复查。已完成[滚翻落地信号复查](../records/reports/roll-support-signals/README.md)，[脚底高度差对照](../records/reports/roll-sole-gap/README.md)仍有提前切换。已核对[原厂状态包与时间戳](../records/reports/board-support-audit/README.md)。[已验收方案标称摩擦回归](../records/reports/accepted-route-nominal/README.md)已按原规则执行两遍，左转组未达标。其他扰动仍需整段验证。实机暂停。
4. 调速候选的标称摩擦已完成[初始参数预检](../records/experiments/walk-stance-nominal/protocol.md)。低摩擦整段达到逐项保持要求后推进标称回归，再按第五阶段决定续训或独立验收。

<details>
<summary>展开近阶段起身、滚翻与站立交接的证据</summary>

**起身后转速还会再升高。** [站立交接前后对照](../records/reports/rise-entry-motion/README.md)显示，补偿减半后297号和677号从接手后第27和26拍起均连续10拍转速合格，随后又超限，最后一次分别在第409和391步。计分从第401步开始。

**465号和167号在不同阶段下调右踝目标。** [逐拍核对站立交接](../records/reports/rise-ankle-blend/README.md)覆盖24次交接。465号第14拍仍处于交接期，167号第32拍已完全由站立策略控制。两处均能用站立请求和每拍0.04rad限速解释，保留原交接时间。

**677号第360、361步仍有双脚接触。** [即时接触与脚底网格复查](../records/reports/rise-foot-return/README.md)核对了3096次单脚读数。原缓存标志有121次与即时标志不同。[465号右踝对照](../records/reports/rise-outward-turn/README.md)显示，目标上调0.20rad后仍比实测角低0.0099rad。167、465号倾角重新超过15°分别早于双脚同时离地200ms和260ms。原评分保持。

**297号最后一次转速超限比677号晚18拍。** 其中14拍来自接手较晚，另外4拍来自接手后的调整。电脑端已核对三组GPU初态和[释放时的4ms、8ms执行延迟](../records/reports/route-drive-release/README.md)。7.4V模拟供电组有831/896例在记录窗口内触及7.0V下限，整段成绩见供电测试。

[18条轨迹](../records/reports/rise-yaw-window/README.md) · [供电与延迟预检](../records/reports/route-drive-preflight/README.md) · [按时间读图](training/sim2real_learning_guide.md#站直后为什么还会扣分)

**早期腿部补偿减半只恢复了677号。** 标称摩擦下，从第175步同一快照重放，两遍原控制均有886/896例按时起身、连续持稳并获准滚翻，候选885/896。297号只在第403至409步转速超限。167号和465号原先通过，候选失稳。两种仰卧统计各少1例。保留原控制和权重。

[第一拍目标怎么算](../records/reports/rise-feedback-start/README.md) · [逐组成绩](../records/reports/rise-early-integral/README.md) · [三栏慢放](../records/reports/rise-early-integral/rise.mp4) · [自己算一次左膝目标](training/sim2real_learning_guide.md#自己算一次左膝目标)

**脚底余量已做动态验证。** 同一第175步快照，两遍原控制通过886和887例，候选通过890例，共896例。这里要求按时起身、连续持稳并获准进入滚翻。218号和316号恢复，863号仍失稳。两套四姿态通过率保持，固定8例共同恢复0例。保留原控制，续训待评估。

[起身对照结果](../records/reports/rise-nominal-resume/README.md) · [三栏慢放](../records/reports/rise-nominal-resume/rise.mp4) · [跟着316号复查](training/sim2real_learning_guide.md#从规划通过到真正站起来) · [450号双脚载荷](../records/reports/roll-transfer-450/README.md)

**右髋单项对照完成，保留原控制。** 标称摩擦首入口同快照重放，左转组准入从122、119例变为124、121例。候选乙距每组122例的要求差1例。两遍都准入的场景从868例变为866例。起身规划另作动态验证。

[右髋对照](../records/reports/roll-nominal-hip/README.md) · [四栏慢放](../records/reports/roll-nominal-hip/comparison.mp4) · [每毫秒的载荷](../records/reports/roll-nominal-load/README.md) · [跟着85号复查](training/sim2real_learning_guide.md#为什么只差1ms接地结果就会不同)

**起身规划与滚翻接地已分开核对。** 同一批7份输入，两次原规划各通过1份，增加脚底余量后通过7份。动态起身待验证。标称摩擦下，左转组4例滚翻的首次接地差异在第623至625步。现用方案、验收线和训练状态保持不变。

[起身规划与曲线](../records/reports/rise-tail-balance/README.md) · [滚翻接地图](../records/reports/roll-nominal-pair/README.md) · [自己复算](training/sim2real_learning_guide.md#如何复查脚底高度和滚翻转角)

**标称摩擦回归完成，左转组未达到全程要求。** 已验收方案在摩擦系数1.0下首遍左转组只有120例准入，按规则停在第1125步。复遍总完成876/896例，左转组完成121/128例，297号在起身阶段失分。保留现用权重和原门槛。

[标称摩擦回归](../records/reports/accepted-route-nominal/README.md) · [三栏起身慢放](../records/reports/accepted-route-nominal/rise.mp4) · [当前使用的方案](../records/reports/online-standing-transfer/README.md) · [调速候选全程结果](../records/reports/walk-stance-route/README.md) · [起身三轴复查](../records/reports/rise-trunk-axes/README.md) · [七阶段验收条件](#接下来按什么顺序做)

</details>

<details>
<summary>展开此前起身、滚翻与调速对照</summary>

**第8拍俯仰读数无法可靠预测站稳。** 在两条完整路线的43次在线接手中误报失稳16次，漏报8次。保留原控制。[三轴曲线与逐例结果](../records/reports/rise-trunk-axes/README.md)

**站立策略输入已复算。** 左膝提前回落候选的404和439号在第19至20拍，躯干角速度对目标下调的贡献最大。第21至22拍两例均转为上拍动作记忆贡献最大。[五组输入与逐拍曲线](../records/reports/rise-knee-inputs/README.md)

**左膝连续下调的起点已查到。** 404和439号候选在第24拍完全切入站立策略时，目标已经远低于限速允许的下发值。两例首次替换膝关节记忆分别在第33和32拍，影响出现在后段。[逐拍复查与曲线](../records/reports/rise-knee-history/README.md)

**左膝提前回落对照完成。** 第330步同状态起身、持稳和滚翻准入联合通过数为原控制888/896、887/896，候选885/896。404和439号均触发，固定8例共同恢复0例。沿用已验收方案。电脑端已核对原厂240字节状态包和61维策略输入，均未含直接接触标志。

[四条原控制](../records/reports/rise-pair-404/README.md) · [左膝提前回落](../records/reports/rise-knee-reversal/README.md) · [三栏慢放](../records/reports/rise-knee-reversal/handoff.mp4) · [原厂反馈](../records/reports/board-support-audit/README.md)

**颈部首拍回升对照已完成。** 第330步同状态两遍原控制均通过886/896例，候选888/896例。新增的218、404号均未触发，实际调整的223、439、531号通过情况不变。原方案继续保留。另用1778次滚翻准入检查落地信号，仅用理想姿态和角速度会提前切换39次、额外切换34次。

[接手前后关节跟踪](../records/reports/rise-tracking-pair/README.md) · [颈部首拍对照](../records/reports/rise-neck-first/README.md) · [三栏慢放](../records/reports/rise-neck-first/handoff.mp4) · [落地信号](../records/reports/roll-support-signals/README.md) · [脚底高度差](../records/reports/roll-sole-gap/README.md)

**新快照两遍原控制已经核验。** 从第330步恢复，起身、持稳和滚翻准入分别通过888/896和889/896例。只有531号结果不同。固定8例两遍都只漏439号，保留原权重，继续做轨迹复查。

[第330步同状态重放](../records/reports/rise-route-replay/README.md) · [五组同步慢放](../records/reports/rise-route-replay/handoff.mp4) · [第401步](../records/reports/rise-route-replay/step401.png)

**起身接手时刻已逐拍核对。** 439号和672号最早在第344和345步允许接手。支撑复测中672号原控制首遍先等路径进度，再等头部离地和倾角达标，第349步接手。完整调速路线两遍都漏了404号和439号，现有第330步快照的两遍原控制只共同漏了677号。保留原门槛和权重。

[头部间隙与载荷复查](../records/reports/rise-head-clearance/README.md) · [接手曲线](../records/reports/rise-head-clearance/timing.png) · [完整路线接手对照](../records/reports/rise-pair-transfer/README.md)

**已验收模型的滚翻短段扰动复核完成。** 分别测试左右侧扰、供电、摩擦和躯干附加质量。以进入滚翻的887例为分母，第815步前连续持稳100拍的场景数在附加39.89g时为870例，同快照两遍空载为867和866例。站立和右平移分组各少于空载较高值。附加质量是仿真假设，完整九动作仍按原条件验收。

[侧扰、供电与摩擦](../records/reports/roll-factor-check/README.md) · [六画面慢放](../records/reports/roll-factor-check/factors.mp4) · [躯干附加质量](../records/reports/roll-center-mass/README.md) · [46号三栏慢放](../records/reports/roll-center-mass/mass.mp4)

**起身接手时序和关节速度延迟已复查。** 439号候选第345至351步头部持续接地，第352步接手，第377步才首次改变左髋偏航目标。已验收方案的首入口闭环测试中，关节速度总延迟40ms时873例获准进入末段，原20ms两遍为867和876例。维持原方案。

[接手前逐拍复查](../records/reports/rise-before-yaw/README.md) · [关节速度延迟](../records/reports/roll-velocity-delay/README.md) · [同步慢放](../records/reports/roll-velocity-delay/delay.mp4) · [时序曲线](../records/reports/roll-velocity-delay/signals.png)

**九动作逐例核对、起身与滚翻切换对照完成。** 前进组两遍合计少完成1次，净差来自滚翻转角不足。两条路线共同进入末段的场景中，三个方向的速度误差均下降。左髋偏航调整后，起身并进入滚翻的联合通过数为887/896，原控制为889和888例。保留原方案。电脑端同一快照对照中，原落地条件比定时切换多2例在第815步前完成连续100拍持稳。

[前进组逐例核对](../records/reports/route-prefix-audit/README.md) · [站立接手曲线](../records/reports/rise-pair-transfer/README.md) · [左髋偏航对照](../records/reports/standing-left-yaw/README.md) · [左髋慢放](../records/reports/standing-left-yaw/handoff.mp4) · [切换前后支撑](../records/reports/roll-switch-support/README.md) · [落地慢放](../records/reports/roll-switch-support/support.mp4)

**第639步双髋调整复验完成，保留原方案。** 两个入口触发组的左髋转速都降低。首入口第643步接地由316和322例增加至328例，第二入口由两遍各329例变成328例。首入口全组到第700步转角达标875/889例，比原控制较高值少1例。

[滚翻转角分解](../records/reports/roll-landing-balance/README.md) · [双髋单拍对照](../records/reports/roll-hip-approach/README.md) · [同步慢放](../records/reports/roll-hip-approach/support.mp4) · [接地与转角曲线](../records/reports/roll-hip-approach/lost.png)

**第624步颈部单拍对照完成，保留原控制。** 增加0.02rad后，两个入口的前进组在第625步都多了1例接地。首入口到第670步转角达标879/889例，原控制为881和883例。第二入口达标876/888例，原控制为875和880例。两入口都没有保持原控制较高值。

[电机余量和受力](../records/reports/roll-contact-margin/README.md) · [颈部单拍对照](../records/reports/roll-neck-support-step/README.md) · [同步慢放](../records/reports/roll-neck-support-step/support.mp4) · [分组统计](../records/reports/roll-neck-support-step/summary.csv)

**起身、左转和滚翻切换复查完成。** 677号左髋在接手后第5拍已有负向偏差，第7或第9拍偏航速度绝对值超过1rad/s。325号两条路线第一秒都未抬脚，第二秒换脚表现不同。电脑端第685步同状态对照中，限制头部偏航后头部转速下降，但躯干前10拍的峰值转速中位数上升。两遍原控制和候选到第815步均持稳882/883例。保留原方案和权重。

[677号起身跟踪](../records/reports/standing-hip-tracking/README.md) · [325号左转](../records/reports/turn-left-launch/README.md) · [左转同步慢放](../records/reports/turn-left-launch/launch.mp4) · [定时退出滚翻](../records/reports/roll-timer-transfer/README.md) · [头部偏航限速](../records/reports/roll-head-slew/README.md) · [切换慢放](../records/reports/roll-head-slew/switch.mp4)

**第四阶段继续用已验收模型。** 站立接手时，验收接触标记与控制器载荷的读取时刻不同。仅调整读取时刻后，三项起身要求全部达标的计数从两遍原控制各888/896例变为889/896例，531号新增通过。请求左侧卧少1例，固定8例共同新增0例。前进组另有5条记录在滚翻转角阶段失分，均在第625步未接地。

[载荷读取时序](../records/reports/standing-support-clock/README.md) · [起身单项对照](../records/reports/standing-load-alignment/README.md) · [站立接手慢放](../records/reports/standing-load-alignment/handoff.mp4) · [滚翻转角分析](../records/reports/roll-forward-shortfall/README.md) · [94与461号同步慢放](../records/reports/roll-forward-shortfall/matched.mp4)

**站立接手对照已复算。** 从同一份第330步快照恢复，按时持稳、末段持稳和滚翻准入三项均达标的场景数为原控制890/896、890/896，候选887/896。7次修正实际只改变了左踝，右踝已经达到每拍限速。固定8例共同新增0例，保留原控制和权重。

[439号接手分析](../records/reports/rise-stance-handoff/README.md) · [双踝对照](../records/reports/standing-pitch-brake/README.md) · [三栏慢放](../records/reports/standing-pitch-brake/handoff.mp4) · [第100步存档与复读](../records/reports/standing-release-state/README.md)

**九动作整段复验已完成，保留现用权重。** 开发种子1257、摩擦系数0.8。两遍完成880/896、877/896例，前进和左右平移的整段与稳态速度误差都下降。两遍合计，前进完成249例，原方案250例。仰卧按时持稳按请求姿态为438/448，原方案440/448。按实际落地姿态为1060/1070，原方案1063/1072。439号的起身接手已按四条轨迹对齐。

[整段报告与速度曲线](../records/reports/walk-stance-route/README.md) · [439号慢放](../records/reports/walk-stance-route/rise-439.mp4)

</details>

|先分清三件事|已有证据|接下来怎样用|
|---|---|---|
|已验收的原方案|摩擦系数0.8、7.7V。开发种子1257两遍完整通过865/896、876/896，独立种子2247通过869/896。|保留[原方案及模型](../artifacts/delivery/low-friction-simulation.json)，按[独立成绩](../records/reports/standing-transfer-independent/README.md)复查。|
|早期调速方案|前进与左右平移单项对照均减小速度误差。合并后首遍完成870/896，复遍在22.5秒时左转组只有121/128获准进入末段。|当时尚未发出左转指令，不能据此判断左转模型的效果。[调速复验](../records/reports/walk-speed-route/README.md)|
|已结束的接触行排序对照|77号首次速度差从第1ms延至第21ms。排序甲前进组准入120/128，排序乙因196号在第697步触发保护而停止。|排序设置只用于定位问题。沿用原控制，保留[中断证据](../records/reports/roll-solver-77/README.md)。|

## 这次滚翻复验得到了什么

**两组快照通过。** [按接稳时刻调整双髋](../records/reports/roll-stance-amplitude/README.md)后，首入口两遍合计准入1766例，16例只有一遍准入。第二入口合计1759例，21例只有一遍准入。保留已验收方案，两入口末段速度复验已完成。

|复查问题|证据与决定|
|---|---|
|初始差异会传到哪里|[求解边界](../records/reports/roll-boundary-77/README.md)定位77号第20至21ms的分歧。[双踝](../records/experiments/roll-ankle-support/protocol.md)与[头部](../records/reports/roll-head-load/README.md)对照均未通过双入口验收。|
|为什么延后动作也不够|[执行器响应](../records/experiments/roll-pitch-response/protocol.md)显示早期电压饱和。[延后触发](../records/reports/roll-pitch-window/README.md)后，[206号和236号](../records/reports/roll-angle-reserve/README.md)仍会在短暂卸力时损失有效转角。|
|什么时候该用较小幅度|[按接地触发](../records/reports/roll-stance-event/README.md)使196号两遍都接稳。[统一加大幅度](../records/reports/roll-hip-amplitude/README.md)时628号触发保护。第650步后才接稳的场景恢复到0.15rad，较早接稳的保持0.30rad。[同步慢放](../records/reports/roll-stance-amplitude/landing.mp4)|

## 接下来按什么顺序做

### 1．先查两处差异

已完成[逐毫秒复查](../records/reports/roll-boundary-77/README.md)。196号历史中断在本轮未复现，原因仍需同条件核对。以下是复查方法。

从种子1257的同一份第600步快照开始，核对快照摘要，保留896个初态和原分组。先看[77号慢放](../records/reports/roll-solver-77/solver.mp4)与[196号关键帧](../records/reports/roll-solver-77/guard-196.png)。优先复用已保存的数据，只补录缺失信号。

- **77号看第20至21ms。** 分开记录第601步末、接触刷新后、第602步首次求解前后。对齐关节目标、电机输入、速度、求解初始加速度、接触行和约束力。比较两遍原控制与历史排序设置，定位首次分歧在哪个操作前后。再跟踪到第624至646步，量出未接地时少计的转角。以775号复查相同现象。
- **196号看承重怎样中断。** 对齐本轮排序甲、乙及原控制，先看第624至646步的支撑转角，再查第667至677步的双脚载荷、头高与躯干转速。重点查第674步左脚先离地、第677步双脚均离地之前的信号。第697步保护记录和上次第700步中断记录分别保存。
- **交付物。** 一份按毫秒对齐的差异表、一段标注接地与角度的同步慢放、一条可用单项对照验证的假设。分开写清单例现象、全组影响和仍需补录的信号。

### 2．验证滚翻重复性

只改第一阶段证据支持的一项。固定策略、初态、时钟和评分，原控制与候选各跑两遍。记录每个场景是否真正受影响，逐例核对两遍都通过、仅一遍通过和两遍都未通过的编号。首个入口达标后，在第二份第600步快照上按同样规则复核。

|检查项|原验收条件|
|---|---|
|每次滚翻|原接触与转向条件，有效支撑转角≥330°，落地连续持稳100拍即2秒，保留5mm头部保护。|
|每遍准入|滚翻落地≥812/896。末段七组分别≥122/128。保护中止的该遍保留断点，未测项留空。|
|两遍重复性|同一入口的候选两遍准入总数≥1755且不低于同期原控制。两遍结果不同的场景≤25例且不多于同期原控制。|

[既定重复性协议](../records/experiments/roll-solver-77/protocol.md) · [逐组准入示例](../records/reports/roll-solver-77/summary.csv)。准入只代表可以开始末段，完整通过还要执行后续20秒指令。

### 3．复验前进和左右平移

**前进和左右平移单项通过，左转限幅已通过两个配对入口的末段复验。** 合并调整后，首入口完成881/896例，第二入口完成876/896例。三个方向的20秒整段和后15秒逐秒速度平均绝对误差都低于各自两遍原控制。首入口左转完成124例，原控制两遍分别为124和125例。按逐组较高值验收，325号已完成单项复查。 [配对复验报告](../records/reports/walk-speed-retest/README.md) · [同步慢放](../records/reports/walk-speed-retest/comparison.mp4)

[两入口速度复验](../records/reports/walk-speed-retest/README.md)共10组。首入口325号左转失分，[等待25拍](../records/experiments/turn-left-325/protocol.md)时325号自行起步。[缩短等待时间](../records/experiments/turn-left-instant/protocol.md)后两入口均通过，完整路线结果见下一节。

已冻结[两个入口的配对方案](../records/experiments/walk-speed-retest/protocol.md)，从第1125步接续。

在两个已通过的入口分别复查前进、左右平移，再验收组合。外部目标为前进0.15m/s、左右平移幅值0.08m/s。此前的0.135和0.28是待验的策略内部输入。按方向分别比较起步、第5秒过渡、后15秒稳态和整段20秒。每个方向的稳态与整段逐秒平均绝对误差都要低于同入口两遍原控制，七组完成数逐项保持。[速度曲线与对照](../records/reports/walk-speed-tracking/README.md)

### 4．从跌倒开始验收九动作

[带落地调整的完整路线复验](../records/experiments/walk-stance-route/protocol.md)

用开发种子1257在线跑两遍完整42.5秒路线。每例完成起身、前滚翻、再站稳，最后执行一条预分配指令。整批覆盖站立、前进、后退、左转、右转、左平移、右平移。分别记录起身、滚翻、指令准入和最终完成数。

- 四种跌倒姿态为俯卧、仰卧、左侧卧、右侧卧。按请求姿态和实际落地姿态分别统计，每项按时起身持稳率≥95%且逐项保持。
- 每遍执行原滚翻条件，七组各完成≥122/128，整段完成≥852/896，原功能评分全部通过。另用两遍合计逐组对照已验收开发路线，保持滚翻数和各组完成数。单列标称摩擦系数1.0的回归，和低摩擦结果分开。
- [完整路线验收协议](../records/experiments/walk-speed-route/protocol.md) · [已验收的两遍开发结果](../records/reports/online-standing-transfer/README.md)

### 5．决定是否续训，再独立验收

|出现的情况|下一步|
|---|---|
|重复性或九动作仍有缺口|按首次失分阶段补证，保留已验收方案。|
|通过率保持，控制调整已达到速度目标|冻结权重、路由与评分，直接进入独立验收。|
|通过率保持，多个入口仍有可复现且可学习的偏差|确认候选改动实际进入训练样本。锁定同一父权重、价值网络、优化器、种子与预算，做原设置和单项修改的短训练。用多个训练种子复核收益，再完整执行相关回归。|
|准备采用新方案|选此前未用于调参或验收的新独立种子，冻结后一次评估。2247保留为原方案证据。独立通过后更新交付清单与回退点。|

176和677号已经在同一次起身对照中共同恢复，后续配对学习保留了父权重。仅在重新修改起身时复用固定8例，要求相对现用路线及两遍原控制共同新增至少2例、确认改动触发且四姿态双口径逐项保持。[训练总计划](training/full_training_plan.md)

### 6．准备从仿真迁移到实机

已在电脑端完成[9份模型装载、三槽回退和滚翻输入核验](../records/reports/offline-slot-rehearsal/README.md)。已按关节速度延迟一拍复算，并核对进入滚翻时的滤波切换。已比较转入站立的时刻。仅看机身姿态和转速会在[226条记录](../records/reports/roll-contact-proxy/README.md)中提前触发，后续验证独立支撑信号与扰动下的闭环表现。

电脑端先核对原厂和自训练权重来源、导出输出、默认姿态、归一化、14个策略关节的顺序与方向。比对PyTorch和ONNX推理，并用原厂运行时的61维观测复验动作与切换。逐项列出依赖仿真接触力、绝对高度等信息的逻辑，验证板端可用的替代信号或单模型方案。按摩擦、供电、延迟、侧扰和新增载荷分别回归，说明每项适用范围。[自训练策略换模与回退](runbooks/xgo_duck_self_trained_policy_replacement.md)

### 7．现场验收与扩展

实机分支等待明确恢复。现场工作从已安装的官方应用接续，电脑端仿真可独立推进。

1. **官方套机。** 先复查IMU初始化与15台舵机通信，连续30秒有有效读数。逐台核对安装位、中位与零点，完成IMU标定和重启读回。
2. **原厂动作与遥控。** 默认站姿稳定10秒，六个运动方向各完成3次短输入与回中。验证飞智黑武士4Pro的三轴、卸力、断联和重新启用。备份原厂配置并验证回退。
3. **自训练策略。** 每次只替换一个已通过电脑端验证的动作槽，按卸力推理、台架、地面依次记录，与原厂在同条件下对照。将实测偏差带回仿真，再评估后续动作。
4. **可选扩展。** 驱动扩展板另行确认工艺、物料与首件验收。若改变舵机编号，单独核对读回、下发与标定映射。复杂地形与感知扩展排在基础闭环之后。

[现场验收表](runbooks/hardware_acceptance_checklist.md) · [首次部署与飞智黑武士4Pro](runbooks/xgo_duck_first_deployment_and_vader4pro.md) · [扩展板制作规划](runbooks/xgo_duck_v1_1_board_fabrication.md)

## 每个阶段都要保留什么

- **启动前**，写明运行编号、唯一改动、原因、父权重、预算、门槛与观察入口。训练前先在VS Code验证日志、曲线和录像持续更新。按有效吞吐与显存余量选择并行数，比较相同预算下的耗时。
- **运行中**，保存逐次指标、检查点、命令与退出状态。训练约每180秒录制一次完整动作，异常保存现场，原片与状态重放分开标注。
- **结束后**，写清改了什么、实际触发范围、效果和采用决定。同步[训练记录](../records/training-current.md)、[开发与部署报告](reports/development_report.md)与[学习手册](training/sim2real_learning_guide.md)，配曲线、关键帧、慢放、复查命令与预期输出。完整轨迹留本机，阶段交付只发布关键文件至GitHub的main分支，独立回读提交和文件哈希。

## 已完成阶段与历史证据

<details>
<summary>查看滚翻、调速和起身对照的详细结果</summary>

## 77号首拍求解复验

**77号首拍差异来自接触求解，保留原控制。** 两遍原控制第1ms的接触约束行顺序与躯干角速度已经不同。只固定接触行顺序后，77号的速度差推迟到第21ms。排序甲前进组准入120/128，排序乙因196号在第697步触发头部保护而中止。滚翻重复性尚未达标，调速复验、续训和实机操作暂停。[77号求解记录与慢放](../records/reports/roll-solver-77/README.md)·[阶段目标与验收条件](../records/experiments/roll-solver-77/protocol.md)

## 196号滚翻落地复验

**196号补录和右踝对照已完成，沿用原方案。** 上次第663步出现回转，第667步开始连续4拍超过1rad/s，双脚仍接地。本轮五次仿真均取得196号准入。只限制右踝目标后，两遍全组准入合计由1755变为1748，准入不一致的场景由25例增至34例，差异已在限幅前出现。滚翻重复性条件尚未满足，速度复验、续训与实机操作暂停。[轨迹与同步慢放](../records/reports/roll-landing-196/README.md)·[复验方案](../records/experiments/roll-landing-196/protocol.md)

77号两次均未触发限幅。第601步末关节目标相同，躯干角速度已不同，第624步头部接地首次不同。[第601至659步对照](../records/reports/roll-landing-196/early-77.csv)供复查。本段指上次未触发限幅的两条历史轨迹。

## 滚翻接地与调速复验

**保留已验收的原方案。** 从同一第600步快照重放，原控制两遍准入876、878例。只将第622至629步头部俯仰目标降低0.002rad，首遍准入867例，复遍196号在第700步触发5mm头部保护。775号短暂卸载的时机依旧影响有效转角。暂不重验调速方案或续训，实机暂停。[分组结果与同步慢放](../records/reports/roll-contact-775/README.md)·[验收条件](../records/experiments/roll-contact-775/protocol.md)

## 速度跟踪任务

**调速方案完成复核，沿用原方案。** 前进内部终值0.135和平移幅值0.28分别在两个入口降低速度误差并保持七组完成数。合并后首遍完成870/896。复遍左转组仅121/128获准开始，少1例，在22.5秒结束。滚翻时未接地的采样点影响有效转角。保留已验收的模型和控制参数，未续训，未使用新独立种子，实机暂停。[同状态对照和同步回放](../records/reports/walk-speed-tracking/README.md)·[完整路线复核和775号接地分析](../records/reports/walk-speed-route/README.md)

**原方案已通过电脑端九动作仿真验收。** 摩擦系数0.8，开发种子1257两遍分别完成865/896和876/896。冻结模型和控制后，独立种子2247完成869/896，七组均达标。每例42.5秒，末段执行预分配的一条指令。[独立验收、录像与复算](../records/reports/standing-transfer-independent/README.md)·[模型、恢复点与控制索引](../artifacts/delivery/low-friction-simulation.json)

## 已验收成果

每行对应各自的模型、种子和评分条件。表中分数表示通过场景数除以测试场景数。

|项目|已核实的结果|证据|
|---|---|---|
|站立、前进、后退、左转、右转、左平移、右平移|独立种子2153，按指令选择策略并使用陀螺仪反馈，每项32/32|[行走模型与指令分配](../artifacts/delivery/walking-simulation.json)|
|跌倒后起身|按姿态选择策略，独立测试中2983/3072按时起身并站稳|[起身模型与姿态分配](../artifacts/delivery/getup-simulation.json)|
|前滚翻|原厂模型在留出种子2026下通过117/128|[前滚翻独立评分](../records/reports/roll-endpoint-confirmation/analysis.json)|
|标称连续路线|摩擦系数1.0，独立种子2256，872/896完成42.5秒，七组均达标|[模型和控制参数](../artifacts/delivery/nominal-continuous-simulation.json)|
|低摩擦连续路线|独立种子2247，888例进入滚翻，869例通过落地并完成整段，各组124或125/128。|[开发两遍](../records/reports/online-standing-transfer/README.md)·[独立评分](../records/reports/standing-transfer-independent/commands.csv)|
|模型交付|此前九动作审计核对456份证据和20份交付文件的SHA-256，全部匹配。交付文件含12份ONNX推理模型和8份训练恢复点|[关键权重与迭代](../artifacts/delivery/key_model_iterations.md)·[九动作证据](../records/reports/full-motion-training-plan/evidence-audit.json)|

**初学者容易混淆的两项成绩。** 上表的七指令使用已验收的策略组合。学习手册中0.20m/s的短训练练习用了另一套权重，6个初态只有1个确认连续换脚。针对1003初态0的左髋短脉冲试验已经结束。[六初态对照](../records/reports/walk-left-clear/README.md)·[同一快照慢放](../records/reports/walk-pitch-fork/README.md)

## 关键改动与历史对照

### 哪一项改动通过了起身验收

开发种子1257，摩擦系数0.8。每组896例。先在各次实验内找出同时超过现用路线和两遍原控制的固定场景，再核对实际电机目标。每次候选单独计数，固定8例共同新增至少2例，且按时起身率按两种姿态口径都达到95%并逐项保持才可续训。

|唯一改动|两遍原控制完整通过数|候选完整通过数|候选固定8例通过|共同新增|
|---|---:|---:|---:|---|
|[站立交接上限改为19°](../records/reports/getup-standing-early-blend/README.md)|891、891|893|6/8|223号|
|[单拍修正双膝历史](../records/reports/getup-standing-knee-history/README.md)|891、891|891|4/8|0例|
|[延长双膝修正](../records/reports/getup-standing-knee-carry/README.md)|890、890|890|5/8|0例|
|[在双脚承重且关节减速后提前结束第二段等待](../records/reports/getup-second-dwell/README.md)|891、892|894|7/8|176、677号|

最后一组使用单拍修正作为原控制。正式持稳窗口始终为第401至550步。176和677号各缩短440ms等待，分别从第390和393步持续站稳到第550步。四次实验均使用固定权重。随后用独立的6个训练入口做了等预算学习。[续训方案与观察方法](../records/experiments/getup-second-dwell-training/protocol.md)

### 之前的复遍为什么停在22.5秒

两遍各有873例完成滚翻落地。首遍七组均达到每组122/128且整段达到852/896。复遍左转组有4例未进入滚翻，另有3例进入滚翻后未取得行走准入，余下121例。此时尚未发出左转指令。先检查起身交接和滚翻落地。[按组失分](../records/reports/online-second-dwell-route/admission-losses.csv)·[此前两遍均停在22.5秒的记录](../records/reports/online-route-with-entry-receipts/README.md)

## 电脑端阶段验收

1. **滚翻快照复验已完成。** 第600步至第1125步，取消颈部偏移后866/896例获准接续。后退和左转各121/128，分别差1例。[对照与慢放](../records/reports/roll-midturn-neck-ablation-resume/README.md)
2. **起身准入已通过。** 第317步同一快照、两遍原控制与一组单项改动，固定8例共同新增176和677号，四姿态双口径均保持。
3. **配对学习已完成。** 每组18432条训练样本，各更新一次。三个种子均未同时改善超速和持稳。完整路线使用原有权重。[训练对照与慢放](../records/reports/getup-second-dwell-training/README.md)
4. **低摩擦整段验收通过。** 原保护、四姿态、有效支撑转角≥330°、落地持稳2秒、滚翻落地≥812/896、七指令各≥122/128、整段≥852/896。独立验收中实际右侧卧起身133/138为两种口径最低值。[分姿态结果](../records/reports/standing-transfer-independent/postures.csv)
5. **模型与恢复点已核验。** 本次低摩擦配置按文件去重，共2份官方模型、7份自训练模型、7份训练恢复点。已核对导出动作、关节顺序和路由。[模型核验](../records/reports/standing-transfer-independent/model-review.json)·[完整训练计划](training/full_training_plan.md)·[学习手册](training/sim2real_learning_guide.md)·[开发与部署报告](reports/development_report.md)

## 实机与硬件历史记录

2026年11月22日的现场记录显示，原厂应用重启后自启，15台舵机在线且卸力，当时IMU初始化反复失败。实机后续依次核对传感器、机械中位与零点、标定、站姿、走停、飞智黑武士4Pro和自训练模型回退。驱动扩展板已完成制作规划，待板厂确认工艺与物料。以上均待另行恢复现场工作。[现场记录](../records/hardware/2026-11-22/README.md)·[实机验收表](runbooks/hardware_acceptance_checklist.md)·[扩展板制作规划](runbooks/xgo_duck_v1_1_board_fabrication.md)

[截至12月7日的阶段目标原文](current_goal_history_20261207.md)·[更早的目标记录](current_goal_history.md)·[训练过程记录](../records/training-current.md)

</details>
