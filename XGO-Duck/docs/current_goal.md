# XGO-Duck当前进度与目标

**低摩擦路线首遍通过，复遍左转组准入差1例。** [第330步颈部回升时机对照](../records/reports/standing-transfer-repeatability/README.md)已完成。316号延后4拍后站稳3500ms。677号延后2拍后，第401步双脚仍接触，但机身角速度已达2.94rad/s。三组固定8例均通过7例，保持现有权重。[偏航与接触复查](../records/reports/standing-yaw-onset/README.md)显示，677号持续快速偏航比持续失去双脚接触早380ms。下一项只检查右髋偏航目标追赶过快的影响，复核316、223号能否保持、677号能否恢复，并分开观察672号的俯仰变化。保留开发种子1257的双遍要求。预留种子2247和实机暂停。[连续路线成绩与录像](../records/reports/online-second-dwell-route/README.md)·[配对训练](../records/reports/getup-second-dwell-training/README.md)

## 先看已经做到了什么

每行对应各自的模型、种子和评分条件。表中分数表示通过场景数除以测试场景数。

|项目|已核实的结果|证据|
|---|---|---|
|站立、前进、后退、左转、右转、左平移、右平移|独立种子2153，按指令选择策略并使用陀螺仪反馈，每项32/32|[行走模型与指令分配](../artifacts/delivery/walking-simulation.json)|
|跌倒后起身|按姿态选择策略，独立测试中2983/3072按时起身并站稳|[起身模型与姿态分配](../artifacts/delivery/getup-simulation.json)|
|前滚翻|原厂模型在留出种子2026下通过117/128|[前滚翻独立评分](../records/reports/roll-endpoint-confirmation/analysis.json)|
|标称连续路线|摩擦系数1.0，独立种子2256，872/896完成42.5秒，七组均达标|[模型和控制参数](../artifacts/delivery/nominal-continuous-simulation.json)|
|低摩擦连续路线|摩擦系数0.8，开发种子1257，首遍42.5秒通过873/896，复遍22.5秒左转组准入121/128|[连续路线评估](../records/reports/online-second-dwell-route/README.md)|
|模型交付|本次核对456份证据和20份交付文件的SHA-256，全部匹配。交付文件含12份ONNX推理模型和8份训练恢复点|[关键权重与迭代](../artifacts/delivery/key_model_iterations.md)·[九动作证据](../records/reports/full-motion-training-plan/evidence-audit.json)|

**初学者容易混淆的两项成绩。** 上表的七指令使用已验收的策略组合。学习手册中0.20m/s的短训练练习用了另一套权重，6个初态只有1个确认连续换脚。针对1003初态0的左髋短脉冲试验已经结束。[六初态对照](../records/reports/walk-left-clear/README.md)·[同一快照慢放](../records/reports/walk-pitch-fork/README.md)

## 还差什么

### 哪一项改动通过了起身验收

开发种子1257，摩擦系数0.8。每组896例。先在各次实验内找出同时超过现用路线和两遍原控制的固定场景，再核对实际电机目标。每次候选单独计数，固定8例共同新增至少2例，且按时起身率按两种姿态口径都达到95%并逐项保持才可续训。

|唯一改动|两遍原控制完整通过数|候选完整通过数|候选固定8例通过|共同新增|
|---|---:|---:|---:|---|
|[站立交接上限改为19°](../records/reports/getup-standing-early-blend/README.md)|891、891|893|6/8|223号|
|[单拍修正双膝历史](../records/reports/getup-standing-knee-history/README.md)|891、891|891|4/8|0例|
|[延长双膝修正](../records/reports/getup-standing-knee-carry/README.md)|890、890|890|5/8|0例|
|[在双脚承重且关节减速后提前结束第二段等待](../records/reports/getup-second-dwell/README.md)|891、892|894|7/8|176、677号|

最后一组使用单拍修正作为原控制。正式持稳窗口始终为第401至550步。176和677号各缩短440ms等待，分别从第390和393步持续站稳到第550步。四次实验均使用固定权重。随后用独立的6个训练入口做了等预算学习。[续训方案与观察方法](../records/experiments/getup-second-dwell-training/protocol.md)

### 为什么复遍停在22.5秒

两遍各有873例完成滚翻落地。首遍七组均达到每组122/128且整段达到852/896。复遍左转组有4例未进入滚翻，另有3例进入滚翻后未取得行走准入，余下121例。此时尚未发出左转指令。先检查起身交接和滚翻落地。[按组失分](../records/reports/online-second-dwell-route/admission-losses.csv)·[此前两遍均停在22.5秒的记录](../records/reports/online-route-with-entry-receipts/README.md)

## 当前执行顺序

1. **滚翻快照复验已完成。** 第600步至第1125步，取消颈部偏移后866/896例获准接续。后退和左转各121/128，分别差1例。[对照与慢放](../records/reports/roll-midturn-neck-ablation-resume/README.md)
2. **起身准入已通过。** 第317步同一快照、两遍原控制与一组单项改动，固定8例共同新增176和677号，四姿态双口径均保持。
3. **配对学习已完成。** 每组18432条训练样本，各更新一次。三个种子均未同时改善超速和持稳。完整路线使用原有权重。[训练对照与慢放](../records/reports/getup-second-dwell-training/README.md)
4. **完成低摩擦整段验收。** 核查高速偏航和持续失去双脚接触的先后顺序，再按共同证据选择一项控制改动，做两遍原控制与一组候选。通过后在开发种子1257从跌倒释放开始复验两遍。每遍均须满足原保护和四姿态要求、有效支撑转角≥330°、落地持稳2秒、滚翻落地≥812/896、七指令各≥122/128、42.5秒整段≥852/896。两遍均达标后，再使用预留种子2247独立验收。
5. **整理最终交付。** 核对原厂和自训练模型、训练恢复点、导出结果、关节顺序、动作路由和对应录像。按运行编号把修改与结果写入报告和学习手册，发布关键材料后核验远端文件。[完整训练计划](training/full_training_plan.md)·[学习手册](training/sim2real_learning_guide.md)·[开发与部署报告](reports/development_report.md)

## 实机与硬件

2026年11月22日的现场记录显示，原厂应用重启后自启，15台舵机在线且卸力，当时IMU初始化反复失败。实机后续依次核对传感器、机械中位与零点、标定、站姿、走停、飞智黑武士4Pro和自训练模型回退。驱动扩展板已完成制作规划，待板厂确认工艺与物料。以上均待另行恢复现场工作。[现场记录](../records/hardware/2026-11-22/README.md)·[实机验收表](runbooks/hardware_acceptance_checklist.md)·[扩展板制作规划](runbooks/xgo_duck_v1_1_board_fabrication.md)

[截至12月7日的阶段目标原文](current_goal_history_20261207.md)·[更早的目标记录](current_goal_history.md)·[训练过程记录](../records/training-current.md)
