# XGO-Duck当前进度与目标

**2026年12月13日恢复电脑端全局任务。** 已完成第600步快照滚翻复验，当前复查176和677。权重更新须通过下述起身条件。实机暂停。[滚翻复验](../records/reports/roll-midturn-neck-ablation-resume/README.md)·[起身对照与日志查看方法](../records/experiments/getup-standing-early-blend/protocol.md) 九类动作已有单项评分，标称摩擦下的连续路线已通过。剩余主线是让机器人在低摩擦地面上从跌倒恢复，完成前滚翻，站稳后接上七种指令，并在重复测试中达标。

## 先看已经做到了什么

每行对应各自的模型、种子和评分条件。表中分数表示通过场景数除以测试场景数。

|项目|已核实的结果|证据|
|---|---|---|
|站立、前进、后退、左转、右转、左平移、右平移|独立种子2153，按指令选择策略并使用陀螺仪反馈，每项32/32|[行走模型与指令分配](../artifacts/delivery/walking-simulation.json)|
|跌倒后起身|按姿态选择策略，独立测试中2983/3072按时起身并站稳|[起身模型与姿态分配](../artifacts/delivery/getup-simulation.json)|
|前滚翻|原厂模型在留出种子2026下通过117/128|[前滚翻独立评分](../records/reports/roll-endpoint-confirmation/analysis.json)|
|标称连续路线|摩擦系数1.0，独立种子2256，872/896完成42.5秒，七组均达标|[模型和控制参数](../artifacts/delivery/nominal-continuous-simulation.json)|
|低摩擦连续路线|摩擦系数0.8，开发种子1257，两遍在线评估都在22.5秒结束，后续20秒待验证|[两遍在线评估](../records/reports/online-route-with-entry-receipts/README.md)|
|模型交付|本次核对456份证据和20份交付文件的SHA-256，全部匹配。交付文件含12份ONNX推理模型和8份训练恢复点|[关键权重与迭代](../artifacts/delivery/key_model_iterations.md)·[九动作证据](../records/reports/full-motion-training-plan/evidence-audit.json)|

**初学者容易混淆的两项成绩。** 上表的七指令使用已验收的策略组合。学习手册中0.20m/s的短训练练习用了另一套权重，6个初态只有1个确认连续换脚。针对1003初态0的左髋短脉冲试验已经结束。[六初态对照](../records/reports/walk-left-clear/README.md)·[同一快照慢放](../records/reports/walk-pitch-fork/README.md)

## 还差什么

### 起身为什么还不能续训

固定8例来自多次起身失分的场景。共同新增指候选通过、现用路线和两遍原控制均未通过，且电机实际收到了修改指令的场景。每个候选单独计数。

|开发种子1257，右髋位置补偿实验|完成起身并进入滚翻|固定8例通过编号|
|---|---:|---|
|现用路线|886/896|152、297、439|
|加入俯仰转速阻尼的两遍原控制|每遍892/896|152、223、297、404、428、439|
|在阻尼上增加位置补偿|892/896|152、223、297、404、428、439|

两遍原控制已经通过223、404、428号，因此位置补偿共同新增**0例，要求至少2例**。按请求姿态和实际落地姿态分别统计，四种姿态的通过率均达到95%且保持。另一次单独测试俯仰转速阻尼时共同新增1例，两个实验分开评分。[位置补偿逐场评分和慢放](../records/reports/getup-standing-foot-bearing/README.md)·[转速阻尼对照](../records/reports/getup-supported-pitch-damping/README.md)

优先复查176和677号。176号第401步已因转速失分，右髋直到第489步才收到位置补偿。677号第393步收到补偿，但接触状态从第372步就与两遍原控制不同。下一次应从首次分歧前复验，先核实原控制能否重复，再选两例都能及时触发的一项改动。[指令与接触时刻](../records/reports/getup-standing-foot-bearing/intervention-timing.csv)·[末段站稳条件](../records/reports/getup-standing-foot-bearing/terminal-components.csv)

### 为什么完整路线停在22.5秒

两遍在线评估中，滚翻落地分别通过862/896和864/896。预分配到左转的场景只有120/128和121/128完成前置动作，分别差2例和1例。机器人此时尚未收到左转指令。需要先定位起身或滚翻阶段丢掉的场景，再评估转向速度。[七组准入明细](../records/reports/online-route-with-entry-receipts/commands.csv)

## 当前执行顺序

1. **滚翻快照复验已完成。** 第600步至第1125步，取消颈部偏移后866/896例获准接续。后退和左转各121/128，分别差1例。[对照与慢放](../records/reports/roll-midturn-neck-ablation-resume/README.md)
2. **复核起身。** 从同一状态跑两遍原控制和一组单项改动。固定8例共同新增至少2例，俯卧、仰卧、左侧卧、右侧卧在两种统计口径下均≥95%且逐项保持，才进入起身续训。
3. **验证学习收益。** 先确认训练样本确实触发修改，再从相同权重、价值网络和优化器状态开展等预算对照。用三个训练种子复核收益，记录实际下发指令、逐场结果、曲线和慢放。
4. **完成低摩擦整段验收。** 开发种子1257从跌倒释放开始重跑两遍。每遍均须满足原保护和四姿态要求、有效支撑转角≥330°、落地持稳2秒、滚翻落地≥812/896、七指令各≥122/128、42.5秒整段≥852/896。两遍均达标后，再使用预留种子2247独立验收。
5. **整理最终交付。** 核对原厂和自训练模型、训练恢复点、导出结果、关节顺序、动作路由和对应录像。按运行编号把修改与结果写入报告和学习手册，发布关键材料后核验远端文件。[完整训练计划](training/full_training_plan.md)·[学习手册](training/sim2real_learning_guide.md)·[开发与部署报告](reports/development_report.md)

## 实机与硬件

2026年11月22日的现场记录显示，原厂应用重启后自启，15台舵机在线且卸力，当时IMU初始化反复失败。实机后续依次核对传感器、机械中位与零点、标定、站姿、走停、飞智黑武士4Pro和自训练模型回退。驱动扩展板已完成制作规划，待板厂确认工艺与物料。以上均待另行恢复现场工作。[现场记录](../records/hardware/2026-11-22/README.md)·[实机验收表](runbooks/hardware_acceptance_checklist.md)·[扩展板制作规划](runbooks/xgo_duck_v1_1_board_fabrication.md)

[截至12月7日的阶段目标原文](current_goal_history_20261207.md)·[更早的目标记录](current_goal_history.md)·[训练过程记录](../records/training-current.md)
