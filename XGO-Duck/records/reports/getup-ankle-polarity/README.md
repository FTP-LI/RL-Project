# 双踝修正方向的同状态对照

上一轮的双踝修正确实送达，223与428在第414拍的前向速度却分别比两遍原控制至少高0.021和0.013米/秒。此次两遍原控制沿用上一轮的修正方向；候选只反转符号。三组从第400拍的同一快照出发，使用同一条抬头路径、相同的触发条件、同一个0.12弧度修正上限。[上一轮的实测差值](../getup-forward-support/paired-early-response.csv)

## 自己怎么判断方向有没有改对

1. 先读上一轮的差值表，筛选world为223、control为414。min_forward_speed_change_m_s为正，说明这一拍候选比两遍原路径都更快向前运动。
2. 新对照分开核实三件事：执行器是否收到了相反方向的目标，实际踝角和质心速度是否随之改变，最后能否连续站稳并接上滚翻。控制步长20毫秒，可用步号差换算时间。
3. 在VS Code打开`records/experiments/getup-ankle-polarity/run.log`。same-sign-first和same-sign-repeat是两遍原方向，opposite-sign是反向组。保留开发种子1257；四姿态通过率和固定8例共同新增门槛沿用原计划。
