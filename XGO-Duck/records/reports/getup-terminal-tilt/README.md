# 起身末段的躯干倾角

在[支撑踝反馈复验](../getup-planted-ankle-feedback/README.md)中，223和428到最后仍有约17度倾角，验收上限为15度。这次保留规划高度和脚掌姿态，单独检查收紧末段倾角目标，能否让实际躯干更接近直立。

|场景|原上限规划终点|8度上限规划终点|两组规划高度|
|---|---:|---:|---:|
|223|13.50度|8.01度|约121.6毫米|
|428|13.50度|8.00度|约121.8毫米|

上表来自上一轮两例的几何复算，两种姿态都通过脚底静力平衡检查。[逐路点计算结果](planned-poses.csv)

本轮动力学对照从[跨进程验证过的第175拍存档](../getup-disk-fork/README.md)开始。现用控制、两遍原上限和一组8度上限分别运行。限时起身使用存档来源在第1至175拍的实际轨迹以及同一次释放的姿态标签，第176拍起使用各组真实仿真结果。记录的判定条件是固定8例共同新增至少2例，同时保持请求姿态和实际落地姿态的四组限时起身通过率。

**观察进度。** 在本机VS Code打开`records/experiments/getup-terminal-tilt/run.log`。日志中的selected-first是现用控制，original-tilt-first和original-tilt-repeat是两遍原上限，eight-degree-terminal-tilt是候选。仓库中的几何复算表可先用Excel打开，筛选同一world、offset等于last，比较height_mm和tilt_deg。