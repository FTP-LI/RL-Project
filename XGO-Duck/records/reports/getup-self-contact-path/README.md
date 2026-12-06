# 双脚何时能独立支撑

场景223和428有一个共同现象：修正头部与躯干相互穿入后，按规划的末姿态，双脚可以承担全重；但从起点到末姿态，中间有一段即使把靠近地面的头部也算进去，仍找不到静止平衡解。这解释了为什么只看规划的最后一帧，会高估这条起身路径。

|修正后的规划路径|起点所需的最小头部支撑力，占体重|找不到静止平衡解的偏移拍|双脚首次能独立静止支撑|末姿态最小峰值力矩，占额定值|
|---|---:|---:|---:|---:|
|223|12.6%|34–73|74|13.6%|
|428|15.6%|22–71|72|15.2%|

**自己复查428。** 在VS Code打开[逐拍静力计算](foot-only-static-balance.csv)，查找`428,self-contact-aware,22,`。偏移拍从规划起点0算起，每拍20ms。对比21、22和72三行：

1. 第21拍的`feasible=False`和`head_allowed_feasible=True`表示仅用双脚无法保持该姿态，允许头部支撑时有解。`required_head_bw`给出模型至少需要头部分担的体重比例。
2. 第22拍开始，两列都变成`False`。从这时到第71拍，模型要靠运动惯性或改变接触位置才能通过这些姿态。可用[几何记录](geometry.csv)的`head_floor_mm`核对头部最低点离地多少毫米。
3. 第72拍开始，两列都变成`True`。末姿态的`peak_fraction`约为0.152，表示静止时最省力的受力分配仍需至少一个关节使用约15.2%的额定力矩。
4. 对比原路径。428的原路径从第36拍开始能用双脚静止支撑，但末姿态自身碰撞深度约51毫米。两项检查必须一起读。

**计算口径。** 在每个规划姿态把关节速度置零，取离地1毫米以内的脚底或头部网格顶点，求能抵消重力的接触力和关节力矩。地面摩擦系数取0.8，摩擦力用内接四棱锥近似，电机采用仿真模型的标称力矩范围。表中数值是给定姿态下的静力估计。动态回放须另外读取实际头部接地、双脚接地、机身高度和倾角；接地标志只能回答是否接触，不能直接给出载荷。

下载本仓库后，用VS Code打开CSV即可复查上面的三行。要重新计算力矩，在已部署的WSL环境进入XGO-Duck目录，运行以下命令。两种路径的输入数组已随本页归档。

```bash
source scripts/setup/project_environment.sh
PYTHONPATH=scripts/training:scripts/validation OPENBLAS_NUM_THREADS=1 "$HOME/XGO-Duck/workspace/xgoduck_rl/.venv/bin/python" scripts/validation/check_getup_stance_torque.py
```

[复算脚本](../../../scripts/validation/check_getup_stance_torque.py)
