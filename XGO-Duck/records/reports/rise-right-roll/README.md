# 减慢右髋侧摆后能否提前制动

**三组右脚远侧均在168ms开始承重，计分时段各超速两次。** 候选确实改变了右髋转动，未提前接触，峰值处于两遍等待之间。保留现用模型，转向[原控制成对复查](../rise-late-window/README.md)。

[三画面慢放](comparison.mp4) · [第394步](step-394.png) · [第401步](step-401.png) · [实验条件](../../experiments/rise-right-roll/protocol.md) · [采样记录](../../experiments/rise-right-roll/progress.log) · [判定结果](decision.json)

## 只改右髋侧摆

依据[右脚两点的速度差](../rise-right-edge/README.md)，复用第388步保存的物理与控制器状态。两遍等待和一遍候选均在第355步交接。候选沿用原左髋策略。只对677号在交接后第28至48拍且每脚至少承受0.1倍体重时，把右髋侧摆目标每拍向负方向的变化限制从0.04rad改成0.02rad。

[逐拍下发结果](motion.csv)表明，第388至394、402、403步共9拍实际改写。第393步等待甲、乙目标为−0.23050、−0.23089rad，候选为−0.14013rad。下一拍开始时，实测分别为0.00647、0.00647、0.00665rad。目标差大于0.09rad，实测角差约0.00018rad。

![右髋与足底响应](comparison.png)

|检查项|等待甲|等待乙|右髋侧摆限速|
|---|---:|---:|---:|
|132ms右髋对两点相对竖直速度的贡献，mm/s|4.346|4.368|2.660|
|168ms两点连线倾角，°|0.108|0.122|0.082|
|第397步躯干转速峰值，rad/s|3.41596|3.42990|3.41697|
|第401步躯干转速，rad/s|1.65101|1.65913|1.66702|
|第402步躯干转速，rad/s|1.11466|1.11995|1.13033|

[4ms载荷](substeps.csv)中，每组左脚零载荷0次，右脚1次。候选减小了[右髋的速度贡献](relative-velocity.csv)，[远侧受力](edge.csv)仍与两遍等待落在同一个求解步。第396步地面对整机的[角冲量](impulses.csv)为+0.245、+0.207、+0.264mN·m·s。候选在这一拍的反向作用更大，后续两次超速依旧。三组只覆盖第388至437步，均为单独等待路径的短段复查，不能计入固定8例共同恢复。

## 自己复查

在安装NumPy的Python环境中，从XGO-Duck目录运行以下命令。第一条复算改写的步号、两次超速和三个判断条件。其余两条复算接触力矩和两点运动。

```powershell
python scripts/validation/recount_rise_right_roll.py
python scripts/validation/score_rise_yaw_impulse.py --right-roll
python scripts/validation/recount_rise_right_edge.py --right-roll
```
