# 起身与站立的目标如何合成

**站立策略刚接手时，它的目标只占4%。每20ms增加4个百分点，到第25拍占100%。** 最终发给关节的角度还受机械限位、每拍0.04rad变化上限及右髋反馈影响。

[对照条件](../../experiments/stand-package-blend/protocol.md) · [逐拍数据](packets.csv) · [复算结果](metrics.json) · [从几何重新计算补偿](../stand-package-rise/README.md) · [原控制实测记录](../rise-restore-steps/README.md)

![右髋混合与限速](blend.png)

## 跟着223号算第353步

原控制甲在第347步交接。第353步是第7拍，站立占7/25。起身侧目标约为0.08675rad，站立侧约为0.87990rad。混合后得到0.08675×0.72+0.87990×0.28≈0.30883rad。

上一拍重算的右髋目标为0.11187rad。加上每拍允许的0.04rad，本拍最多到0.15187rad。此时右髋反馈没有额外改动，最终下发约0.15187rad。目标值和关节实际转到的角度还需分开看。

## 怎样核对

用归档电脑端模型包中的站立ONNX和记录里的观测、路径、积分、踝制动、头脚支撑状态，每条轨迹只在进入时读取一次上一拍目标。随后递推策略历史和目标。两遍现用控制共有16次实际交接，前24拍合计5376个关节值。原始网络输出最大绝对差为0.00001294rad以内，最终目标最大绝对差为0.00000197rad以内。第25拍另核对224个关节值。两类输出均在0.00002rad容差内。其余4条没有交接，见[完整路径表](../stand-package-rise/reconstruction.csv)。

在XGO-Duck目录用Python和NumPy运行`python scripts/validation/recount_stand_package_blend.py`，可从归档的网络输出重算混合、限速和反馈。有本机已校验的模型包和ONNX Runtime时，运行`python scripts/validation/controller_stand_package_blend.py`可以重新推理。模型包只在电脑读取。
