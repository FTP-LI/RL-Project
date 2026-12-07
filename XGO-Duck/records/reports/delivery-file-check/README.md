# 自己检查下载的模型

从工程的XGO-Duck目录打开[模型清单](../../../artifacts/delivery/key-models.json)。`official/`放原厂推理权重，`trained/`放自训练推理权重和对应的训练保存点。下面的例子只用电脑CPU。

1. 在配置好工程环境的Ubuntu终端进入XGO-Duck目录。
2. 运行以下命令，等待终端显示`Verified 20 files`。

```bash
~/XGO-Duck/workspace/xgoduck_rl/.venv/bin/python scripts/validation/check_delivery_model_files.py
```

3. 在VS Code打开[逐文件核验结果](verified.json)，搜索`trained/walk-right-support.onnx`。程序先核对文件长度和SHA-256，再用模型声明的输入形状填零，实际运行一次。输出形状`[1,14]`表示一次返回14个关节值。对应的`.pt`记录包含策略网络和价值网络的优化器状态，供恢复训练时核对。
4. 本次清单共有4个原厂ONNX、8个自训练ONNX和8个训练保存点。12个推理文件均输出14个有限数值，8个保存点均读到非空优化器状态。要了解模型如何行走、如何起身，接着查看[训练与评估手册](../../../docs/training/sim2real_learning_guide.md)中的同初态录像和逐场景评分。

## 导出前后的动作相同吗

对同一条61维观测，训练保存点和导出的ONNX应给出相近的14个动作值。本例取固定8个仿真场景、每个场景8个控制时刻，共64条真实观测。8对自训练模型逐一比较，共核对7,168个输出，最大绝对差为0.000002385。这个检查回答“导出是否改变动作数值”；起身表现另见逐场景评分。

在工程的Ubuntu终端运行：

```bash
~/XGO-Duck/workspace/xgoduck_rl/.venv/bin/python scripts/validation/verify_packaged_actor_exports.py
```

终端应打印`8 pairs; 64 observations each`以及最大差值。打开[逐对结果](paired-export-check.json)，按checkpoint文件名查找想用的模型。下载的[观测样本](actor-input-example.npz)包含原始场景编号、步号和来源轨迹校验值。

## 当前低摩擦路线实际加载哪些模型

从[低摩擦路线模型索引](../../../artifacts/delivery/low-friction-development.json)查模型槽位。七条行走指令中，前进使用官方行走模型，右转使用自训练右转模型，站立、后退、左转、左右平移使用共同基础模型。起身和滚翻另有对应槽位。槽位是控制器选择模型的位置，多个槽位可以指向同一个权重。

本次把索引中全部10个槽位逐一与固定开发协议核对，实际对应9个不同的ONNX文件。2个官方槽位均完成CPU推理；8个自训练槽位对应7套不同的训练权重，使用64条样本核对导出前后的14个输出，最大绝对差为0.000001908。所涉及的16个不同模型或保存点文件也与远端main提交中的Git对象逐个匹配。[各槽位文件和数值结果](low-friction-slot-check.json) · [远端文件校验记录](remote-route-models.json)

在工程目录运行`~/XGO-Duck/workspace/xgoduck_rl/.venv/bin/python scripts/validation/verify_low_friction_route_models.py`可以重复这个检查。它核对模型与槽位的对应关系；动作完成率请看使用相同路线的整段仿真评分。

## 怎样确认训练真的可以接着学

ONNX负责输出动作；继续PPO训练还需要训练保存点里的策略网络、价值网络和优化器。运行下面的只读练习，按原参数顺序将优化器状态载入CPU内存。
    
```bash
~/XGO-Duck/workspace/xgoduck_rl/.venv/bin/python scripts/validation/verify_route_optimizer_restore.py
```

预期输出为`7 distinct checkpoints; 101 parameter states restored`。这7个不同的训练保存点共恢复101组Adam参数状态，每组的动量、二阶矩、步数与保存值一致。有两套仰卧起身参数只给策略输出层保存了动量，另外6个参数张量分别与该次训练的初始权重逐字节一致。滚翻保存点使用一个联合优化器，部分起身保存点则将策略和价值网络的优化器分开。选择训练入口时请按原来的保存格式恢复。[逐参数核验](route-optimizer-restore.json) · [初始层校验值](route-initial-layer-hashes.json)

这次练习验证优化器能够载入。要判断后续更新能否改善动作，仍需按训练方案比较同初态的轨迹和评分。
