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
