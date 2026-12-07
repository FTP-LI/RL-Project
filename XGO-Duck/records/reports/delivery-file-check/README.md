# 自己检查下载的模型

从工程的XGO-Duck目录打开[模型清单](../../../artifacts/delivery/key-models.json)。`official/`放原厂推理权重，`trained/`放自训练推理权重和对应的训练保存点。下面的例子只用电脑CPU。

1. 在配置好工程环境的Ubuntu终端进入XGO-Duck目录。
2. 运行以下命令，等待终端显示`Verified 20 files`。

```bash
~/XGO-Duck/workspace/xgoduck_rl/.venv/bin/python scripts/validation/check_delivery_model_files.py
```

3. 在VS Code打开[逐文件核验结果](verified.json)，搜索`trained/walk-right-support.onnx`。程序先核对文件长度和SHA-256，再用模型声明的输入形状填零，实际运行一次。输出形状`[1,14]`表示一次返回14个关节值。对应的`.pt`记录包含策略网络和价值网络的优化器状态，供恢复训练时核对。
4. 本次清单共有4个原厂ONNX、8个自训练ONNX和8个训练保存点。12个推理文件均输出14个有限数值，8个保存点均读到非空优化器状态。要了解模型如何行走、如何起身，接着查看[训练与评估手册](../../../docs/training/sim2real_learning_guide.md)中的同初态录像和逐场景评分。
