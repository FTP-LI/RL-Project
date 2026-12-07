# XGO-Duck自训练策略换模与回退

首个换模实验只改一个动作槽，使用当前UNO Q已装的官方XGO Duck AI 0.3.6为参照。板端软件来自AI提交`d66192d`。在电脑上先校验导出模型、对齐运行姿态并评分，待实机IMU与标定验收后再做板端试装。[原厂运行环境](../../records/hardware/2026-11-22/README.md) · [官方训练与导出说明](https://wiki.xgorobot.com/xgo/kb/xgo-duck/duck-reinforcement-learning)

## 运行时怎样选模型

原厂`controller.py`启动时为每个动作创建独立的CPU推理会话，`policy.py`从应用的`python/`目录装载文件。发布包使用ONNX Runtime 1.22.1，策略输入为单帧`float32[1,61]`，输出为`float32[1,14]`。模型来源、归一化和默认姿态随导出一起记录。[实际发布包接口检查](../../records/reports/getup-friction-exposure-ppo/installed-runtime-contract.json) · [官方运行时源码](https://github.com/LuwuDynamics/xgoduck_runtime_arduino/blob/d66192da270f61695df38e68640fb8e9e0fd894a/python/policy.py)

| 动作 | 原厂运行时槽位 | 自训练接入方式 |
| --- | --- | --- |
| 站立、前进、后退、左转、右转、左平移、右平移 | `python/xgoduck_walk.onnx` | 由同一个行走策略接收方向与速度指令，验收覆盖七项。 |
| 摔倒后起身 | `python/xgoduck_getup.onnx` | 全姿态通用模型可作为一个候选。仰卧专用模型先沿用仿真已验证的姿态路由，与侧卧和回退策略共用入口。 |
| 前滚翻 | `python/xgoduck_roulade.onnx` | 单独对照滚翻、落地持稳及后续走停。 |

策略顺序为左腿`10–14`、头颈`30–33`、右腿`20–24`。嘴部`34`由运行时独立控制。若以后换舵机ID，先建立旧ID到新ID的一对一表，同时核对反馈排序、目标下发及校准索引。机械关节位置与读取方向按单舵机检查验收。[关节映射表](../../configs/hardware/policy_joint_mapping.csv) · [官方架构与训练接口](https://wiki.xgorobot.com/xgo/kb/xgo-duck/duck-architecture)

### 哪些训练结果可以放进策略槽

电脑端起身对照包含两部分：ONNX根据61维观测输出14个关节动作；仿真控制器还可以读取头部和双脚接触力、绝对机身高度和足底几何，用这些量决定何时切换或修正动作。原厂build_obs依次填入角速度、重力方向、相对关节角、关节速度、上一动作、移动和头部指令，以及末尾6个零。这份输入没有独立的头脚受力通道。[本地原厂观测构造函数](../../official_resources/xgoduck_runtime_arduino/python/rl_core.py)

选模型时先看成绩表中的控制方式。标为“在线规划”“接触力交接”的整段成绩属于策略和仿真控制器的组合。若要把该动作放入原厂策略槽，后续需在相同场景单独验证只读取原厂观测的导出模型，并重新统计四姿态和连续路线成绩。可以先跟着[在电脑上复算一次站立策略输出](../../records/reports/standing-onnx-example/README.md)核对接口。

## 电脑端预检和试装

1. 从保存点导出ONNX，保留归一化图节点。保存训练任务、种子、权重哈希、模型槽、运行时提交和14维关节顺序。用同一批观测核对PyTorch与ONNX的输出，并验证板端同版ONNX Runtime可加载。[官方导出方法](https://wiki.xgorobot.com/xgo/kb/xgo-duck/duck-reinforcement-learning)
2. 同时对齐构造相对关节观测和动作转角所使用的默认姿态。当前运行时的默认姿态按策略顺序为`[0,-5,-22,-2,20,20,20,0,0,0,5,22,2,-20]°`，普通行走和起身会从这组运行值加载。试验中测到归档模型元数据与该运行值的逐关节最大差约2°。先选定训练、仿真和试装所用的一组姿态，并复核14路目标。运行时若改用模型元数据，应同时重验默认姿势、相对关节角及动作转换。[逐模型实测差值](../../records/reports/getup-friction-exposure-ppo/installed-runtime-contract.json)
3. 核对50Hz策略节拍、前一帧原始动作、动作尺度、滤波、关节限位和IMU方向。本版原始动作保留作下一帧观测，实际目标按左腿`[0:5]`、头颈`[5:9]`、右腿`[9:14]`分别滤波。用实测的同一套设置回放，避免在ONNX之外重复应用已导出的归一化。[官方运行时源码](https://github.com/LuwuDynamics/xgoduck_runtime_arduino/blob/d66192da270f61695df38e68640fb8e9e0fd894a/python/rl_core.py)
4. 从XGO-Duck工程根目录运行下方命令。校验脚本会从已备妥的原厂全量包提取策略适配器，用本机`workspace/onnx-runtime/`中的同版推理环境验证候选及原厂模型。将`$candidate`指向工程内实际导出的ONNX，新候选的输出写入对应阶段目录。[原厂全量包清单](../../artifacts/packages/README.md) · [校验入口](../../scripts/validation/verify_installed_ai_policy.py)

~~~powershell
$candidate = 'artifacts\duck-getup-friction-exposure-candidate-s5617-20261122T143922\policy.onnx'
& .\workspace\onnx-runtime\Scripts\python.exe .\scripts\validation\verify_installed_ai_policy.py --candidate $candidate --output .\records\reports\getup-friction-exposure-ppo\candidate-runtime-contract.json
~~~

5. 在原厂发布的电脑端副本中做单槽替换。保留原厂策略哈希，将候选复制到相应槽位，使用真实部署名称测试加载。以下示例用于普通行走候选。只有七指令、起身接续和动作限位检查全部完成后，才确认它可作为板端试验候选。

~~~powershell
$candidate = 'artifacts\delivery\trained\walk-common-base.onnx'
$working = Join-Path 'workspace' ('policy-runtime-walk-preview-' + (Get-Date -Format 'yyyyMMdd-HHmmss-fff'))
Copy-Item -LiteralPath 'workspace\policy-runtime-0.3.6' -Destination $working -Recurse
$adapter = Join-Path $working 'python'
Copy-Item -LiteralPath $candidate -Destination (Join-Path $adapter 'xgoduck_walk.onnx')
Get-FileHash -LiteralPath (Join-Path $adapter 'xgoduck_walk.onnx') -Algorithm SHA256
& .\workspace\onnx-runtime\Scripts\python.exe -c 'import sys; sys.path.insert(0,sys.argv[1]); from policy import Policy; ok, msg = Policy().load(); print(msg); assert ok' $adapter
~~~

## 板端验证与回退

1. 实机先验收舵机机械中位与IMU，记录原厂默认App、运行目录、策略哈希和本机`data/`备份。用当前官方系统采集卸力反馈和原厂低速基线供对照。[首次标定与走停手册](xgo_duck_first_deployment_and_vader4pro.md)
2. 从与当前实机同一源码提交的官方可编辑ZIP创建独立试验App。在Arduino App Lab用“Import or install App”导入，核对实际的新目录。按原厂更新流程在两个App都停止时迁移本机标定与持久设置。切换前支撑机身并确认卸力，登记硬件服务的应用目录、默认App和共享Router设置。试验App和原厂App分次运行。[官方源码导入与启动说明](https://github.com/LuwuDynamics/xgoduck_runtime_arduino/blob/d66192da270f61695df38e68640fb8e9e0fd894a/README_CN.md#app-lab-源码-zip) · [原厂配置与回退](https://github.com/LuwuDynamics/xgoduck_runtime_arduino/blob/d66192da270f61695df38e68640fb8e9e0fd894a/docs/deployment.md)

   以普通行走候选为例，从Windows终端上传到已停止的试验App，并核对前后哈希。`$trialApp`填App Lab导入后读回的真实路径。哈希一致后按官方说明配置并启动试验App。

   ~~~powershell
   $duckIp = '192.168.1.6'
   $trialApp = '/home/arduino/ArduinoApps/xgoduck-walk-trial'
   $candidate = 'artifacts\delivery\trained\walk-common-base.onnx'
   Get-FileHash -LiteralPath $candidate -Algorithm SHA256
   scp.exe $candidate "arduino@${duckIp}:${trialApp}/python/xgoduck_walk.onnx"
   if ($LASTEXITCODE -ne 0) { throw '传输未完成，请核对试验App路径' }
   ssh.exe "arduino@$duckIp" "sha256sum -- '$trialApp/python/xgoduck_walk.onnx'"
   ~~~

3. 首轮运行用`shadow`和`enabled=false`读取反馈、模型加载信息和有限动作输出。核对15台舵机在线、IMU读数更新、策略与关节顺序正确后，再做托架上默认姿势、短时单指令及低速走停。普通行走候选逐一覆盖七项，起身候选增加实际跌倒姿态和持稳检查。[实机验收表](hardware_acceptance_checklist.md)
4. 回退时先卸力并停止试验App。若试验改过辅助服务或默认App，按原厂部署步骤把它们指回原厂应用目录，再启动原厂权重。回读原厂哈希、默认App、舵机与IMU，复测同一指令。持久标定和绑定使用同一台小鸭的备份。[官方更新和回退步骤](https://github.com/LuwuDynamics/xgoduck_runtime_arduino/blob/d66192da270f61695df38e68640fb8e9e0fd894a/docs/deployment.md)

每次试装记录原模型和候选哈希、实际应用目录、机器人丝印、关节校准、命令与结果。长期交付保留原厂参照、达到门槛的候选及对应可恢复保存点。[关键模型及迭代](../../artifacts/delivery/key_model_iterations.md) · [本轮训练与动作对照](../../records/reports/getup-friction-exposure-ppo/README.md)
