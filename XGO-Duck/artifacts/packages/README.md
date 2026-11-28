# XGO-Duck本机全量包与恢复材料

以2026-11-22的实际套件资料和本机环境为准。先核对套件版本、当前UNO Q应用与IMU状态，再选对应安装或回退文件。[真机首次部署手册](../../docs/runbooks/xgo_duck_first_deployment_and_vader4pro.md) · [现场验收表](../../docs/runbooks/hardware_acceptance_checklist.md)

## 真机安装与回退

| 文件 | 适用情况 | 本机核验 |
| --- | --- | --- |
| [XGO Duck AI 0.3.6原厂全量ZIP](board/ai-unoq-0.3.6/xgoduck-ai-unoq-full.zip) | 音视频套件首次安装或跨版本恢复。包含UNO Q的ARM64容器、依赖、板端应用和STM32工具。 | 魔搭和GitHub给出的SHA-256一致，ZIP完整性与包内24项文件校验通过。内含`.ard`的版本为0.3.6。[校验记录](board/ai-unoq-0.3.6/verification.json) |
| [基础运动版回退源码ZIP](board/basic-b401d85/xgoduck_runtime_arduino_b401d85.zip) | 原厂基础运动方案或恢复11月1日已归档的版本。含App Lab工程、路由配置与8个原厂ONNX。 | 与11月1日记录中的原始ZIP哈希及提交一致。[校验记录](board/basic-b401d85/source.json) |
| [早期原厂源码快照](../../official_resources/snapshots.sha256) | 从固定来源查找硬件、运动运行库、训练源码和历史媒体工具。 | 四个ZIP位于`official_resources/snapshots/`，按本页清单核对。 |

音视频版安装按包内`INSTALL.txt`执行，在板端解压前再次对照同目录`.sha256`。已安装同一应用时，先从当前控制页读回舵机与IMU。基础运动版的源码恢复按对应应用的依赖和运行说明执行。该分支的系统依赖由Arduino App Lab准备。[原厂下载与安装入口](https://wiki.xgorobot.com/xgo/kb/xgo-duck/duck-resources) · [早期板端日志](https://github.com/FTP-LI/RL-Project/blob/b9d7f58fdde1b74e25ec82ebd78a75931ad61f91/XGO-Duck/bringup/2026-11-01/README.md)

## 电脑环境与训练恢复

| 需要恢复的内容 | 从哪里取 |
| --- | --- |
| WSL和Ubuntu系统安装文件 | [WSL 3.0.3 x64 MSI](../../workspace/downloads/wsl.3.0.3.0.x64.msi)和[Ubuntu 24.04.5 x64 WSL包](../../workspace/downloads/ubuntu-24.04.5-wsl-amd64.wsl)。两个文件沿用安装脚本的缓存位置。 |
| Arduino App Lab | [Arduino App Lab 0.12.0 Windows x64安装包](host/arduino-app-lab/ArduinoAppLab_0.12.0_Windows_x86-64_installer.exe)已验证Arduino数字签名。用于换机或重装电脑端工具。[校验记录](host/arduino-app-lab/verification.json) · [官方软件下载页](https://www.arduino.cc/en/software/) |
| 项目源码、配置、手册和交付权重 | [XGO-Duck工程恢复包](project/xgo-duck-project-recovery-20261122.zip)，含固定官方训练源码、原厂运动源码、项目代码和当前README。 |
| 完整阶段过程 | [本机阶段归档](../../records/handoff/2026-11-21/README.md)中的49个分包，以及`records/training-archive/`下的原始数据。 |
| 当前目标的高频数据与保存点 | [续训文件清单](resume-materials.json)中的128项文件。88份原始轨迹位于规范归档，相关同释放分块50项已按原记录逐字节核对。 |

本机已有WSL训练环境可直接用于后续验收。电脑恢复包提供源码和依赖锁。在新装的WSL上，CUDA依赖按锁文件与镜像地址重新获取。`uv`离线规划检查已读到154个已解析依赖和142个待安装项。换机时按实际安装和CUDA读回来验收。[电脑环境与训练复现](../../docs/runbooks/pc_training.md)

恢复最新完整项目时，先新建一份XGO-Duck目录，解压工程恢复包，再按阶段归档README恢复所需分包及相对路径。历史分包里的文档属于归档时点，复制时以工程恢复包里的当前文档为准。需要重算最后一次低摩擦配对时，按续训清单复制相同路径的原始轨迹。当前训练状态和后续目标见[训练进度README](../../docs/training/README.md)。

[各安装包和阶段分包的SHA-256](package-catalog.json) · [工程恢复包SHA-256](project/xgo-duck-project-recovery-20261122.zip.sha256)
