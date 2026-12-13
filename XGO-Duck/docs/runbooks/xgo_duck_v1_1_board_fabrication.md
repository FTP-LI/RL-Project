# XGO-Duck V1.1驱动扩展板制作规划

本计划按官方V1.1扩展板复刻，复用已有Arduino UNO Q。首批建议制作两块装配板，一块用于首件调试，一块用于对照和备件，数量按板厂起订条件调整。官方设计发布于2026-10-26，本计划固定到硬件仓库提交`71f294bd`。本机`official_resources/xgoduck_hardware`是更早的快照，用于历史对照。[官方V1.1设计与制作说明](https://github.com/LuwuDynamics/xgoduck_hardware/blob/71f294bdab26a8165b1837bdd7ae1d5ef75745ba/PCBA/README_CN.md)

## 1. 准备同版制造资料

| 文件 | 用途 | 发板前核对 |
| --- | --- | --- |
| `PCBA/ProductionDocuments/` | 制板工艺、Gerber、钻孔和导出报告 | 在Gerber查看器确认板框、铜层、孔层及丝印同向对齐。层数、厚度、铜厚和镀层按原工艺说明及板厂工程确认。 [官方生产文件](https://github.com/LuwuDynamics/xgoduck_hardware/tree/71f294bdab26a8165b1837bdd7ae1d5ef75745ba/PCBA/ProductionDocuments) |
| `PCBA/ArduinoUnoQV1.1.SchDoc` | Altium原理图，核对电源树、总线和接口引脚 | 核对电池接头极性、调试电源入口、各稳压输出、IMU供电与舵机信号路径。 [官方原理图](https://github.com/LuwuDynamics/xgoduck_hardware/blob/71f294bdab26a8165b1837bdd7ae1d5ef75745ba/PCBA/ArduinoUnoQV1.1.SchDoc) |
| `PCBA/BOM/ArduinoUnoQV1.1.xlsx`与`PCBA/CoordinatePoint/` | 板上料表、贴装位置、面与方向 | 按参考位号逐项对齐BOM与坐标，单独标记贴装、插件和手焊项。 [官方BOM](https://github.com/LuwuDynamics/xgoduck_hardware/blob/71f294bdab26a8165b1837bdd7ae1d5ef75745ba/PCBA/BOM/ArduinoUnoQV1.1.xlsx) · [官方坐标](https://github.com/LuwuDynamics/xgoduck_hardware/tree/71f294bdab26a8165b1837bdd7ae1d5ef75745ba/PCBA/CoordinatePoint) |
| `SilkscreenLayout/ArduinoUnoQV1.1.pdf`、DWG与STEP | 确认正反面、插座和安装间隙 | 核对UNO Q排针、开关、背包固定孔、接头插拔及V1.1背包外壳。 [官方布局与三维文件](https://github.com/LuwuDynamics/xgoduck_hardware/blob/71f294bdab26a8165b1837bdd7ae1d5ef75745ba/PCBA/README_CN.md#v11-文件) |

V1.1的PCB布局以正式生产资料交付，随版Altium源文件为原理图。若后续需要改布局，向陆吾索取同版PCB工程或以原理图重布。V1.1与旧版有各自的连接资料，接口方向以本版丝印、原理图和实测通断为准。下载文件记录来源提交和SHA-256。按上游授权说明确认本次复刻及交给板厂的文件范围。[官方V1.1发布说明](https://github.com/LuwuDynamics/xgoduck_hardware/blob/71f294bdab26a8165b1837bdd7ae1d5ef75745ba/PCBA/README_CN.md) · [硬件授权说明](https://github.com/LuwuDynamics/xgoduck_hardware/blob/71f294bdab26a8165b1837bdd7ae1d5ef75745ba/LICENSING.md)

## 2. 打样与贴装

1. 采用官方Gerber直接制板，SMT贴装由板厂处理。询价时交Gerber和钻孔、板厂格式BOM、坐标文件及丝印图。确认插件插座和排针由板厂代装或收板后手焊。[嘉立创PCBA下单说明](https://jlcpcb.com/help/article/how-do-i-place-a-pcba-order)
2. 已核对V1.1 BOM表头为`Comment`、`Description`、`Designator`、`Footprint`、`Quantity`，供应商料号需在发板前补齐。重点核对`U1 QMI8658A`的LGA-14封装和1脚、`Q3 AMS1117-3.3V`的SOT-89版本、`SN1 SN74LVC1G126`和`SN2 SN74LVC1G125`的位号与使能逻辑。`C1/C14`的简述与描述分别标有25V、50V，按同版设计和板厂确认后的可订货料号锁定。[官方V1.1板级BOM](https://github.com/LuwuDynamics/xgoduck_hardware/blob/71f294bdab26a8165b1837bdd7ae1d5ef75745ba/PCBA/BOM/ArduinoUnoQV1.1.xlsx)
3. 在板厂预览逐项核对传感器、稳压器、极性器件、连接器的面、坐标和旋转。让板厂确认U1隐藏焊点的检查和回执。将最终报价、出货清单、确认过的BOM和贴装预览留在制作批次记录中。[贴装能力与检查说明](https://jlcpcb.com/capabilities/pcb-assembly-capabilities)

## 3. 台架验收顺序

| 阶段 | 操作 | 通过凭据 |
| --- | --- | --- |
| 收板与断电检查 | 核对丝印、平整度、排针与接口方向，在断电状态测输入正负极、稳压输出与地的通断及电阻 | 正反面照片、关键测点表、出现短路的测点已排查 |
| 无负载限流上电 | 用已核对极性和输入额定范围的限流台式电源。先独立测试扩展板，稳定后再接UNO Q | 输入电压和静态电流、UNO Q供电输出和3.3V稳压读数、开关行为及温升 |
| UNO Q和IMU | 使用已验证的UNO Q与原厂运行环境，核对停机、开机及卸力状态。比较现有板和新板的IMU状态 | `imu_ok=true`、`mcu_runtime.imu_seq`连续递增，台架静止数据可复核 |
| 舵机与外设 | 先单舵机读取，再接整机总线。逐项确认舵机ID、对应关节、USB外设与ToF | 单机及15台舵机在线记录，ToF连续新帧且有有效测距，录像和照片 |
| 原厂功能 | 支撑机身完成机械中位与IMU标定，再测默认姿势和低速走停 | 同一硬件和固件组合的验收日志、卸力记录与原始短片 |

现有UNO Q已经完成原厂软件自启。现有板在15台舵机可读时出现过IMU初始化失败，可作为台架比较的同机参照。换板时固定UNO Q、固件、供电和线束，仅更换扩展板，分别登记读数。新板测到健康IMU反馈后再继续零点和动作验收。[现场读数](../../records/hardware/2026-11-22/README.md) · [原厂排查说明](https://wiki.xgorobot.com/xgo/kb/xgo-duck/duck-troubleshooting) · [整机验收表](hardware_acceptance_checklist.md)

## 4. 工程留档

原厂生产文件和派生的下单文件放在本机`workspace/hardware/v1.1/`的独立子目录。发板后按批次将最终文件哈希、报价、验收图及读数登记在`records/hardware/`，本计划作为入口。首板制作完成条件包括制板文件、实际物料、台架读数和整机功能结果。
