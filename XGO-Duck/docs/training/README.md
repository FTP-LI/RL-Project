# XGO-Duck训练进度与续训起点

> 标有“〔本机归档〕”的材料保存在完整工程中。GitHub版仅收录关键步骤、逐例结果和代表性录像。

学习整个工程请从[XGO-Duck从仿真训练到实机验证学习手册](sim2real_learning_guide.md)开始。

## 当前进度

### 左髋转向时保持一拍

[左髋转向单拍对照](../../records/reports/rise-before-unload/README.md) · [离线逐拍复查](../../records/reports/rise-before-unload/review.html) · [四组慢放](../../records/reports/rise-before-unload/trial.mp4) · [历史重复运行](../../records/reports/rise-before-unload/repeats.png)

按时起身、末段持稳与滚翻准入三项均通过的原控制为888/896和887/896，左髋对照为886/896和887/896。两套仰卧分组均低于原控制较高值。

固定8例中只有677号两遍原控制均未通过。左髋单拍对照共改令4次，共同恢复0例。未更换权重或操作实机。

### 前倾时暂缓右踝目标增加

[前倾与右踝对照](../../records/reports/rise-sagittal-return/README.md) · [离线逐拍复查](../../records/reports/rise-sagittal-return/review.html) · [四组慢放](../../records/reports/rise-sagittal-return/matched.mp4) · [持稳成绩](../../records/reports/rise-sagittal-return/comparison.png)

右踝对照两遍分别通过885/896和884/896，原控制为887/896和886/896。固定8例共同恢复0例，两套仰卧分组均低于原控制较高值。

677号提示比最后一次满足支撑条件且右踝目标正在增加晚160ms和180ms。另15组同快照存档中，没有一组能在两个共同失分编号上重复找到右踝正增量。未更换权重或操作实机。

### 交接后800ms的转速提醒

[交接后转速与持稳](../../records/reports/rise-early-spin/README.md) · [六格同步慢放](../../records/reports/rise-early-spin/aligned.mp4) · [转速与俯仰曲线](../../records/reports/rise-early-spin/comparison.png) · [第395步](../../records/reports/rise-early-spin/step-395.png)

交接后800ms仍超速的条件在历史回放中会提示5条站满的记录。增加第397步确认后，双膝反馈组里只有677号两遍都触发，达不到固定8例共同恢复至少2例的要求。

复查40条全批记录、286条局部回放及另9路216条记录。未更换权重或操作实机。

### 左脚卸力提醒与最迟改令时间

[左膝预警与评分时机](../../records/reports/rise-second-spin/README.md) · [两段慢放](../../records/reports/rise-second-spin/aligned.mp4) · [转速曲线](../../records/reports/rise-second-spin/comparison.png) · [全批第401步](../../records/reports/rise-second-spin/batch-401.png)

677号原16遍与新8遍局部重放中，4遍站满，其余20遍都在第401步首先因转速失分。新8遍没有长中断，左膝差值条件在同批297号出现两次误报。保留原控制。

复核从第175步出发的全批双膝反馈记录。297、439、677号在第401步都至少有一遍失分。若此前动作保持不变，第401步才改令已无法共同恢复任何一例。未更换权重或操作实机。

### 677号的转身与左脚支撑中断

[逐次求解](../../records/reports/rise-spin-steps/README.md) · [四路同步慢放](../../records/reports/rise-spin-steps/solves.mp4) · [交换运行顺序](../../records/reports/rise-spin-order/README.md) · [站稳评分](../../records/reports/rise-spin-order/comparison.png) · [左脚中断慢放](../../records/reports/rise-spin-order/contact.mp4)

677号原顺序下，两组候选的脚底载荷差均比转速差早44ms达到预设阈值，但左脚变化方向相反。交换运行顺序后，两组差异均在同一次4ms求解中达到阈值。两种顺序合计，实验基准8遍中2遍站满，右膝候选8遍中1遍站满。只用连续两拍转速预警，会误拦11遍始终有左脚载荷的记录中的8遍。保留原保护与现有权重。两次长中断分别持续72和56ms。对照仅覆盖一个场景，未重测固定8例和整段九动作。

### 交接第二拍的右膝改令与站稳评分

[交接后100ms](../../records/reports/rise-first-hundred/README.md) · [右膝单拍复验](../../records/reports/rise-second-knee/README.md) · [载荷与转速曲线](../../records/reports/rise-second-knee/comparison.png) · [同步慢放](../../records/reports/rise-second-knee/phase.mp4) · [第401步](../../records/reports/rise-second-knee/step-401.png)

在原双膝反馈试验中，297号与677号站满150拍的那一遍，交接后首次连续两拍满足倾角、转速和双脚接触条件的时刻反而更晚。

从各自交接第二拍前恢复，只将右膝正向增量减少0.004rad。677号基准两遍均148拍，候选为148和150拍。甲在第401、402步绕竖直方向转得过快。297号四遍均通过，439号四遍均为0拍，465号未干预且四遍通过。局部共同新增0例，保留原方案。本轮使用双膝反馈作为实验基准，未更换权重或操作实机。

### 交接时机与电脑端切换验证

[交接前60ms](../../records/reports/rise-unload-duration/README.md) · [接触时序](../../records/reports/rise-unload-duration/comparison.png) · [动作慢放](../../records/reports/rise-knee-feedback/phase.mp4) · [短暂离地与模型回退](../../records/reports/stand-brief-lift/README.md) · [位移偏差](../../records/reports/stand-brief-lift/comparison.png)

在双膝反馈闭环的较早交接步对齐，297号成功那遍最长连续卸载8ms，另一遍12ms。677号成功那遍16ms，另一遍12ms。保留当拍接触保护。

低摩擦复遍677号的位移检查误拦了第415、418步正常支撑，不采用。第600步的三类异常包均阻止候选试算。电脑临时副本恢复原厂模型并重建推理对象后，1008个关节请求值与原厂参考逐项一致。离线包检查和临时目录推理尚未参与闭环运动。

### 相同输入下的支撑差异

[固定姿态接触复查](../../records/reports/rise-contact-translation/README.md) · [原位与平移对照图](../../records/reports/rise-contact-translation/comparison.png)

固定求解前姿态只平移水平坐标，677号24ms左脚的明显接触分歧由4/8对变为0/8对，297号32ms头部由3/8对变为0/8对。两例在40ms仍各有4/8对分歧。第349步的转速、倾角和双膝反馈对随后三拍的支撑次数没有一致的提示。1440个重放时刻中双脚均满足载荷要求，次数差来自头部。每帧单独查询，未推进动作。保留原坐标。

[固定输入对照](../../records/reports/rise-replay-momentum/README.md) · [接触慢放](../../records/reports/rise-replay-momentum/contacts.gif) · [角动量曲线](../../records/reports/rise-replay-momentum/comparison.png)

同一快照逐次固定执行器输入后，677号有4/8对在24ms出现约6.01mm的左脚压力中心距离，297号有3/8对在32ms出现头部受力点数量差异。439号8对在交接前头部有无受力均一致。两组各48遍局部重放，不能据此把支撑差异归因于膝角。保留原控制和权重。

### 仰卧交接与双膝反馈复验

[头部受力分解](../../records/reports/rise-feedback-head/README.md) · [高度与接触点](../../records/reports/rise-feedback-head/comparison.png) · [原始慢放](../../records/reports/rise-knee-feedback/phase.mp4)

对齐两遍双膝反馈候选，297号在接手前68ms有一处头部碰撞判断随水平位置改变。677号接手前100ms的最低点高度差主要来自机身旋转与升降。原位190个求解样本的接触有无与历史受力全部相符。本次仅查历史状态，未推进物理时钟。

[同姿态交接配对](../../records/reports/rise-handoff-peers/README.md) · [双膝反馈对照](../../records/reports/rise-knee-feedback/README.md) · [同步慢放](../../records/reports/rise-knee-feedback/phase.mp4) · [第355步](../../records/reports/rise-knee-feedback/step-355.png) · [头部载荷](../../records/reports/rise-knee-feedback/contact.png)

复查同一第175步快照的28条仰卧规划路径，全部完成交接。439号候选甲到第356步才允许检查，297号候选乙第348步首次获准后等到第356步才接手。双膝反馈均值比上一拍目标均值高1.25°至2.61°。

用当拍双膝反馈38°替代上一拍目标36°。297号局部持稳为0和150拍，677号为150和0拍，439号两遍均为0拍。两遍共同新增0例，465号四遍都通过。保留原控制和权重。看慢放第2行右两格，在第355步对照头部接触。学习手册提供无需仿真环境的表格练习。

### 足底接触区与连续站稳判断

[677号左脚受力区](../../records/reports/rise-sole-regions/README.md) · [分区曲线](../../records/reports/rise-sole-regions/comparison.png) · [同步慢放](../../records/reports/rise-fixed-sole-677/replay.mp4) · [连续路线反馈停更](../../records/reports/stand-route-freshness/README.md) · [逐拍示例](../../records/reports/stand-route-freshness/comparison.png)

677号在56ms保持4个触点时，左脚外侧的受力位置仍会改变。发令前角速度在较早恢复的16对回放中能预测13对是否换区，预测换区的8对里有2对改善、1对退步。保留原控制和权重。

连续路线复遍第401至550步的支撑与姿态判断逐例相符。检查全部51个重叠窗口，584号和677号共误确认59个，316号漏确认2个。参考场景从最近3个增至4个后结果相同。学习手册已增加两个可直接运行的表格练习。

### 左脚受力区变化与发令前复验

[677号左踝对照](../../records/reports/rise-fixed-sole-677/README.md) · [同步慢放](../../records/reports/rise-fixed-sole-677/replay.mp4) · [受力位置与支撑](../../records/reports/rise-fixed-sole-677/comparison.png) · [踝轴力矩与实测角度](../../records/reports/rise-fixed-sole-677/moment.png)

677号从第365步发令前同状态复验，只把左踝目标减小0.001rad，随后30次求解中左脚连续有力的遍次从11/16降至4/16。第1、4组在56ms都有4个受力点，但两遍接触位置集合相距约36mm，随后实测踝角差反向。保留原有控制和权重。先看第1组甲的两张68ms截图。左脚零载荷的红点从原样列换到了改动列。

### 右踝增量重复试验与反馈停更

[677号右踝增量复验](../../records/reports/rise-ankle-677-repeats/README.md) · [同步慢放](../../records/reports/rise-ankle-677-repeats/ankle.mp4) · [载荷与转速](../../records/reports/rise-ankle-677-repeats/comparison.png) · [反馈停更复查](../../records/reports/stand-repeated-frame/README.md)

677号从同一第347步生成4段轨迹，每段从自己的第363步快照各跑原样和减半两遍。原样8遍中1遍连续站稳150拍，右踝正增量减半后8遍均未达标。第2组原样甲乙同一起点，在56ms左脚受力点数首次不同，60ms甲的左脚竖向力归零，乙仍有2.66N。先在慢放第2行看第401步，再核对逐遍失分表。两遍减半都是149拍，原样甲为150拍。

另用6组历史轨迹复查反馈停更，6种停更组合造成整段误确认，都来自历史倾角乙组677号第410步。识别旧帧后需要重新积累连续读数。

### 头部载荷的两次读数与左脚接触变化

[677号接触求解与439号左脚支撑](../../records/reports/rise-head-onset-677/README.md) · [接触慢放](../../records/reports/rise-head-onset-677/contacts.mp4) · [头部读数曲线](../../records/reports/rise-head-onset-677/onset.png)

677号固定同一套指令后，第28ms左脚受力点分布已不同。第350步前末次求解8遍头部均承重，刷新后仅2遍仍有载荷。439号第370步的左脚角冲量差主要来自接触区力偶，机身高度改变约0.04mm即可改变远侧接触。本轮为136个控制步、680次物理求解，另有2712次不推进时间的几何查询，未更新权重。

### 右膝下调与左脚支撑

[右膝下调对照](../../records/reports/rise-knee-brake-probe/README.md) · [同步慢放](../../records/reports/rise-knee-brake-probe/knee.mp4) · [两轮起点对照](../../records/reports/rise-knee-brake-probe/prefix.csv)

439号第367步右膝目标下调量从0.04rad减至0.02rad，两次改令均生效，四遍末段仍为0/150拍。677号未触发右膝改令，四遍仅147至148拍，上次右踝对照的150拍未能跨运行复现。两轮677号从第347步同一快照开始，第348步载荷与速度已有数值差异。

### 躯干反转后的双脚作用

[反转前后的双脚力矩](../../records/reports/rise-spin-reversal/README.md) · [四遍对齐图](../../records/reports/rise-spin-reversal/reversal.png)

439号与677号分别在第367、371步转向反转。反转后第5、6拍，677号四遍地面合力矩均转正，439号均为负。第5拍右脚力矩差主要来自水平力。439号右膝在反转当拍先下调目标，实测关节仍朝正方向运动。本次仅复算已有轨迹，未增加训练更新。

### 右踝目标只改一拍

[右踝单拍对照](../../records/reports/rise-ankle-ninth/README.md) · [同步慢放](../../records/reports/rise-ankle-ninth/ankle.mp4) · [转速与左脚载荷](../../records/reports/rise-ankle-ninth/timing.png)

同一发令前快照下，右踝第9拍正增量减半，677号两遍分别从148、149拍增至150、150拍。439号两遍均为0拍。297号和465号未触发，四遍各合格150拍。局部共同新增1例，正式固定8例仍沿用上次全批结果。保留原控制和权重，续训与实机操作暂停。先看第363步右踝改令，再看第401步第一拍评分。

### 右脚力矩为何分开

[右脚水平力与关节响应](../../records/reports/rise-shear-terms/README.md) · [分解曲线](../../records/reports/rise-shear-terms/terms.png) · [40条交接筛查](../../records/reports/rise-shear-terms/proposal.csv)

297号补录甲、乙在接手后第12拍的右脚力矩差为23.42mN·m，水平力项为+25.42mN·m。左髋侧摆和右髋偏航目标从第9拍出现持续偏离，右踝实测转速从第10拍偏离。40条交接记录中，双膝条件延后交接且第9拍右踝目标上调的共有10条，其中5条已合格150拍。改动效果需要同状态对照。阅读曲线时先看第9拍的目标，再看第10拍的右踝转速，最后核对第12拍的水平力项。

### 297号交接后右脚力矩与躯干转速

[接触力矩补录](../../records/reports/rise-turn-wrench/README.md) · [两场景慢放](../../records/reports/rise-turn-wrench/handoff.mp4) · [297号交接后对齐](../../records/reports/rise-turn-wrench/paired297.png) · [677号角冲量](../../records/reports/rise-turn-wrench/impulse.png)

从第175步补录双膝候选，两遍三项通过数为887/896和888/896。677号两遍均合格150拍，297号分别合格0拍和150拍，439号均未通过。297号对齐站立接手后，补录甲右脚力矩从第12拍持续偏离三条通过轨迹，躯干转速从第14拍持续偏离。三档判据的起点均相差2拍。

先看慢放上排右两列，再按手册计算为什么甲、乙都读到路径第405步，实际接手却差1拍。本轮只补录候选。上次正式对照的固定8例共同恢复0例。保留原控制与权重，续训和实机操作暂停。

### 右脚掌与躯干转动

[677号右脚掌转速分解](../../records/reports/rise-turn-history/README.md) · [两种对齐曲线](../../records/reports/rise-turn-history/spin.png) · [逐拍分量](../../records/reports/rise-turn-history/spin.csv)

677号按同一步号和接手时刻对齐，右脚掌绝对转速均从全批甲第380步起持续分开。扣除躯干转动后，右腿关节贡献在第380步仍有重叠。把复查间隔减半，脚掌与躯干按步号均从第380步分开。

### 双膝目标与站立交接

[头部接触复算](../../records/reports/rise-head-query/README.md) · [局部试验](../../records/reports/rise-knee-phase/README.md) · [局部同步慢放](../../records/reports/rise-knee-phase/phase.mp4)

先看慢放中297号的四个画面。每列对应一次独立试验，左侧两列和右侧两列分别是原控制和候选的两次重复。

局部试验从各场景首次允许交接前的状态恢复。297号延后5拍，677号延后7拍，两遍候选均合格150拍。439号交接时机改变，仍未站稳。465号未触发，四次均满150拍。

[双膝交接全批复验](../../records/reports/rise-knee-batch/README.md) · [逐拍复查页](../../records/reports/rise-knee-batch/review.html) · [同步慢放](../../records/reports/rise-knee-batch/batch.mp4) · [对照曲线](../../records/reports/rise-knee-batch/comparison.png)

从第175步复验，原控制甲、乙分别有884、886例三项通过，双膝候选两遍各888/896例。两种口径的四姿态和原通过例均保持，固定8例共同恢复0例。297号通过的候选甲没有实际改令，候选乙第356步才交接，合格0拍。677号两遍均在第401步因转速超限失去1拍。保留原控制和权重，续训与实机操作暂停。

打开逐拍复查页选择677号，从第401步向前或向后点一拍，比较最后3秒的第一拍与第二拍。

### 297号两踝连线先转向的条件

第391步前后的转向顺序随试次变化。297号本轮左膝保持甲、乙分别合格0和123拍。完成3个目标场景共12段，新增共同通过0例。465号因两个采样窗口重叠在保存前退出，计数修正已离线验证。保持原控制和权重，续训与实机暂停。

先复核297号最少等待1拍时第347至349步头部接触，区分求解器采用的接触距离、受力和位置更新后的保护标志。用677、439号复核，再比较交接后首个连续限幅动作与双足载荷。确认最早共同差异后只改一个控制量，从分歧前同状态做两遍配对，另核对465号参照。

[接触与转向复查](../../records/reports/rise-pivot-contact/README.md) · [297号四路慢放](../../records/reports/rise-pivot-contact/pivot.mp4) · [转向前20ms](../../records/reports/rise-pivot-contact/before.png) · [逐段评分](../../records/reports/rise-pivot-contact/scores.csv) · [第349步交接](../../records/reports/rise-pivot-contact/handoff.csv)

### 躯干转速超限前，两踝连线先转向

站立接手首拍保持左膝目标后，297号两遍候选合格138和141拍，均因转速超限失分。两轮同快照的4条原控制合格4至145拍。固定8例抽查4例，共同新增通过0例，保留原控制和权重。续训与实机暂停。

复查上轮677号的3拍等待组，104ms时两遍头部最低点的竖直速度差为−0.4525mm/s，躯干转动贡献−0.3629mm/s。116ms时第一次出现一边受力而另一边为零。297号等待甲组在第413至415步对应的三次末次求解中，左脚均无载荷，位置更新后又有力。评分继续使用原接触标志。

本轮保持原交接时刻，仅在持续倾斜且左膝正转、原目标却下调时，保持上一拍左膝目标20ms。恢复5个发令前快照完成20段。677、297、439号都触发，223和465号未触发。297号两遍候选在第391步两踝连线先转向，第392和394步躯干才转向。第392步两遍的右脚转动贡献均比左脚大，仍需结合地面反力确认原因。

[左膝首拍保持对照](../../records/reports/rise-contact-pair/README.md) · [五场景慢放](../../records/reports/rise-contact-pair/knee.mp4) · [297号转速分解](../../records/reports/rise-contact-pair/turn.png) · [两踝与脚底运动](../../records/reports/rise-contact-pair/sole.png) · [4ms离线复查页](../../records/reports/rise-contact-phase/review.html) · [头部与左脚接触时序](../../records/reports/rise-contact-phase/README.md)

### 最短等待和实际接手为何相差6拍

最短等待改为3拍后，677号两遍分别合格0和150拍，297号147和146拍，439号两遍均为0拍。本轮固定8例新增共同恢复0例。保留原控制与权重，续训和实机暂停。

历史48条交接记录中，439号按载荷等待两遍的机身前向轴仰角，从首次允许后40ms开始持续高于立即接手的两遍，直到第30拍。其他3个复查场景没有同样规律。为隔离初态差异，从开发种子1257、摩擦系数1.0的第175步恢复，保存5个场景首次允许交接的状态，分别配对到第550步。

仅改变最低等待时间。439、677、297号触发3拍，另做原分档低载1拍对照。223、465号保留原发令路径。4拍分支没有触发。26段均执行完成。677号候选两遍在第352步出现不同的头部受力，第354步乙组接手，第356步甲组才接手。297号甲组在第413至415步评分时左脚接触标志为0，更新位置重算后左脚又承担约四分之一体重。沿用原标志评分。

[按载荷等待对照](../../records/reports/rise-load-timing/README.md) · [五场景同步慢放](../../records/reports/rise-load-timing/wait.mp4) · [逐拍评分](../../records/reports/rise-load-timing/windows.png) · [677号头部接触](../../records/reports/rise-load-timing/head.png) · [297号左脚载荷](../../records/reports/rise-load-timing/phase.png) · [历史交接复算](../../records/reports/rise-ready-alignment/README.md)

### 前掌支撑时间增加后能否站稳

右踝下调量减半后，439号左脚前掌受力时间增加，两遍在第401步的倾角却增加22.79°和25.36°。新增共同站稳0例，保留原控制与权重，续训和实机暂停。

开发种子1257，摩擦系数1.0。复查上轮右髋限幅的2848个左脚受力点，发现快照后80ms，439号和677号两遍都只剩后部受力，分别集中在后内侧和后外侧。两例的脚掌前后高差变化方向相反。

重新恢复原来的4份发令前快照，保留原右髋指令，只把满足条件时的右踝下调量从0.04rad减到0.02rad。16段都运行到第550步。439号前200ms的前掌有力时间从172、172ms变为180、184ms。80ms那次求解中，总力增加，但前掌受力从约3.70N降至2.02N。439和677号各四段均为0拍合格，223和465号各四段满150拍。465号未触发。

两轮共32段记录中，按接手后第30至35拍的前向轴仰角变化方向可以区分这4份快照的成绩。在历史48条交接记录中出现17条反例。只看评分前走完这段窗口的47条，仍有16条反例。继续对照起始姿态和后续运动，保留原有判据。

[右踝下调量对照](../../records/reports/rise-patch-pair/README.md) · [同步慢放](../../records/reports/rise-patch-pair/wait.mp4) · [左脚分区受力](../../records/reports/rise-patch-pair/sole.png) · [两轮重复范围](../../records/reports/rise-patch-pair/repeat.png) · [历史反例](../../records/reports/rise-patch-pair/direction.png) · [左脚受力点定位](../../records/reports/rise-sole-patch/README.md)

### 右髋限幅后，为什么只在开始时减速

右髋俯仰限幅后，439号两遍在60ms时减速、200ms时加速，左脚各接触点受力分布改变。局部同快照对照新增共同站稳0例。保留原控制和权重，续训与实机暂停。

开发种子1257、摩擦系数1.0。先重建原控制的520次求解，发现439号与677号在接手后前140ms内的右脚前后向平均力绝对值均大于各自同向成功例。随后从各自发令前快照做两遍原控制和两遍候选，仅在接手第0至6拍符合条件时，将右髋俯仰目标每拍增量上限从0.04rad收紧至0.02rad。

439号第360至362步均触发。以第360步为零点，60ms时转速绝对值分别减少0.199和0.216rad/s，200ms时分别增加0.330和0.340rad/s。左脚累计角冲量差分别为−1.018和−0.901mN·m·s。第401至550步，439、677号各四段合格拍数均为0，223、465号各四段均为150。465号未触发。

电脑端另复算48条交接记录。仅让重力方向晚20ms，38条交接时刻相同，4条提前，6条到原交接时刻仍在等待。变更后的持稳成绩待闭环复核。

[右髋限幅与左脚接触](../../records/reports/rise-early-pair/README.md) · [同步慢放](../../records/reports/rise-early-pair/wait.mp4) · [左脚接触细节](../../records/reports/rise-early-pair/gap.png) · [累计角冲量差](../../records/reports/rise-early-pair/reversal.png) · [历史受力重建](../../records/reports/rise-early-wrench/README.md) · [重力读数时序](../../records/reports/stand-gravity-clock/README.md)

### 先旋转还是先切换膝部历史

历史原控制439、677号各两遍均从接手后第7拍开始持续快速旋转，早于第27或28拍的双膝历史切换。闭环只改首次切换时的左膝输入，四例均触发，新增两遍都站稳的场景为0例。保留原控制和权重，续训与实机暂停。

开发种子1257、摩擦系数1.0，站立模型为walk-common-base.onnx。先用六组历史记录复算1488次策略输出。原控制439号和677号在第7拍分别向相反方向快速旋转。固定切换当拍观测，将左膝历史改为策略请求和实发目标的中点，两例四次左髋偏航实发增量绝对值都减小，左膝偏差均增大。

重新从第175步生成前段，分别在首次符合条件的发令前保存快照。每例恢复两遍原控制和两遍候选，共16段。439号第382步的左髋偏航实发增量由−0.0400rad变为−0.0152rad。677号第377步由+0.0069rad变为+0.0260rad，第378步原有双膝规则再次触发。第401至550步，439、677、297号四遍合格拍数均为0，465号均为150。固定名单相对两遍原控制共同恢复0例。下一步对齐前140ms的关节和支撑响应。

[左膝历史输入对照](../../records/reports/rise-left-knee-blend/README.md) · [同步慢放](../../records/reports/rise-left-knee-blend/wait.mp4) · [左髋与持稳曲线](../../records/reports/rise-left-knee-blend/comparison.png) · [历史复算](../../records/reports/rise-history-switch/README.md) · [早期旋转与膝部切换](../../records/reports/rise-history-switch/timing.png)

### 右踝首拍与左髋偏航

接手首拍减半右踝下调量，三例触发，新增两遍都站稳的场景为0例。677号四遍均先快速旋转，180至240ms后左脚才失去接触。保留原控制和权重，续训与实机暂停。

先按支撑等待甲、乙的历史记录重建300个4ms求解步。右膝带着负转速进入接手阶段，电机使其减速，右脚接触项仍推动角度减小。120条膝踝位移重建与历史实测的最大末端角度差为0.00014231rad。

随后在开发种子1257、摩擦系数1.0下恢复四份实际接手快照。仅当右膝和右踝目标同时达到+0.04rad和−0.04rad时，首拍右踝改为−0.02rad。每例原控制和候选各两遍。677号甲组20ms时右脚载荷从体重的51.04%降至49.17%，右膝角变化从−0.007122rad变为−0.006737rad。第401至550步，677号四遍合格拍数均为0，297、346、439号四遍均为150。439号未触发，346号是固定8例之外的通过对照。

第378至380步，677号四遍共12个观测点的左髋偏航请求变化均以上一拍动作组贡献最大。逐个关节回退一帧，11个点对左膝历史最敏感。第379步四遍都改用实发的膝部目标，第380步又恢复策略请求。还需通过同快照闭环对照判断这次切换对后续持稳的影响。

[右踝首拍对照](../../records/reports/rise-entry-ankle/README.md) · [四场景同步慢放](../../records/reports/rise-entry-ankle/wait.mp4) · [载荷与膝角](../../records/reports/rise-entry-ankle/handoff.png) · [旋转与接触](../../records/reports/rise-entry-ankle/spin.png) · [右膝位移分解](../../records/reports/rise-entry-forces/README.md)

### 接手首拍的膝踝动作

按支撑等待的两遍里，297号和677号接手首拍的右膝与右踝目标都达到单拍限幅，实测膝角仍减小。346号甲也出现同样现象并通过。保留原控制，续训与实机暂停。

对第175步全批试验的六组轨迹按首次允许交接和实际接手分别对齐，复查48次交接、840条记录。在按支撑等待的两遍里，297、677号的右膝目标均增加0.04rad，右踝目标减少0.04rad。随后的20ms内实测右膝角减小约0.0061至0.0071rad，右脚载荷上升。原控制与附加倾角组分别只有0例和1例固定场景在两遍都出现相同的目标限幅。这次只做历史观察，未改变动作或评分。

[交接首拍复查](../../records/reports/rise-knee-ankle-entry/README.md) · [膝角、右脚载荷与俯仰转速](../../records/reports/rise-knee-ankle-entry/entry.png) · [48次历史交接](../../records/reports/rise-knee-ankle-entry/entry.csv)

### 只改一拍为何影响后续动作

颈部只改一拍也会改变下一拍的等待判断。保持实测角后，297号低载两遍合格拍数均由150变为0。保留原控制和权重，续训与实机暂停。

先按前次两拍目标从四份快照重放16次。297号高载在12至16ms，原控制下颌短暂接地，单刻度组延后4ms再接触。甲组颈部转速差的变化为−0.06646rad/s，其中下颌接触贡献−0.04624rad/s，双脚合计−0.02372rad/s，全部执行器贡献+0.00234rad/s。乙组方向一致。439号同一段两组下颌都离地。

之后做16遍完整持稳对照。原控制和候选最短等待均为3拍。开发种子1257、摩擦系数1.0。保持实测角让297号高载甲组第一拍末端的颈部力矩接近零，40ms时头部仍承担12.75%体重。297号高载原控制两遍合格150和0拍，候选均为0拍。439号两遍提前60ms，合格拍数仍为150。677号未触发，候选乙在第416步失去左脚接触，按原标准合格149拍。

复算106条交接前指令发现，离开下限后，下一拍原有的颈部等待条件改变。前次单刻度调整在297号高载的首拍只差0.00153rad，下一拍相差0.04153rad。再核对历史六组固定8例的48条记录，只有支撑等待甲的439号和附加倾角条件乙的677号符合调颈条件。三种历史方案中均无两遍共同触发的场景。下一步将比较双脚支撑和躯干转动。

[实测角保持对照](../../records/reports/rise-neck-hold/README.md) · [四场景同步慢放](../../records/reports/rise-neck-hold/wait.mp4) · [指令与载荷](../../records/reports/rise-neck-hold/response.png) · [下颌触地与转速](../../records/reports/rise-neck-force/README.md) · [固定8例历史触发记录](../../records/reports/rise-neck-hold/coverage.csv)

### 颈部目标与实际接手

颈部俯仰单拍增加一个刻度，439号两遍均提前60ms接手，297号高载乙组从150拍合格变成0拍。保留已验收控制与权重，续训与实机暂停。

开发种子1257、摩擦系数1.0。297号高载固定电机输入的两组共8遍，组内电机输入和执行器广义力逐项相同，12至16ms仍有头部接触差异，40ms刷新后均离地。

另从四份快照做16遍闭环对照。最短等待均为3拍，仅在满足条件时将颈部俯仰目标向关节范围内调一个刻度，保持20ms。297号高载甲组由149拍变为146拍。439号两遍始终合格150拍。297号低载成绩保持，677号未触发。40ms的姿态分解中，297号高载甲组和439号甲组的机身方向变化分别让头部最低点降低18.36微米和升高26.36微米。后续需查明早期支撑与躯干转动的先后顺序。

电脑端复核六组共806400拍，刷新后1493拍至少一脚接触标志改变，合并倾角与转速后仅3拍改变判断，均在677号倾角乙组。5376段连续150拍的三项结论保持一致。

[颈部单刻度对照](../../records/reports/rise-neck-tick/README.md) · [四场景同步慢放](../../records/reports/rise-neck-tick/wait.mp4) · [头部间隙分解](../../records/reports/rise-neck-tick/response.png) · [固定电机输入](../../records/reports/rise-motor-replay/README.md) · [脚部接触复核](../../records/reports/stand-contact-refresh/README.md)

### 统一等3拍的跨场景复验

统一等3拍只在677号重复改善，297号高载丢失原先通过的一遍。固定两拍关节目标后，四遍中仍有一遍在第350步头部接触。保留已验收控制和权重，续训与实机暂停。

677号原载荷分档为1拍，两遍各合格0拍，设为3拍后两遍均合格150拍。297号低载与439号四遍均合格150拍。297号高载原分档为4拍，两遍分别合格150和0拍，统一3拍后均为0拍。逐遍交换规则重算，297号高载第350步都因倾角超过19°需要继续等待。另做四次固定指令重放，先出现约束力和躯干速度差异，再出现执行器输入差异。

电脑端复用六组轨迹，分别把转速、重力方向或整包惯性读数推迟20ms。转速延迟多出一次误确认。重力方向延迟会改变48次原交接中4次的当拍判断。四种读法在5376个连续150拍的三项检查中均与原实测判断一致。

[统一3拍同步慢放](../../records/reports/rise-wait-transfer/wait.mp4) · [四份快照的成绩](../../records/reports/rise-wait-transfer/README.md) · [297号头部间隙](../../records/reports/rise-contact-split/clearance.png) · [固定指令复查](../../records/reports/rise-contact-split/README.md) · [惯性延迟](../../records/reports/stand-imu-shift/README.md)

### 677号提前20ms接手

677号同一快照把最短等待从4拍改为3拍，交接提前20ms。第401至550步两遍均合格150拍，同轮4拍参照分别合格149和148拍。固定8例与九动作仍需全批复验，保留原控制和权重，续训与实机暂停。

第354步两遍实收右膝目标差都约为0.04444rad，第356步躯干角速度分量差超过0.05rad/s。第401步3拍组实测转速为0.256和0.254rad/s，4拍组为1.226和1.880rad/s。上次采用倾角条件的16条记录中，统一等3拍会改变4条的交接决定，包括原本通过的297号甲组。

[677号同步慢放](../../records/reports/rise-wait-third/wait.mp4) · [实测与观测转速](../../records/reports/rise-wait-third/rates.png) · [提前一拍对照](../../records/reports/rise-wait-third/README.md) · [四份快照复核](../../records/reports/rise-wait-pair/README.md)

### 同一快照两次起身能否重复

第175步六组复验中，按支撑等待两遍共同恢复439号，增加倾角条件后两遍共同恢复0例。两套四姿态通过率保持。保留原控制与权重，续训和实机暂停。

[六组交接复核](../../records/reports/rise-wait-floor/README.md) · [甲组同步慢放](../../records/reports/rise-wait-floor/rise.mp4) · [乙组同步慢放](../../records/reports/rise-wait-floor/watch-rise.mp4) · [等待时间和合格拍数](../../records/reports/rise-wait-floor/timing.png)

**电脑端迁移。** [单脚接触复查](../../records/reports/stand-foot-history/README.md)中，297号第408步已经卸载左脚，前两拍仍然双脚接触。扩大到六组896例后，连续确认并检查惯性读数的5376个窗口与仿真接触、转速和倾角三项判断一致，逐拍仍有2次错误确认和5次漏确认。详见[全批支撑判断](../../records/reports/stand-foot-batch/README.md)。[三槽回退演练](../../records/reports/slot-runtime-recovery/README.md)中，只恢复原厂文件时旧推理对象继续沿用先前模型。重新加载后3150个关节请求值与原厂参考逐项一致。实机仍暂停。

### 677号为什么第二遍差两拍

[临界区渐增修正](../../records/reports/rise-switch-response/README.md)使677号两遍分别合格131和148拍。改为[只在两路都延迟时渐增](../../records/reports/rise-lag-pair/README.md)，第353步同一快照下两遍原控制均为0拍，候选分别为150和148拍。第二遍第406、408步左脚接触标志为0。载荷显示取自刷新后的状态，评分取自此前的接触记录。保持每拍均需合格的要求。

**名单更正。** 此前四轮局部对照把重点观察组误称为固定8例。正式8例中只有223、297、439、677号闭环运行，只有677号实际应用修正。152、176、404、428号仅回放，346号单列观察。保留原权重。参见当时的[第175步全批交接](../../records/reports/rise-support-delay/README.md)。

[正式名单与覆盖范围](../../records/reports/rise-roster-audit/README.md) · [六组同步慢放](../../records/reports/rise-switch-response/handoff.mp4) · [按延迟修正的同步慢放](../../records/reports/rise-lag-pair/handoff.mp4) · [第406、408步接触与载荷](../../records/reports/rise-lag-pair/contact.png)

### 677号站起后为什么还差一拍

465号第376步左踝和第378步头部侧倾的目标偏差主要来自角速度外推。将送给控制器的角速度预测增量减半后，离线48组中37组误差缩小、11组保持原输入。随后在GPU中分别恢复两批仿真，原权重、限速和持稳要求保持不变。

第349步同快照对照中，双路都滞后才考虑预测的方案恢复677号。改到第353步首次应用前重新保存状态，双路方案在677号通过149/150拍，唯一失分是第407步左脚失去接触。增加仅角速度滞后时的处理后，分路方案下观察组346号合格150拍，677号为0拍。各轮只统计局部持稳。保持现有权重，续训和实机暂停。

[第353步同状态复核](../../records/reports/rise-gyro-fork/README.md) · [四组同步慢放](../../records/reports/rise-gyro-fork/handoff.mp4) · [677号载荷曲线](../../records/reports/rise-gyro-fork/timing.png) · [第349步三组对照](../../records/reports/rise-gyro-trial/README.md) · [关节误差分解](../../records/reports/rise-prediction-axes/README.md)

### 哪些时刻适合向前预测一拍

先检查同一角速度轴是否连续两次同向变化且都超过0.12rad/s，再要求预测前后对倾角增减的判断一致。原窗口中677号两段共16组的触发拍目标误差均缩小，465号末段8组保持原输入。

向前复查465号第355至395步，24组中18组改善，3组保持，2组误差区间重叠，1组误差增加。第376步角速度预测更接近参考，关节目标误差却增大，左踝差异最突出。保留原控制。以上均为固定状态离线复查。

[预测条件与误差分解](../../records/reports/rise-prediction-gate/README.md) · [465号关节误差图](../../records/reports/rise-prediction-gate/gate.png) · [扩展窗口逐次结果](../../records/reports/rise-prediction-gate/extra-windows.csv)

### 关节指令是在失稳之前变化的吗

297号第3组限幅在第397步只换重力方向，14个模型输出都有变化，限速后只剩右髋偏航和头部俯仰。第398步右脚载荷归零，躯干总角速度从0.963升至1.058rad/s。677号原控制首遍在第398步对齐角速度时左膝目标相差0.08rad，但头部上一拍已经受力。8次回放中，覆盖第401步的连续超速均始于第369步。

只用两拍观测同时外推重力与角速度，677号第352至368步的指令误差缩小，但新增2次方向误判。465号第396至400步的8次回放中，14关节平均绝对目标误差均值从2.303增至5.985mrad。运动和噪声的影响见上方误差分解。此次为固定状态离线复查，训练和实机保持暂停。

[关节目标与失稳时间](../../records/reports/rise-policy-input/README.md) · [同步曲线](../../records/reports/rise-policy-input/response.png) · [双路外推逐次结果](../../records/reports/rise-policy-input/pair.csv)

### 297号和677号的观测误差来自哪里

第397步，297号第3组右髋限幅后实际正在回正，倾角变化率为−7.97°/s。原观测推算为+5.71°/s，单换重力真值为−11.05°/s，单换角速度真值为+8.00°/s。677号在第396至400步的角速度比重力旧20ms。两项均来自仿真记录。

同一批455个时刻中，原观测误判68次，五拍重力估计误判42次，另用两脚最低点等高估计误判33次。等高估计在439号双脚接触时新增1次误判。保留原控制。关节响应见上方对照。

[方向与采样时间](../../records/reports/rise-tilt-direction/README.md) · [第397步对照图](../../records/reports/rise-sole-tilt/direction.png) · [脚底几何与误差范围](../../records/reports/rise-sole-tilt/README.md)

### 站稳之前能从哪些信号看出差别

297号右髋限幅后，第1、2组在第401步前各持续双脚承重608和572ms。第1组末段转速峰值低于两遍原控制，第2组高于两遍原控制。5批51条开发轨迹中，评分前5拍的平均倾角在每批都与末段峰值和超速拍数正相关，但只判对本轮4组中的3组。第3组第397步出现观测与实际回正方向相反的情况。保留已验收方案。

电脑端另用9条起身轨迹复查头部接触。每20ms更新一次姿态、按舵机刻度取整、以较高脚底为参照，按编号轮流留出并用另外两个编号设阈值，39个接触时刻中9次被误判离地。保持原接触保护。本次仅读取存档，未运行新训练或连接实机。

[末段支撑与转速](../../records/reports/rise-support-tail/README.md) · [同步慢放](../../records/reports/rise-hip-trial/trial.mp4) · [支撑时长对照](../../records/reports/rise-support-tail/support.png) · [头部接触复核](../../records/reports/stand-sole-reference/README.md) · [两种输入的间隙图](../../records/reports/stand-sole-reference/gap.png)

### 为什么要看左脚的承重位置

对齐第362步后的56ms。4组中每路左脚都有4个受力点。第1、2、4组右髋限幅后，左脚远侧比两遍原控制晚4ms承重，压力中心相对质心的Y坐标小约28mm。随后一次求解，躯干总角速度相对原控制均值的差增加约0.041至0.045rad/s，主要来自整机绕水平两轴的角动量变化。第3组远侧同步承重，速率差变化约−0.0008rad/s。第1、2组的末段峰值变化方向相反，继续按末段实际表现寻找改动依据。

[远侧承重对照图](../../records/reports/rise-hip-momentum/contact.png) · [角动量分解与复算](../../records/reports/rise-hip-momentum/README.md)

### 限制右髋侧摆能否让297号站稳

第365步前44ms，297号右髋侧摆速度已超过0.30rad/s，再过104ms左脚首次零载。按同一步号和控制器接手后的时间分别对齐，297号第362步右髋侧摆目标增量都高于3个仰卧成功例的范围。

从第362步同组快照分三路，保留两遍原控制，只把当拍右髋侧摆正向增量上限从0.04降到0.02rad。4组都在8ms测到右髋减速，40ms开始出现躯干总角速度变化方向不一致。第401至420步各组分别合格13、0、6、11拍，连续20拍合格0/4组。保留现用控制，学习更新0次。

[髋部动作顺序](../../records/reports/rise-hip-order/README.md) · [三路同步慢放](../../records/reports/rise-hip-trial/trial.mp4) · [前80ms载荷和转速](../../records/reports/rise-hip-trial/early.png) · [末段评分曲线](../../records/reports/rise-hip-trial/speed.png) · [对照结果与复算](../../records/reports/rise-hip-trial/README.md)

### 达到触发条件后右髋有没有执行

8个快照逐4ms补录，右髋均在4ms出现力矩差，8ms测出角速度差。随后把右髋触发转速从−0.60提前到+0.30rad/s，4次都在第392步遇到每拍限速，实际调整0次。保留余量不足时的调整机会后，4次均在第393步下发−0.02rad。第401至420步分别合格11、4、6和4拍，均未连续合格20拍。保持原方案。

此前左髋试验的4次重复中，297号在第365步已出现左髋偏航和右髋侧摆的差异。与167、223和465号的12条同姿态成功轨迹比较，持续转得更快的起点按接手时刻对齐为第369步，按同一步号为第371步。髋部运动与支撑的先后关系见上方复查。

[执行器响应](../../records/reports/rise-right-pitch-drive/README.md) · [阈值对照](../../records/reports/rise-turn-clock/README.md) · [等待余量的慢放](../../records/reports/rise-turn-room/room.mp4) · [评分与复算](../../records/reports/rise-turn-room/README.md) · [两种时钟对齐图](../../records/reports/rise-turn-room/peer.png)

### 右髋减小一拍后能慢多久

297号从同一第349步快照恢复4次，每次分别取早晚两个起点。每个起点均有两遍对照，调整组只在第一拍把右髋俯仰目标减小0.02rad。早触发60ms时，首次和补录各有4/4个起点绕竖直轴转得更慢。200ms时分别只有2/4和1/4仍明确减速。首次24条短轨迹在第401步起的观测范围内均有总转速超过1rad/s的记录。

补录的第1次早触发和第2次晚触发中，右脚仍有载荷，脚底远端却晚4ms接地。前者主要在60至140ms积累高差，后者在接地前40ms高差还在增加。两例前60ms的执行器输出见上方复查。

[同状态对照](../../records/reports/rise-right-pitch-response/README.md) · [同步慢放](../../records/reports/rise-right-pitch-response/response.mp4) · [整机与关节分解](../../records/reports/rise-right-pitch-momentum/README.md) · [接触分布图](../../records/reports/rise-right-pitch-impulse/impulse.png) · [4ms复查](../../records/reports/rise-right-pitch-impulse/README.md)

### 第349步同状态的左髋对照

297号从左髋指令改变前的同一状态运行，首次两遍原控制和候选末段合格0、0、145拍。另做4对重复试验，原控制分别合格0、0、129、0拍，候选合格142、143、136、139拍。两组重复试验均为0/4次达到150拍。候选39拍转速超限中，35拍仅看绕竖直轴转速的绝对值已超过1rad/s。当前右髋反馈取另一方向的转速。右髋响应方向见上面的单拍对照。

[首次对照](../../records/reports/rise-pitch-fork/README.md) · [同步慢放](../../records/reports/rise-pitch-fork/fork.mp4) · [重复试验](../../records/reports/rise-pitch-repeat/README.md) · [四对评分](../../records/reports/rise-pitch-repeat/repeat.png) · [转速方向](../../records/reports/rise-pitch-repeat/feedback.png)

### 297号第409步还有左脚载荷吗

第409步刷新后左脚有3个接触点，载荷约为体重的15.7%。只在原轨迹上替换接触读数，297号末段合格数从143变为144拍，仍有6拍转速超限。三组最终通过名单均保持。后续对照从第349步保存的完整状态开始。

[接触时刻复查](../../records/reports/rise-contact-clock/README.md) · [双脚载荷和转速](../../records/reports/rise-contact-clock/clock.png) · [逐例对照](../../records/reports/rise-contact-clock/scenes.csv)

### 左髋只改一拍后，297号还差哪几拍

[重建左髋目标](../../records/reports/rise-pitch-delivery/README.md)后，从第175步同一快照运行两遍原控制和一组左髋单拍候选。标称摩擦下，按时起身、末段持稳和滚翻准入三项均过的分别为888、886、885例，每组896例。297号在最后150拍合格143拍，6拍转速超限、1拍左脚接触判定失分。固定8例共同恢复0例，两套姿态中的右侧卧和仰卧通过数都低于原控制较高值。保留已验收方案，学习更新为0。

[三组结果与复查](../../records/reports/rise-pitch-guard/README.md) · [起身慢放](../../records/reports/rise-pitch-guard/rise.mp4) · [额外观察慢放](../../records/reports/rise-pitch-guard/watch-rise.mp4) · [转速与逐拍评分](../../records/reports/rise-pitch-guard/hold.png)

电脑端另用1778次滚翻入口检查[脚底相对运动](../../records/reports/roll-sole-motion/README.md)。理想角度下，增加变化量限制后与原判据同步切换的例数从1724降到1706。893号仍提前180ms，17号到原切换时只积累99拍。保留原接触保护。

### 交接后先变的是哪个关节

677号两条候选轨迹都在第353步交接。第363步足底载荷差短暂增大，第384步右膝目标差达到0.068rad，但直到第401步，右膝实测角差最大仅0.036rad。第395步躯干转速差达到0.917rad/s。现有轨迹不足以把转速变化归因于右膝。

[交接后49拍](../../records/reports/rise-after-transfer/transfer.png) · [配对方法和结论](../../records/reports/rise-after-transfer/README.md) · [同侧膝角复查](../../records/reports/rise-after-transfer/orders.csv)

### 固定整批输入的起身复查

**固定整批目标后，677号两遍在第204步的右脚承重过程相同。** 第一次求解时约为体重的12%，之后4次均为0。297号与439号仍出现右脚承重差异。现有证据支持继续检查交接后的躯干转速。 [载荷和转速曲线](../../records/reports/rise-fixed-input/loads.png) · [固定输入报告](../../records/reports/rise-fixed-input/README.md)

### 从左膝角到站稳

**保留已验收方案，续训和实机暂停。** [交接计时对照](../../records/reports/rise-knee-clock/README.md)使用种子1257、摩擦系数1.0和第175步同一快照。原控制首次符合条件就交接，候选至少等1拍，左膝达到0.705rad或等满4拍后，满足全部原条件才交接。两遍原控制各通过887/896例，候选889/896例。此处统计按时起身、最后150拍持续站稳和第600步滚翻准入三项全过。

请求姿态和实际落地姿态各四组均保持通过率。固定8例中，两遍原控制各通过6例，候选通过7例。两遍原控制共同失分的只有677号，候选也未恢复它。297号与439号各有一遍原控制通过，均不计入共同恢复。因此共同恢复0例，要求至少2例。

[第353步交接的两条轨迹](../../records/reports/rise-knee-clock/same-entry.png)中，677号在第204步右脚接触已不同，目标角在第300步才首次不同。第401步，按支撑等待与按膝角等待的躯干转速分别为0.813和2.867rad/s。另做的[读数延迟复查](../../records/reports/rise-knee-clock/sensitivity.csv)显示，膝角晚20ms使8次交接中2次在原交接拍仍需等待。

[三例同步慢放](../../records/reports/rise-knee-clock/rise.mp4) · [另外三例慢放](../../records/reports/rise-knee-clock/watch-rise.mp4) · [逐拍站稳曲线](../../records/reports/rise-knee-clock/hold.png) · [滚翻第632步接地复查](../../records/reports/handoff-path-origin/README.md)

### 标称摩擦下的九动作复验

**保留原方案，暂不续训。** [按支撑等待的两遍全程](../../records/reports/support-delay-route/README.md)使用开发种子1257和摩擦系数1.0。首遍滚翻通过882例，左转组仅121/128例获准进入末段，提前结束。复遍滚翻通过878例，全程完成876/896例，七组均达到要求。只有复遍通过。

首遍左转组有5例没进入滚翻，774号和885号的有效转角分别为326.76°和329.19°。677号初筛站稳150拍，全程两遍都为0拍。首遍等待时第348步倾角超限，随后3拍头部接地。[读数复查](../../records/reports/support-delay-margin/README.md)显示，模拟载荷偏差和单拍延迟均未改变677号的等待分档。

[四例起身慢放](../../records/reports/support-delay-route/rise.mp4) · [三例滚翻慢放](../../records/reports/support-delay-route/roll.mp4) · [有效转角](../../records/reports/support-delay-route/roll.png) · [速度误差](../../records/reports/support-delay-route/tracking.csv)

### 交接时多等几拍

[交接前5拍的载荷](../../records/reports/rise-readiness-signal/README.md)能区分历史对照里439号和677号的支撑状态。首次允许交接时，若两脚在这5拍始终各承担至少40%的体重，至少等4拍，否则至少等1拍。每拍20ms，交接时重新检查原条件。

[第175步同快照对照](../../records/reports/rise-support-delay/README.md)中，原控制甲、乙、候选通过起身、持稳和滚翻准入的数量分别为887、886、888例，每组896例。固定8例从两遍各5例到7例，439号和677号共同恢复，297号仍未通过。固定组外346号新增失分。两套四姿态达到要求，权重保持不变。

[起身同步慢放](../../records/reports/rise-support-delay/rise.mp4) · [346号等三例慢放](../../records/reports/rise-support-delay/watch-rise.mp4) · [转速与合格拍数](../../records/reports/rise-support-delay/hold.png) · [第401步对照](../../records/reports/rise-support-delay/step-401.png)

### 估计姿态能区分头部接触吗

[电脑端反馈对照](../../records/reports/stand-feedback-sensitivity/README.md)复算了9条历史轨迹。62拍交接窗口中，基准漏报6/39拍、误报7/23拍。只给俯仰估计增加0.1°会将全部23拍离地误判为接触。减少0.1°则漏掉全部39拍接触。这里的角度偏差是合成试验条件。保留原仿真接触保护。

[原厂姿态融合离线复查](../../records/reports/stand-fusion-reference/README.md)中，10ms回包但隔次重复惯性时间戳的结果与20ms更新相同。在理想重力方向输入、当前关节刻度条件下，两组在交接窗口均漏报19/39拍、误报12/23拍。该对照单独评估更新频率。

### 固定8例与起身交接时机

**保留当前权重和验收条件。** [历史共同恢复复查](../../records/reports/rise-gate-coverage/README.md)逐批核对了14份记录。13份有候选，其中9份有至少2例被两遍原控制共同漏掉。每批实际共同恢复至多1例。677号在11份候选记录中共同失分，439号和297号各有7份。据此选择交接前的双脚载荷做对照。

[三组转速曲线](../../records/reports/rise-gate-coverage/transfer.png)显示，推迟交接的两种方案都让439号连续站稳150拍，677号却在第401、402步超速。早期腿部补偿减半后，677号连续站稳150拍，167号和465号又失分。不同批次的成功例分别记录。

[足底力矩复查](../../records/reports/rise-ground-torque/README.md)中，439号原位置两遍的右脚负向角冲量均大于左脚。[第391步右髋侧摆对照](../../records/reports/rise-right-roll-pulse/README.md)在第一份快照中改变目标0.02rad，20ms后实测角仅相差约0.0000077rad，第二份快照没有触发。两份都未满足扩展条件。

[六组慢放](../../records/reports/rise-right-roll-pulse/right-hip.mp4) · [第401步截图](../../records/reports/rise-right-roll-pulse/step-401.png) · [左右脚力矩](../../records/reports/rise-ground-torque/force.png) · [逐批判定](../../records/reports/rise-gate-coverage/summary.csv)

<details>
<summary>首拍复核、速度跟踪与起身对照</summary>

### 什么时候开始转动

[起身转速曲线](../../records/reports/rise-rotation-window/rotation.png)与[逐拍对照](../../records/reports/rise-rotation-window/README.md)显示，移近原点后，439号两遍都在第401步前持续转动，677号两遍的总角速度则在评分开始后第407和409步才首次超限。原位置的677号两遍分别只有0拍和1拍超速。接下来回到原位置核对脚底切向力和绕竖直轴的力矩。

### 左脚短暂接住后能否持续承重

**保留现有控制和权重。** [677号单拍左踝对照](../../records/reports/rise-ankle-increment/README.md)在第353步只减少0.001rad。移近原点后，候选第358步的左脚载荷由两遍原控制的零提高到0.520倍体重，16ms后再次低于门槛。90次求解中双足达标次数依次为88、87、88，候选与原控制较好的一遍持平。[载荷曲线](../../records/reports/rise-ankle-increment/curve.png)和[逐例结果](../../records/reports/rise-ankle-increment/results.csv)可复查这个差别。

[接触点复查](../../records/reports/rise-native-head/README.md)和[平面位置对照](../../records/reports/rise-plane-shift/README.md)发现，临界接触对水平位置敏感。[固定指令重复试验](../../records/reports/rise-shift-repeat/README.md)中，两位置各比较4160次，移近原点后头部受力有无不一致的次数由104降到0。换成[实时反馈控制](../../records/reports/rise-shift-feedback/README.md)后，第401至550步连续站稳的固定8例在原位置为6例、5例，移近后为6例、6例。223号改善，677号合格拍数减少。原坐标和完整验收规则保持。

[四遍同步慢放](../../records/reports/rise-shift-feedback/standing.mp4) · [第401步截图](../../records/reports/rise-shift-feedback/step-401.png) · [首次差异与转速分解](../../records/reports/rise-shift-onset/README.md)

### 头部接触与左髋限速复查

[关键曲线](../../records/reports/rise-head-boundary/jaw.png)和[逐帧复查](../../records/reports/rise-head-boundary/README.md)显示，297号152ms和439号40ms出现了3帧网格间隙与求解承重不一致的情况。234个决策时刻的接触标志都与实际受力有无对应。677号三组均在第350至371步连续22拍达到左髋俯仰限速。保留接触判据和限速。

### 单独改变左髋俯仰，能否帮助站稳

**三组均通过887/896例，保留原控制和权重。** 固定8例中，原控制甲通过5例，乙通过7例，候选通过6例。两遍原控制共同失分的只有677号，候选也在这例失分。共同恢复0例，要求至少2例。两种四姿态统计均保持。本次只验收到第600步滚翻准入。

[上轮膝踝响应](../../records/reports/rise-pitch-spill/README.md)显示，只改模型输入会同时影响多个关节。本次沿用同一第342步快照，只采用新推理中的左髋俯仰。在677号，24拍中只有前两拍改变了实际下发角。其余22拍两种请求都达到同一单拍限速。297、439号两遍原控制的头部载荷在候选改动前已经分开。

[本次试验报告](../../records/reports/rise-pitch-only/README.md) · [三组同步慢放](../../records/reports/rise-pitch-only/rise.mp4) · [第401步截图](../../records/reports/rise-pitch-only/step-401.png) · [载荷与下发角](../../records/reports/rise-pitch-only/support.png) · [两套姿态统计](../../records/reports/rise-pitch-only/postures.csv)

[状态包时间戳复查](../../records/reports/stand-packet-clock/README.md)用3132个合成包检查时间对齐。模拟采样早于打包12ms、传输4ms的条件下，62个交接窗口采样中有45个出现接触判断分歧。保留原接触保护。

### 左髋动作记忆与起身结果

**候选共通过887/896例，固定8例共同恢复0例，要求至少2例。** 同一第342步快照的两遍原控制分别有885、886例通过按时起身、末段连续站稳和滚翻准入。候选保持了请求姿态和实际落地姿态两套通过率，多恢复了固定名单外的346号。297、439、677号的末段合格拍数仍均为0/150。保留已验收控制与权重。

唯一输入改动是在站立交接后的24拍，用上次已下发的左髋俯仰目标替代模型原请求的动作记忆。8例中7例首次改动时，变化最大的电机目标是左膝。297、439、677号在24拍内的最大目标差均出现在踝关节。

[联合结果与复查](../../records/reports/rise-pitch-memory/README.md) · [三组慢放](../../records/reports/rise-pitch-memory/rise.mp4) · [第401步截图](../../records/reports/rise-pitch-memory/step-401.png) · [左髋请求、下发与实测曲线](../../records/reports/rise-pitch-memory/pitch.png) · [分姿态统计](../../records/reports/rise-pitch-memory/postures.csv)

### 头部接触与交接输入

[接触刷新复查](../../records/reports/rise-contact-refresh/README.md)核对了783组读数。接触力按积分前的姿态求解，随后身体运动4ms，控制器在新姿态下读取刷新后的接触标志。297号第351步，原控制甲的头部最低点距地面−0.25μm，乙为+2.28μm。两遍选择了不同的交接时刻。

[固定输入复算](../../records/reports/rise-pitch-feedback/README.md)只替换左髋俯仰的上一拍动作记忆。24条轨迹中23条的平均请求偏差变小。600拍中，154拍的左髋目标改变超过0.00002rad。[电脑端角速度补偿](../../records/reports/stand-contact-timing/README.md)在12ms延迟假设下减少误报，但交接窗口内39个有接触的时刻漏掉26个。继续使用原接触保护。

**连续三拍读到头部离地，仍有7/8个候选交接窗口出现短暂受力。** 从第342步同一快照复跑，原控制甲、乙和三拍候选同时通过按时起身、末段站稳、滚翻准入的分别为886、887、886例，每组896例。固定8例中共同恢复0例，要求至少2例。按请求和实际落地统计的仰卧起身均比原控制乙少1例。保留原控制和权重。

297号在原控制乙中站稳149/150拍。第428步双脚仍有载荷、头部已卸载，躯干角速率达到1.269rad/s，超过1rad/s。第427至428步的竖轴转速增量为0.369rad/s，整机角动量项占0.352rad/s。见[转动分解和逐步复查](../../records/reports/rise-turn-at-428/README.md)及[交接和转速曲线](../../records/reports/rise-turn-at-428/turn.png)。对齐297号第351步和677号第345步，核对求解结束到控制器取数之间接触数据的刷新顺序，用439号复核。区分同一步的采样差和物理轨迹差，再决定单项对照。

[交接前的差异](../../records/reports/rise-count-onset/README.md) · [三拍离地对照](../../records/reports/rise-head-free-streak/README.md) · [接触慢放](../../records/reports/rise-head-free-streak/contact.mp4) · [五例起身慢放](../../records/reports/rise-head-free-streak/rise.mp4) · [采样时刻复核](../../records/reports/stand-head-sampling/README.md)

**站立交接时只把关节转速换成整数读数，固定8例共同恢复1例，要求至少2例。** 以第341步同一快照复跑，原控制甲乙各887/896例通过起身、末段持稳和滚翻准入，量化组888/896例。两套四姿态按时起身率保持。439号站满150拍，但量化前的接手时刻已经不同。297号从146拍降到0拍，677号仍为0拍。继续保留现用方案，权重和实机状态不变。

上次双膝试验中，439号与677号都先出现持续转动，再出现左脚持续减载和头部受力。用四批96条交接轨迹复核，转动提示适合定位录像，仍会误报和漏报。

[转速量化闭环结果](../../records/reports/stand-velocity-counts/README.md) · [三组同步慢放](../../records/reports/stand-velocity-counts/rise.mp4) · [暂缓屈膝后的支撑](../../records/reports/rise-after-hold/README.md) · [对齐首次改动的慢放](../../records/reports/rise-after-hold/after.mp4) · [转动提示复核](../../records/reports/rise-spin-screen/README.md)

**双膝对照让346号站稳，固定8例共同恢复0例。** 从第341步同一快照恢复，候选仅在双膝连续反向运动且支撑满足条件时，暂缓一侧屈膝最多两拍。按时起身、末段站稳和滚翻准入同时通过的场景为原控制甲886/896、乙887/896、候选888/896。346号在固定名单外。名单内的439号和677号均收到修改，120ms后膝更直，但最后都没有站稳。两种姿态统计保持，恢复门槛仍差2例。保留原控制和权重，九动作复验与续训待起身达标，实机暂停。

电脑端已复算78400个关节目标。固定身体轨迹、让策略逐拍使用自己的历史输出时，10ms插值反馈晚读10ms，目标角相对及时读取的最大差值为0.040305rad。下一步在仿真中检查身体实际响应。

[膝和踝对高度的影响](../../records/reports/rise-knee-height/README.md) · [双膝对照结果](../../records/reports/rise-knee-balance/README.md) · [接手慢放](../../records/reports/rise-knee-balance/entry.mp4) · [同步全景](../../records/reports/rise-knee-balance/rise.mp4) · [转速反馈时序](../../records/reports/stand-feedback-period/README.md) · [模型包推理复查](../../records/reports/stand-packet-replay/README.md)

**保留原有线性混合，权重保持不变。** 从第341步同一快照恢复，只改变站立策略在25拍内接手的速度。按时起身、末段持稳与滚翻准入三项同时通过的场景为原控制甲889/896、乙887/896、平滑混合885/896。固定8例里两遍原控制共同失分的只有677号，候选没有恢复它，另失去167号和346号。两套仰卧成绩均下降，九动作全程复验和续训仍待起身通过。实机继续暂停。

按各自站立接手时刻对齐，前40ms内头部重新受力的轨迹，甲乙各0/8，候选7/8。电脑端对照原厂换算常数，假定速度取最近的整数计数时，16次结束等待中12次会提前20至80ms。现场数据仍待测量。

[交接前后载荷](../../records/reports/rise-support-return/README.md) · [平滑混合验收](../../records/reports/rise-blend-ramp/README.md) · [同步慢放](../../records/reports/rise-blend-ramp/entry.mp4) · [从角度估计转速](../../records/reports/stand-rate-estimate/README.md) · [原厂状态包复算](../../records/reports/stand-state-packet/README.md) · [舵机计数精度](../../records/reports/stand-servo-resolution/README.md)

**起身多等一拍，346号站稳，固定8例共同恢复0例。** 从第317步同一快照出发，候选只把提前结束等待的条件改成连续两拍达标。标称摩擦下，按时起身、末段持稳、滚翻准入三项同时通过的场景，原控制甲为884/896，乙为885/896，候选为886/896。两种姿态统计均保持。346号在固定组外，固定组要求至少共同恢复2例。保留现用控制和权重，尚未进入九动作复验，实机继续暂停。

8个实际改变指令的场景均在决定多等一拍的20ms后才收到不同目标。297号甲有147拍达标，候选为0拍。电脑端用观测关节角和重力方向估算头部是否离地，在原本16次交接中，5次时机一致、3次提前、8次遗漏。继续保留原有头部保护。

[等待条件](../../records/reports/rise-second-wait/README.md) · [同快照验收](../../records/reports/rise-wait-confirm/README.md) · [三组同步慢放](../../records/reports/rise-wait-confirm/rise.mp4) · [可用信号](../../records/reports/stand-observed-gates/README.md) · [头部高度差](../../records/reports/stand-head-clearance/README.md)

**两遍原控制均通过886/896例，共同通过885例。** 标称摩擦下，从第175步恢复同一快照，按时起身、末段持稳和滚翻准入三项同时计分。346号仅甲通过，465号仅乙通过。固定8例中，297、439、677号仍是两遍共同失分的场景。保留现用模型，未续训，实机继续暂停。

第176至220步，223、297、439、677号两遍关节目标完全一致。4ms后约束力和速度已出现微小差异，力矩随后分开。223号第203步两遍右脚接触标志不同，最后都站稳。电脑端从20条规划路径复算了16次站立交接。混合阶段5376个最终目标的最大绝对误差约0.00000197rad。载荷仍取自仿真。

[逐步求解复查](../../records/reports/rise-restore-steps/README.md) · [两遍原控制慢放](../../records/reports/rise-restore-steps/rise.mp4) · [223号载荷曲线](../../records/reports/rise-restore-steps/solver.png) · [如何计算关节目标](../../records/reports/stand-package-blend/README.md) · [重建交接时刻](../../records/reports/stand-package-rise/README.md)

**相同指令下，速度差先于接触差出现。** [交接前后的48条记录](../../records/reports/rise-blend-window/README.md)显示，现用控制通过的11条记录里，9条也曾在交接的前24拍快速旋转。223号现用甲与候选第176步已有微小速度差，第200步右脚接触标志不同，第300步下发目标才不同。[查看转速和载荷曲线](../../records/reports/rise-blend-window/timeline.png)

**双髋限制生效前，机身已经快速旋转。** 标称摩擦下，从第175步同一快照恢复，每组896例。按时起身、末段持稳、获准滚翻三项同时通过的数量，现用甲为885例，现用乙为886例，候选为884例。固定8例共同恢复0例。按请求和实际落地统计，仰卧按时起身率都下降。保留现用控制，暂缓续训，实机继续暂停。

223、297、439、677号首次实际改写指令比绕竖直轴转速首次超过1rad/s晚340至660ms。223号在改写前已与现用甲转向相反。另用1212个仿真采样点复查，双脚高度差在1mm内仍可能有一脚未承重。

[双髋限制对照](../../records/reports/rise-pitch-sum/README.md) · [同步慢放](../../records/reports/rise-pitch-sum/rise.mp4) · [倾角曲线](../../records/reports/rise-pitch-sum/tilt.png) · [677号旋转与卸载](../../records/reports/rise-return-axes/README.md) · [脚底高度与承重](../../records/reports/rise-support-gap/README.md)

**同一步交接也可能得到不同结果。** [6对现用控制的固定8例](../../records/reports/rise-late-window/README.md)共96条重复记录，67条通过起身、末段持稳和滚翻准入。其余29条中，25条在末段出现倾角超限，另4条都来自297号。下方成绩只覆盖起身至滚翻准入。

677号两遍原控制均在第353步交接。乙在第403至407步短暂达标，第408步再次超速，第415步左脚短暂卸载，第418步评分标志才记录到左脚断触。另一项[右髋侧摆短段对照](../../records/reports/rise-right-roll/README.md)实际改写9拍，右脚远侧接触时刻保持168ms，计分段仍超速两次。保留现用方案，尚未续训。实机继续暂停。

[两遍原控制慢放](../../records/reports/rise-late-window/comparison.mp4) · [逐步曲线](../../records/reports/rise-late-window/pair-677.png) · [4ms足底分析](../../records/reports/rise-right-edge/README.md) · [右髋对照慢放](../../records/reports/rise-right-roll/comparison.mp4)

**677号从第388步同一状态重放。** [左髋侧摆与偏航对照](../../records/reports/rise-yaw-fork/README.md)各跑两遍单独等待和一遍限速。六条轨迹第401、402步均超过1rad/s。两项改动都未采用。现用权重保持，尚未续训。

[逐4ms补录偏航实验](../../records/reports/rise-yaw-impulse/README.md)发现，第394步两遍等待组右脚各卸载4ms，限速组卸载12ms。第396步限速组的合力矩晚4ms转向制动。短段用于判断机制，固定8例共同恢复至少2例、请求姿态与实际落地姿态各四项保持、九动作复验等条件仍按原计划执行。

[六画面慢放](../../records/reports/rise-yaw-fork/comparison.mp4) · [20ms控制曲线](../../records/reports/rise-yaw-fork/comparison.png) · [4ms接触曲线](../../records/reports/rise-yaw-impulse/contact.png) · [整机角动量分解](../../records/reports/rise-yaw-momentum/README.md)

**左髋限速对照完成。** [四组同快照复查](../../records/reports/rise-hip-slew/README.md)中，原控制甲、乙、单独等待、等待加限速分别有888、887、885、888例同时通过按时起身、末段持稳和滚翻准入，每组896例。两套四姿态保持。固定8例中两遍原控制共同遗漏0例，本轮无法验证至少共同恢复2例。保留现用模型，续训待验收。

只有677号在第400和401步触发限速，末段150步中144步合格。两组在触发前右脚支撑已有明显差异。后续复查已在首次实际修改前另存快照。

[四组同步慢放](../../records/reports/rise-hip-slew/rise.mp4) · [载荷与转速](../../records/reports/rise-hip-slew/comparison.png) · [交接信号时刻](../../records/reports/rise-gate-timing/README.md) · [站立模型包复核](../../records/reports/stand-package-feedback/README.md)

**站立交接多等至少80ms，固定8例共同恢复1例，续训要求至少2例。** [标称摩擦同快照对照](../../records/reports/rise-entry-wait/README.md)中，两遍原控制分别有885/896和886/896例同时通过按时起身、末段持稳及滚翻准入，候选为888/896。请求姿态和实际落地姿态的四项通过率均保持。固定名单中只有439号计入共同恢复。保留现用方案。

677号第392步转速先超过1rad/s，第394步右脚载荷才降至零。第396步右脚重新受力，第401、402步仍因转速失分。[五条轨迹对齐](../../records/reports/rise-rebound-sequence/README.md)后，两条失分轨迹从交接后第30、31拍开始持续请求左髋正向侧摆。左膝随后沿原方向加速，躯干转速分别在第36、38拍越过1rad/s。

[三组同步慢放](../../records/reports/rise-entry-wait/rise.mp4) · [677号载荷与转速图](../../records/reports/rise-entry-wait/onset.png) · [左髋请求与实际动作](../../records/reports/rise-hip-request/README.md) · [单拍与五拍倾角比较](../../records/reports/rise-observed-tilt/README.md)

**站立交接对照完成，固定8例中确认共同恢复1例，要求至少2例。** [从交接时刻对齐18条轨迹](../../records/reports/rise-hold-alignment/README.md)后，只在原交接条件上增加仿真机身倾角≤15.5°的判断。[本轮对照](../../records/reports/rise-entry-tilt/README.md)两遍原控制各通过886/896，候选通过888/896，按时起身、末段连续持稳和滚翻准入同时计分。两套四姿态均保持。439号计入恢复，297号未触发，677号在第401和402步转速超限。保留现用方案，续训待验收。

[三组同步慢放](../../records/reports/rise-entry-tilt/rise.mp4) · [倾角、转速与持稳图](../../records/reports/rise-entry-tilt/hold.png) · [677号关节差异](../../records/reports/rise-late-rebound/README.md)

**刷新时也排列接触行，整体重复性提高，重点场景仍有波动。** [第176步刷新前后](../../records/reports/rise-refresh-trace/README.md)，297号和677号先出现约束力和加速度差异，电机输出差异随后出现。[独立重放到第300步](../../records/reports/rise-refresh-horizon/README.md)，转速差超过0.00002rad/s的场景由855/896降至712/896。297号和439号末步差异增大。保留现用求解方式和模型，继续按原标准评估起身。

**只在积分时排序，首拍改善在2.5秒后已很小。** [第175至300步固定动作复查](../../records/reports/rise-order-horizon/README.md)中，第176步转速差超出复查阈值的场景由192例降至26例，第300步由860例降至856例。297号和439号末步转速差增加。保留原求解和权重。

**排序后起身首拍的重复性提高。** [两组均重新生成计算图的复核](../../records/reports/rise-matched-graph/README.md)中，20ms时躯干角速度分量差超过0.00002rad/s的场景从206/896降至25/896。该数值只衡量两次重放之间的差异。保留已验收模型，续训待评估。

**第175步目标相同，第一次4ms物理更新后已有速度差异。** [历史六次输入核对](../../records/reports/rise-restore-boundary/README.md)和[两遍逐次求解记录](../../records/reports/rise-first-solver/README.md)显示，固定8例的492行约束输入可以逐项配对，行顺序及求解后力值仍有差别。

**旧补偿保留九成的候选未通过，继续使用原控制。** [标称摩擦同快照对照](../../records/reports/rise-memory-pair/README.md)中，原控制甲、乙及候选分别有886、887、883例通过起身、持稳与滚翻准入，共896例。[六次原控制复查](../../records/reports/rise-original-variance/README.md)发现最新一对共同遗漏的固定场景只有439号。下一步查第175至176步的求解过程。[297号和677号慢放](../../records/reports/rise-memory-pair/rise.mp4) · [167号和465号慢放](../../records/reports/rise-memory-pair/watch-rise.mp4)

**8ms模拟执行延迟下，九动作两遍完成883/896和876/896。** [294号起身慢放和成绩](../../records/reports/route-lag-full/README.md)、[325号左转慢放](../../records/reports/route-drive-tracking/turn325.mp4)与[相同场景的逐秒速度](../../records/reports/route-drive-tracking/README.md)显示，前进后15秒误差较大，左右平移前5秒误差较大。

**7.4V模拟供电下的两遍九动作都达标。** [完整成绩与四画面慢放](../../records/reports/route-supply-full/README.md)显示，低摩擦开发集两遍分别完成883/896和885/896。相对7.7V两遍均通过的场景，297号两遍起身受阻，325号两遍左转未完成。实机暂停。

**旧补偿保留九成通过固定历史复算。** [两种累计方式对照](../../records/reports/rise-integral-memory/README.md)覆盖30条路径、755拍。按原记录复算，297号与677号在首次允许跳过等待前均低于0.12rad。动态评分见旧补偿保留九成的同快照对照。

</details>

[七阶段进度与下一步](../current_goal.md) · [已验收的九动作完整录像](../../records/reports/standing-transfer-independent/README.md)

<details>
<summary>展开近阶段起身、滚翻与站立交接的证据</summary>

**起身后转速还会再升高。** [站立交接前后对照](../../records/reports/rise-entry-motion/README.md)显示，补偿减半后297号和677号从接手后第27和26拍起均连续10拍转速合格，随后又超限，最后一次分别在第409和391步。计分从第401步开始。

**465号和167号在不同阶段下调右踝目标。** [逐拍核对站立交接](../../records/reports/rise-ankle-blend/README.md)覆盖24次交接。465号第14拍仍处于交接期，167号第32拍已完全由站立策略控制。两处均能用站立请求和每拍0.04rad限速解释，保留原交接时间。

**677号第360、361步仍有双脚接触。** [即时接触与脚底网格复查](../../records/reports/rise-foot-return/README.md)核对了3096次单脚读数。原缓存标志有121次与即时标志不同。[465号右踝对照](../../records/reports/rise-outward-turn/README.md)显示，目标上调0.20rad后仍比实测角低0.0099rad。167、465号倾角重新超过15°分别早于双脚同时离地200ms和260ms。原评分保持。

**297号最后一次转速超限比677号晚18拍。** 其中14拍来自接手较晚，另外4拍来自接手后的调整。电脑端已核对三组GPU初态和[释放时的4ms、8ms执行延迟](../../records/reports/route-drive-release/README.md)。7.4V模拟供电组有831/896例在记录窗口内触及7.0V下限，整段成绩见供电测试。

[18条轨迹](../../records/reports/rise-yaw-window/README.md) · [供电与延迟预检](../../records/reports/route-drive-preflight/README.md) · [按时间读图](sim2real_learning_guide.md#站直后为什么还会扣分)

**早期腿部补偿减半只恢复了677号。** 标称摩擦下，从第175步同一快照重放，两遍原控制均有886/896例按时起身、连续持稳并获准滚翻，候选885/896。297号只在第403至409步转速超限。167号和465号原先通过，候选失稳。两种仰卧统计各少1例。保留原控制和权重。

[第一拍目标怎么算](../../records/reports/rise-feedback-start/README.md) · [逐组成绩](../../records/reports/rise-early-integral/README.md) · [三栏慢放](../../records/reports/rise-early-integral/rise.mp4) · [自己算一次左膝目标](sim2real_learning_guide.md#自己算一次左膝目标)

**脚底余量已做动态验证。** 同一第175步快照，两遍原控制通过886和887例，候选通过890例，共896例。这里要求按时起身、连续持稳并获准进入滚翻。218号和316号恢复，863号仍失稳。两套四姿态通过率保持，固定8例共同恢复0例。保留原控制，续训待评估。

[起身对照结果](../../records/reports/rise-nominal-resume/README.md) · [三栏慢放](../../records/reports/rise-nominal-resume/rise.mp4) · [跟着316号复查](sim2real_learning_guide.md#从规划通过到真正站起来) · [450号双脚载荷](../../records/reports/roll-transfer-450/README.md)

**右髋单项对照完成，保留原控制。** 标称摩擦首入口同快照重放，左转组准入从122、119例变为124、121例。候选乙距每组122例的要求差1例。两遍都准入的场景从868例变为866例。起身规划另作动态验证。

[右髋对照](../../records/reports/roll-nominal-hip/README.md) · [四栏慢放](../../records/reports/roll-nominal-hip/comparison.mp4) · [每毫秒的载荷](../../records/reports/roll-nominal-load/README.md) · [跟着85号复查](sim2real_learning_guide.md#为什么只差1ms接地结果就会不同)

**起身规划与滚翻接地已分开核对。** 同一批7份输入，两次原规划各通过1份，增加脚底余量后通过7份。动态起身待验证。标称摩擦下，左转组4例滚翻的首次接地差异在第623至625步。现用方案、验收线和训练状态保持不变。

[起身规划与曲线](../../records/reports/rise-tail-balance/README.md) · [滚翻接地图](../../records/reports/roll-nominal-pair/README.md) · [自己复算](sim2real_learning_guide.md#如何复查脚底高度和滚翻转角)

**标称摩擦回归完成，左转组未达到全程要求。** 已验收方案在摩擦系数1.0下首遍左转组只有120例准入，按规则停在第1125步。复遍总完成876/896例，左转组完成121/128例，297号在起身阶段失分。保留现用权重和原门槛。

[标称摩擦回归](../../records/reports/accepted-route-nominal/README.md) · [三栏起身慢放](../../records/reports/accepted-route-nominal/rise.mp4) · [当前使用的方案](../../records/reports/online-standing-transfer/README.md) · [调速候选全程结果](../../records/reports/walk-stance-route/README.md) · [起身三轴复查](../../records/reports/rise-trunk-axes/README.md) · [七阶段目标](../current_goal.md)

</details>

<details>
<summary>展开此前起身、滚翻与调速对照</summary>

**第8拍俯仰读数无法可靠预测站稳。** 在两条完整路线的43次在线接手中误报失稳16次，漏报8次。保留原控制。[三轴曲线与逐例结果](../../records/reports/rise-trunk-axes/README.md)

**站立策略输入已复算。** 左膝提前回落候选的404和439号在第19至20拍，躯干角速度对目标下调的贡献最大。第21至22拍两例均转为上拍动作记忆贡献最大。[五组输入与逐拍曲线](../../records/reports/rise-knee-inputs/README.md)

**左膝连续下调的起点已查到。** 404和439号候选在第24拍完全切入站立策略时，目标已经远低于限速允许的下发值。两例首次替换膝关节记忆分别在第33和32拍，影响出现在后段。[逐拍复查与曲线](../../records/reports/rise-knee-history/README.md)

**左膝提前回落对照完成。** 第330步同状态起身、持稳和滚翻准入联合通过数为原控制888/896、887/896，候选885/896。404和439号均触发，固定8例共同恢复0例。沿用已验收方案。电脑端已核对原厂240字节状态包和61维策略输入，均未含直接接触标志。

[四条原控制](../../records/reports/rise-pair-404/README.md) · [左膝提前回落](../../records/reports/rise-knee-reversal/README.md) · [三栏慢放](../../records/reports/rise-knee-reversal/handoff.mp4) · [原厂反馈](../../records/reports/board-support-audit/README.md)

**颈部首拍回升对照已完成。** 第330步同状态两遍原控制均通过886/896例，候选888/896例。新增的218、404号均未触发，实际调整的223、439、531号通过情况不变。原方案继续保留。另用1778次滚翻准入检查落地信号，仅用理想姿态和角速度会提前切换39次、额外切换34次。

[接手前后关节跟踪](../../records/reports/rise-tracking-pair/README.md) · [颈部首拍对照](../../records/reports/rise-neck-first/README.md) · [三栏慢放](../../records/reports/rise-neck-first/handoff.mp4) · [落地信号](../../records/reports/roll-support-signals/README.md) · [脚底高度差](../../records/reports/roll-sole-gap/README.md)

**新快照两遍原控制已经核验。** 从第330步恢复，起身、持稳和滚翻准入分别通过888/896和889/896例。只有531号结果不同。固定8例两遍都只漏439号，保留原权重，继续做轨迹复查。

[第330步同状态重放](../../records/reports/rise-route-replay/README.md) · [五组同步慢放](../../records/reports/rise-route-replay/handoff.mp4) · [第401步](../../records/reports/rise-route-replay/step401.png)

**起身接手时刻已逐拍核对。** 439号和672号最早在第344和345步允许接手。支撑复测中672号原控制首遍先等路径进度，再等头部离地和倾角达标，第349步接手。完整调速路线两遍都漏了404号和439号，现有第330步快照的两遍原控制只共同漏了677号。保留原门槛和权重。

[头部间隙与载荷复查](../../records/reports/rise-head-clearance/README.md) · [接手曲线](../../records/reports/rise-head-clearance/timing.png) · [完整路线接手对照](../../records/reports/rise-pair-transfer/README.md)

**已验收模型的滚翻短段扰动复核完成。** 分别测试左右侧扰、供电、摩擦和躯干附加质量。以进入滚翻的887例为分母，第815步前连续持稳100拍的场景数在附加39.89g时为870例，同快照两遍空载为867和866例。站立和右平移分组各少于空载较高值。附加质量是仿真假设，完整九动作仍按原条件验收。

[侧扰、供电与摩擦](../../records/reports/roll-factor-check/README.md) · [六画面慢放](../../records/reports/roll-factor-check/factors.mp4) · [躯干附加质量](../../records/reports/roll-center-mass/README.md) · [46号三栏慢放](../../records/reports/roll-center-mass/mass.mp4)

**起身接手时序和关节速度延迟已复查。** 439号候选第345至351步头部持续接地，第352步接手，第377步才首次改变左髋偏航目标。已验收方案的首入口闭环测试中，关节速度总延迟40ms时873例获准进入末段，原20ms两遍为867和876例。维持原方案。

[接手前逐拍复查](../../records/reports/rise-before-yaw/README.md) · [关节速度延迟](../../records/reports/roll-velocity-delay/README.md) · [同步慢放](../../records/reports/roll-velocity-delay/delay.mp4) · [时序曲线](../../records/reports/roll-velocity-delay/signals.png)

**九动作逐例核对、起身与滚翻切换对照完成。** 前进组两遍合计少完成1次，净差来自滚翻转角不足。两条路线共同进入末段的场景中，三个方向的速度误差均下降。左髋偏航调整后，起身并进入滚翻的联合通过数为887/896，原控制为889和888例。保留原方案。电脑端同一快照对照中，原落地条件比定时切换多2例在第815步前完成连续100拍持稳。

[前进组逐例核对](../../records/reports/route-prefix-audit/README.md) · [站立接手曲线](../../records/reports/rise-pair-transfer/README.md) · [左髋偏航对照](../../records/reports/standing-left-yaw/README.md) · [左髋慢放](../../records/reports/standing-left-yaw/handoff.mp4) · [切换前后支撑](../../records/reports/roll-switch-support/README.md) · [落地慢放](../../records/reports/roll-switch-support/support.mp4)

**第639步双髋调整复验完成，保留原方案。** 两个入口触发组的左髋转速都降低。首入口第643步接地由316和322例增加至328例，第二入口由两遍各329例变成328例。首入口全组到第700步转角达标875/889例，比原控制较高值少1例。

[滚翻转角分解](../../records/reports/roll-landing-balance/README.md) · [双髋单拍对照](../../records/reports/roll-hip-approach/README.md) · [同步慢放](../../records/reports/roll-hip-approach/support.mp4) · [接地与转角曲线](../../records/reports/roll-hip-approach/lost.png)

**第624步颈部单拍对照完成，保留原控制。** 增加0.02rad后，两个入口的前进组在第625步都多了1例接地。首入口到第670步转角达标879/889例，原控制为881和883例。第二入口达标876/888例，原控制为875和880例。两入口都没有保持原控制较高值。

[电机余量和受力](../../records/reports/roll-contact-margin/README.md) · [颈部单拍对照](../../records/reports/roll-neck-support-step/README.md) · [同步慢放](../../records/reports/roll-neck-support-step/support.mp4) · [分组统计](../../records/reports/roll-neck-support-step/summary.csv)

**起身、左转和滚翻切换复查完成。** 677号左髋在接手后第5拍已有负向偏差，第7或第9拍偏航速度绝对值超过1rad/s。325号两条路线第一秒都未抬脚，第二秒换脚表现不同。电脑端第685步同状态对照中，限制头部偏航后头部转速下降，但躯干前10拍的峰值转速中位数上升。两遍原控制和候选到第815步均持稳882/883例。保留原方案和权重。

[677号起身跟踪](../../records/reports/standing-hip-tracking/README.md) · [325号左转](../../records/reports/turn-left-launch/README.md) · [左转同步慢放](../../records/reports/turn-left-launch/launch.mp4) · [定时退出滚翻](../../records/reports/roll-timer-transfer/README.md) · [头部偏航限速](../../records/reports/roll-head-slew/README.md) · [切换慢放](../../records/reports/roll-head-slew/switch.mp4)

**第四阶段继续用已验收模型。** 站立接手时，验收接触标记与控制器载荷的读取时刻不同。仅调整读取时刻后，三项起身要求全部达标的计数从两遍原控制各888/896例变为889/896例，531号新增通过。请求左侧卧少1例，固定8例共同新增0例。前进组另有5条记录在滚翻转角阶段失分，均在第625步未接地。

[载荷读取时序](../../records/reports/standing-support-clock/README.md) · [起身单项对照](../../records/reports/standing-load-alignment/README.md) · [站立接手慢放](../../records/reports/standing-load-alignment/handoff.mp4) · [滚翻转角分析](../../records/reports/roll-forward-shortfall/README.md) · [94与461号同步慢放](../../records/reports/roll-forward-shortfall/matched.mp4)

**站立接手对照已复算。** 从同一份第330步快照恢复，按时持稳、末段持稳和滚翻准入三项均达标的场景数为原控制890/896、890/896，候选887/896。7次修正实际只改变了左踝，右踝已经达到每拍限速。固定8例共同新增0例，保留原控制和权重。

[439号接手分析](../../records/reports/rise-stance-handoff/README.md) · [双踝对照](../../records/reports/standing-pitch-brake/README.md) · [三栏慢放](../../records/reports/standing-pitch-brake/handoff.mp4) · [第100步存档与复读](../../records/reports/standing-release-state/README.md)

**九动作整段复验已完成，保留现用权重。** 开发种子1257、摩擦系数0.8。两遍完成880/896、877/896例，前进和左右平移的整段与稳态速度误差都下降。两遍合计，前进完成249例，原方案250例。仰卧按时持稳按请求姿态为438/448，原方案440/448。按实际落地姿态为1060/1070，原方案1063/1072。439号的起身接手已按四条轨迹对齐。

[整段报告](../../records/reports/walk-stance-route/README.md) · [速度曲线](../../records/reports/walk-stance-route/tracking.png) · [439号慢放](../../records/reports/walk-stance-route/rise-439.mp4) · [首遍录像](../../records/reports/walk-stance-route/selected-first.mp4) · [复遍录像](../../records/reports/walk-stance-route/selected-repeat.mp4)

**限制左转反馈输入后，两入口通过末段对照。** 第一秒后首次超过0.80就限幅。首入口325号实际改变32拍，完成左转。两入口分别完成882/896、876/896例。第二入口左转122例，刚好达到门槛。上述成绩取自第1125步快照。

[325号同步慢放](../../records/reports/turn-left-instant/turn.mp4) · [分组结果与复查](../../records/reports/turn-left-instant/README.md) · [整段协议](../../records/experiments/walk-stance-route/protocol.md)

**直接合并调速时，左转少通过1例。** 合并调整后，首入口完成881/896例，第二入口完成876/896例。三个方向的20秒整段和后15秒逐秒速度平均绝对误差都低于各自两遍原控制。首入口左转完成124例，原控制两遍分别为124和125例。按逐组较高值验收，325号已完成单项复查。

[逐秒曲线与复算](../../records/reports/walk-speed-retest/README.md) · [原控制与单项调整慢放](../../records/reports/walk-speed-retest/comparison.mp4) · [完整路线验收条件](../../records/experiments/walk-stance-route/protocol.md)

**电脑端换模检查。** 原厂进入滚翻后，腿部与头部滤波都保留上一拍的5%。按相同的自训练模型、三个场景各70拍复查，加载时设置与仿真目标的平均绝对差为4.369°，切到滚翻滤波后为3.928°。使用原厂计时和仿真接稳判据的退出条件仍有差异。去掉双脚接地条件，四遍3568条记录中有226条提前触发。[切换记录](../../records/reports/offline-slot-rehearsal/README.md) · [625号复查](../../records/reports/roll-contact-proxy/README.md)

**两份快照都通过了滚翻重复性验收。** 同一开发种子1257，每份快照采用896个场景各运行两遍。第650步后才满足双脚支撑等条件的场景，双髋偏移幅度从0.30减至0.15rad，持续100ms。首入口原控制有40例只通过一遍，候选为16例。第二入口从22例变为21例。这里统计滚翻后能否接续指令。权重保持不变，实机暂停。

[逐组结果与复查步骤](../../records/reports/roll-stance-amplitude/README.md) · [628号慢放](../../records/reports/roll-stance-amplitude/landing.mp4) · [速度复验条件](../../records/experiments/walk-speed-retest/protocol.md) · [传感器时序复查](../../records/reports/offline-slot-rehearsal/README.md)

**头部俯仰偏移延后后，转速下降，持续接地仍需改善。** 第624至627步电机电压已达到当时限值。给同一状态的头部俯仰目标加0.02rad，两个入口各17840次更新中，力矩分别只有0次和1次变化。延后5拍后，第632步向负方向转动的速度减小约0.10rad/s。首入口两遍准入合计1745例，仅一遍准入35例，验收要求分别为至少1755例和最多25例。保留已验收权重。206号和236号已分开复查。

[执行器响应曲线](../../records/reports/roll-pitch-response/README.md) · [延后触发对照](../../records/reports/roll-pitch-window/README.md) · [同步慢放](../../records/reports/roll-pitch-window/window.mp4)

**滚翻复验已检查两个入口，继续保留原九动作方案。** 首入口头部俯仰候选两遍准入1757例，25例结果不同。第二入口为1744例和38例，原控制为1754例和22例。实际转速和弱载时长未按预期改善。执行器复查见上方。调速复验和续训等待两个入口同时达标。实机暂停。

[头部俯仰与两个入口](../../records/reports/roll-head-load/README.md) · [关键慢放](../../records/reports/roll-head-load/examples.mp4) · [双踝支撑](../../records/reports/roll-ankle-support/README.md) · [77号控制步刷新](../../records/reports/roll-boundary-77/README.md) · [换模与回退](../../records/reports/offline-slot-rehearsal/README.md)

后续按[当前进度与目标](../current_goal.md)执行，以下对照按时间倒序保留。

**77号首拍差异来自接触求解，保留原控制。** 两遍原控制第1ms的接触约束行顺序与躯干角速度已经不同。只固定接触行顺序后，77号的速度差推迟到第21ms。排序甲前进组准入120/128，排序乙因196号在第697步触发头部保护而中止。滚翻重复性尚未达标，调速复验、续训和实机操作暂停。[接触顺序、有效转角与保护记录](../../records/reports/roll-solver-77/README.md)

**196号补录和右踝对照已完成，沿用原方案。** 上次第663步出现回转，第667步开始连续4拍超过1rad/s，双脚仍接地。本轮五次仿真均取得196号准入。只限制右踝目标后，两遍全组准入合计由1755变为1748，准入不一致的场景由25例增至34例，差异已在限幅前出现。滚翻重复性条件尚未满足，速度复验、续训与实机操作暂停。[196号落地、右踝对照及逐组准入](../../records/reports/roll-landing-196/README.md)

**保留已验收的原方案。** 从同一第600步快照重放，原控制两遍准入876、878例。只将第622至629步头部俯仰目标降低0.002rad，首遍准入867例，复遍196号在第700步触发5mm头部保护。775号短暂卸载的时机依旧影响有效转角。暂不重验调速方案或续训，实机暂停。[滚翻接触对照和196号保护帧](../../records/reports/roll-contact-775/README.md)

**速度跟踪分析。** 种子1257两遍开发轨迹中，沿指令方向累计的距离缺口有约89%发生在前进的最后15秒。左平移和右平移分别约72%和57%。两次入口分别测试前进内部终值0.135和平移输入幅值0.28，三方向稳态与整段误差均降低，逐组完成数保持。合并后从头仿真，首遍完成870/896，复遍在22.5秒因左转组准入121/128而停止。保留已验收的原控制与权重，暂不续训。[完整路线与滚翻接地复核](../../records/reports/walk-speed-route/README.md)·[逐秒速度与分段读数](../../records/reports/walk-speed-tracking/README.md)·[同状态对照方案](../../records/experiments/walk-speed-tracking/protocol.md)

**上一阶段低摩擦连续路线通过独立验收。** 摩擦系数0.8，每遍896例，每例42.5秒。[开发种子1257的两遍复验](../../records/reports/online-standing-transfer/README.md)分别完成865例和876例。保留原权重、右髋及滚翻控制，延后起身交接时的颈部回升。[独立种子2247](../../records/reports/standing-transfer-independent/README.md)完成869例。分组统计中，左平移125/128，其余六组各124/128。实机暂停。

[整段录像](../../records/reports/standing-transfer-independent/route.mp4)·[七组曲线](../../records/reports/standing-transfer-independent/route.png)·[姿态统计](../../records/reports/standing-transfer-independent/postures.csv)·[模型与恢复点核对](../../records/reports/standing-transfer-independent/model-review.json)

**此前的开发对照。** 开发种子1257、摩擦系数0.8，首遍42.5秒通过873/896。复遍在22.5秒的左转组准入为121/128，差1例。左转组4例在滚翻前失分，3例在滚翻或落地阶段失分。该次对照只用开发种子。实机暂停。[两遍录像和复算练习](../../records/reports/online-second-dwell-route/README.md)·[当前目标](../current_goal.md)

[右髋偏航目标对照与复查](../../records/reports/standing-right-hip-lead/README.md)中，三组都延后颈部回升。两遍原控制和候选分别有888、889和889例通过起身持稳与滚翻准入，每组896例。右髋限制实际改变5例的16拍。677号的目标领先量与偏航速度在相邻两拍分别满足条件，两者没有同时达标。固定8例共同新增0例，仰卧按时持稳比复遍少1例。完整路线继续使用延后颈部回升与原右髋控制，权重保持不变。

[延后颈部回升的三栏慢放与复算](../../records/reports/standing-transfer-repeatability/README.md)从同一第330步快照开始。两遍原控制分别有887和888例同时满足按时持稳、末段持稳和滚翻准入，候选为890/896。316号实际延后80ms后站稳3500ms，531号未触发，677号延后40ms后仍出现高速偏航。两种姿态口径均保持。固定8例三组都是7/8，共同新增0例。保持原权重。[偏航与双脚接触的先后顺序](../../records/reports/standing-yaw-onset/README.md)显示，677号候选第384步开始持续快速偏航，第403步才连续失去双脚接触。

[第330步同状态复验与4ms逐步检查](../../records/reports/online-handoff-snapshot/README.md)显示，首拍观测与目标相同，两遍原控制的末尾3秒站稳数仍为885/896和888/896。283、302、531号仅复遍通过。316、672、677号两遍均未通过。本次颈部对照另跑了两遍原控制，原始成绩分开记录。

接管后240ms内只增加超速扣分。三个种子各做一次配对更新，末尾3秒持稳数分别变化−2、+3、−7，每组1536个副本。继续使用父模型核验完整路线。[超速扣分、三栏慢放与复算](../../records/reports/getup-second-dwell-training/README.md)

</details>

|想知道什么|看这里|
|---|---|
|中断的滚翻怎样恢复|从第600步重跑至第1125步，后退和左转各差1例。[滚翻复验与慢放](../../records/reports/roll-midturn-neck-ablation-resume/README.md)·[暂停记录与复验条件](../../records/experiments/roll-midturn-neck-ablation/README.md)|
|早期右髋对照为何未进入续训|右髋位置补偿候选和两遍原控制在固定8例中都通过相同6例。共同新增0例，要求至少2例。[实际指令和慢放](../../records/reports/getup-standing-foot-bearing/README.md)|
|此前完整路线在哪里中断|低摩擦在线评估两遍都停在22.5秒。预分配的左转组尚差2例和1例完成起身、滚翻与站稳。[两遍逐项评分](../../records/reports/online-route-with-entry-receipts/README.md)|
|零基础先看哪个例子|在[三栏慢放](../../records/reports/getup-standing-foot-bearing/matched-pitch.mp4)看第一行176号，再在[逐场响应表](../../records/reports/getup-standing-foot-bearing/fixed-response.csv)查候选第一次改变右髋目标的步号。将它与[站稳条件表](../../records/reports/getup-standing-foot-bearing/terminal-components.csv)的首次失分步比较。|

## 此前的连续路线记录

摩擦0.8连续路线的三路滚翻落地为857、855及859/896，均在22.5秒七指令准入结束。四次同父权重原控制中有8个场景始终停在起身，优先验证髋膝能否在保持足底支撑的同时完成转正。该阶段未使用独立种子2247。[训练总计划](full_training_plan.md) · 三路短对照及原片〔本机归档〕<!-- ../../records/reports/nominal-skill-composition/low-friction-multi-entry-roll-bank/support-duration-paired-training/continuous-route/guarded-route/bilateral-ankle-and-failed-clearance-screen/README.md --> · [VS Code运行记录](../../records/training-current.md)

低摩擦滚翻实时关节偏移的三路同状态对照均为862/896按原330°及连续2秒持稳通过。候选实际触发12个场景，最大相对偏移0.117rad，无新增头部承重，恢复原评分0例。下一阶段核对更早的双足承重窗口。该阶段未使用独立种子2247。局部评分、关键帧和原片〔本机归档〕<!-- ../../records/reports/nominal-skill-composition/low-friction-roll-supported-landing/README.md#同状态实测与转角复算 -->

32ms重新承重两组各完成17次更新，候选105个奖励窗控制步中63步支付代价，累计0.288。种子1257同释放评估中，父策略、原奖励续训和32ms候选的实际右侧卧按时起身且持稳为147、149、147/150。三组均通过原四姿态门槛。原奖励续训右侧卧权重进入完整路线对照。配对训练、曲线、权重和原片〔本机归档〕<!-- ../../records/reports/nominal-skill-composition/low-friction-right-side-recovery/right-reloading-ppo/shorter-reload-dwell/README.md -->

低摩擦右侧卧的两次髋膝对照、原生4ms再次承重与局部重置已核验。原生4ms的3个实际右侧卧失分场景全部出现再次承重，151个成功场景均无触发。右侧卧两组各从同一策略、价值网络和Adam状态完成17次更新，候选的新增代价累计为零。续训使用正式PPO随机采样下的实际奖励暴露作为准入，低摩擦完整路线继续沿用原四姿态、滚翻和七指令标准。该阶段未使用独立种子2247。两次髋膝对照与12秒原片〔本机归档〕<!-- ../../records/reports/nominal-skill-composition/low-friction-right-side-recovery/README.md --> · 奖励配对、权重、曲线和原片〔本机归档〕<!-- ../../records/reports/nominal-skill-composition/low-friction-right-side-recovery/right-reloading-ppo/README.md -->

七个行走指令、四姿态起身和前滚翻均已有独立动作评分，标称42.5秒路线在独立种子2256通过872/896。摩擦0.8、种子1257的42.5秒前进输入候选通过863/896，前进组121/128和左转组121/128各距122/128的门槛差1个场景。[九类动作训练总计划](full_training_plan.md) · 低摩擦全路线前进输入对照〔本机归档〕<!-- ../../records/reports/nominal-skill-composition/low-friction-forward-input-route/README.md -->

训练采集种子1260提供881个足底摩擦0.8的起身后入口。两组各完成30次PPO更新，分别导出原奖励和承重转角奖励的训练权重。种子1257的同入口低摩擦开发对照中，两组训练滚翻落地持稳为860和865/896，原厂第一遍完成整条路线869/896。种子2246的独立验收止于22.5秒准入，实际右侧卧133/143、前进117/128和左转120/128为下一次开发核查的三个门槛。该阶段未使用独立种子2247。两组训练曲线、权重和完整原片〔本机归档〕<!-- ../../records/reports/nominal-skill-composition/low-friction-roll-native-load/paired-learning/README.md --> · 同入口开发结果〔本机归档〕<!-- ../../records/reports/nominal-skill-composition/low-friction-roll-native-load/continuous-route/README.md --> · 独立结果与阶段归因〔本机归档〕<!-- ../../records/reports/nominal-skill-composition/low-friction-roll-native-load/independent-route/README.md --> · [VS Code运行记录](../../records/training-current.md)

首次双足承重同状态对照已完成，较轻侧和较重侧髋膝调整各有0/4个主观察场景通过续训门槛。后续仰卧起身分析以实际持续头部载荷和卸载后的再承重为依据选择时窗，训练起点沿用足底摩擦分布阶段的权重与检查点。实机进入换模前先完成机械中位、IMU和原厂走停验收。髋膝支撑交接阶段报告〔本机归档〕<!-- ../../records/reports/getup-first-bilateral-load-transfer/README.md --> · 训练权重和恢复点〔本机归档〕<!-- ../../records/reports/getup-friction-exposure-ppo/README.md --> · [自训练策略换模与回退](../runbooks/xgo_duck_self_trained_policy_replacement.md) · [真机部署验收表](../runbooks/hardware_acceptance_checklist.md) · [当前目标与历史](../current_goal.md)

## 已有训练与评估

| 阶段 | 实测结果与用途 |
| --- | --- |
| 环境与导出 | 官方线速度跟踪奖励3.0与修改组3.3各训练5次迭代。两组导出后各核对1,000帧ONNX闭环，超差帧均为0。本次验证覆盖环境、训练和导出链路。[电脑端流程验证](../reports/pc_pipeline_validation.md) |
| 独立七指令 | 共同接口的独立留出中，站立、前进、后退、左转、右转、左平移和右平移各32/32。阶段验收矩阵〔本机归档〕<!-- ../../records/reports/stage-acceptance-matrix/README.md --> |
| 独立起身 | 四姿态独立留出总体2,983/3,072，实际右侧179/183。右侧相对两组参照分别净增4例和5例，总体相对两组分别少4例和5例。分姿态策略和默认回退随权重登记。门槛与证据核对〔本机归档〕<!-- ../../records/reports/getup-gate-clarification/README.md --> · [起身模型清单](../../artifacts/delivery/getup-simulation.json) |
| 独立前滚翻 | 官方前滚翻单动作的开发集和留出集各117/128。连续路线使用官方滚翻权重。阶段验收矩阵〔本机归档〕<!-- ../../records/reports/stage-acceptance-matrix/README.md --> |
| 标称连续动作 | 足底摩擦1.0、种子2256，首回合42.5秒。及时起身与持稳888/896，完成整条路线872/896。路线依次覆盖跌倒、起身、站立、前滚翻、再站立和分配指令。[逐项评分](../../records/reports/nominal-skill-composition/closed-loop-timestep-confirmation/analysis.json) · [完整原片](../../records/handoff/2026-11-22/media/nominal-continuous-seed2256.mp4) |
| 低摩擦配对训练 | 摩擦0.8，两组各17次更新、1,253,376条转移。种子1257同释放评估中，父策略、原奖励组、承重转正候选的滚翻前准入为880/896、882/896、881/896。前进分组分别125/128、126/128、125/128。候选继续作为对照证据。训练、容量与原片〔本机归档〕<!-- ../../records/reports/nominal-skill-composition/low-friction-early-transfer-authority/loaded-upright-ppo/README.md --> |
| 仰卧起身足底摩擦分布对照 | 从同一仰卧起身保存点恢复，训练比较固定0.8与分布0.75–0.85。种子1257、摩擦0.8的同释放评估中，父策略、固定组、分布组的滚翻前准入为880/896、876/896和882/896，拟前进分组分别为126/128、127/128和126/128。逐次训练、保存点与三段12秒原片〔本机归档〕<!-- ../../records/reports/getup-friction-exposure-ppo/README.md --> |
| 仰卧起身颈部目标限幅对照 | 种子1257、摩擦0.8，按4ms实测载荷及电机输出，再以同权重比较两遍参照和限幅组。滚翻前准入分别为881/896、879/896、876/896，拟前进分组为126/128、127/128、123/128。学习更新为0。测量、逐场景评分与原片〔本机归档〕<!-- ../../records/reports/getup-post-contact-uprighting/README.md --> |
| 首次双足承重髋膝对照 | 种子1257、摩擦0.8，八个场景分别从各自的首次持续承重快照恢复。较轻、较重侧两组均为8/8个场景实际扭矩达标、0/4个主观察场景通过和3/4个保护场景通过。学习更新为0。同状态评分与四路视频〔本机归档〕<!-- ../../records/reports/getup-first-bilateral-load-transfer/README.md --> |

标称连续路线的七个指令分组各有128个场景。站立125、前进125、后退126、左转124、右转124、左平移123、右平移125例完成整条路线。这组数字与上表的872/896使用同一个种子和评分口径。[标称路线交付清单](../../artifacts/delivery/nominal-continuous-simulation.json)

## 续训前的仿真轨迹复核

用种子1257保存的完整轨迹，按第100步释放特征和第600步滚翻前准入重新配对。联合指标为释放后400–640ms的转正进度与右脚接近地面进度。第一遍4ms参照正向13/15，要求14/15。第二遍为14/15，两个重点场景中仅1个正向。父策略为10/13，要求12/13。原奖励组及承重转正奖励组各11/11。

这次复核用保存资料定位仰卧起身的支撑差异，场景439和779用于开发对照。[冻结协议](../../configs/experiments/nominal_low_friction_full_trace_progress.json) · [逐分支结果](../../records/reports/nominal-skill-composition/low-friction-forward-support/pre-support-geometry/progress-qualification/full-trace/analysis.json) · 固定状态与力矩复算〔本机归档〕<!-- ../../records/reports/nominal-skill-composition/low-friction-forward-support/pre-support-geometry/README.md -->

## 模型、记录与恢复材料

- 原厂基线和自训练模型统一从`artifacts/delivery/`进入。20份权重中有12个ONNX和8份训练保存点。标称路线的策略来源和保存点已按清单核对哈希。[关键权重](../../artifacts/delivery/key-models.json) · [关键迭代](../../artifacts/delivery/key_model_iterations.md)
- 精简成果包含3段代表原片及配对曲线。完整日志、关键帧和历史录像在本机阶段归档中，逐次运行仍按运行编号查找。[精简成果](../../records/handoff/2026-11-22/README.md) · 本机全量阶段归档〔本机归档〕<!-- ../../records/handoff/2026-11-21/README.md --> · [VS Code过程入口](../../records/training-current.md)
- 本轮起点、冻结协议、实际训练路径和检查点见[当前目标](../current_goal.md)与[运行档案](../../records/training-current.md)。本机阶段包文件清单〔本机归档〕<!-- ../../artifacts/packages/resume-materials.json -->对应此前的阶段快照。Windows通过原来的目录链接访问高频轨迹的规范归档。

## 后续训练目标可直接引用

电脑端九动作验收已完成。以下是可选的速度跟踪研究方向。

> 以已验收路线为固定参照，先在开发数据中区分起步慢和稳态速度偏低。按指令检查前进与侧移的速度、脚滑和整段完成数。每次只改一项，复核七组完成数和四姿态，独立测试另留新种子。

启动前先核对实际GPU吞吐。上一轮摩擦0.8的短测在3,072场景得到24,645条转移/秒，两正式训练组分别为13,673和13,611条/秒。新任务沿用实测容量方法，在VS Code验证真实观察入口。若动作朝向、支撑或奖励读回明显偏离协议，按已有异常规则停止并保存当前记录。[容量选择](../../records/reports/nominal-skill-composition/low-friction-early-transfer-authority/loaded-upright-ppo/measured-capacity/selection.json) · [观察与录像规则](../runbooks/pc_training.md)
