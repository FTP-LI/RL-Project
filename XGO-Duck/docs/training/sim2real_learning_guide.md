# XGO-Duck从仿真训练到实机验证学习手册

从下面的入门练习开始。前6课可以在电脑上完成，第7、8课留作实机准备。当前只做仿真，实机继续暂停。

- **先看结果**　[已经验收的九动作方案](../../records/reports/standing-transfer-independent/README.md)和[七阶段目标](../current_goal.md)。
- **自己跑一遍**　[从下载、短训练到评估和导出](../../records/reports/pc-first-run/README.md)，建议边看截图边操作。
- **练习找原因**　先选[按问题选择实测案例](#按问题选择实测案例)中的一项。若还不熟悉术语，先看每个例子的慢放，再看表格和复查命令。

第一次读训练记录，建议先做三个只需Python的练习。

1. [看懂动作发生在哪个阶段](#同样没完成左转怎么知道卡在哪一步)。比较同样没完成左转的297号与325号。
2. [把接手时间换成评分步号](#看懂同一动作的两个时间起点)。判断为什么最后一次超限会影响成绩。
3. [在纸上算两拍补偿](#在纸上算两拍补偿)。比较改变当前误差与改变过去补偿的作用。

## 第一次打开工程

第一次学习先看一段起身录像，再用同一次实验的评分判断这次修改有没有让更多机器人站起来。准备一台Windows电脑即可。下面按已经会做什么来选课，表里的时间是入门练习的建议时长，安装下载、训练和实体标定另行安排。

| 学习顺序 | 自己做什么 | 学到什么程度再往下走 |
| --- | --- | --- |
| 第一次，约20分钟 | 完成本节的只读练习，再看第1课动作录像 | 能说出触发修改的个数、成功个数，以及一个视频能说明什么 |
| 第二次，约30分钟 | 按第4、5课查14ms和84ms的读数，填一条实验笔记 | 能指出哪项先变，并用最终评分决定是否续训 |
| 第三次，准备训练电脑 | 按第2课核对环境，第3课先读配方，再做一对短训练 | 能找到两组各自的日志和检查点，说出唯一改动 |
| 第四次，有检查点时 | 按第6课回放、导出并比较同一观测下的动作 | 能分别给出模型数值一致性和步态质量的证据 |
| 第五次，有套机时 | 按第7课读自检、验原厂，达标后再按第8课替换一个模型 | 留下本机标定、两段可比的动作录像和回退读数 |

第一次在电脑上安装并训练时，把[从下载工程到导出模型的实操记录](../../records/reports/pc-first-run/README.md)放在旁边。里面有真实输出、运行截图，以及判断模型是否站得住的方法。

### 用一段回倒录像练习读数据

打开[第216号的三栏慢放与复算练习](../../records/reports/recorded-entry-native-return/README.md)。先暂停在第615步看哪只脚贴地，再跳到第709步看机身转到几度。最后用练习里的两条PowerShell命令核对。完成后，你应能解释为什么相同的关节目标有时会产生不同步态，以及为什么还需要保存物理和控制器状态。

### 下载后先确认权重齐全

在VS Code打开XGO-Duck文件夹，在终端运行下面的命令。它只用Python标准库，按标称路线和低摩擦开发路线的清单逐个核对文件内容。

```powershell
python scripts/validation/check_simulation_model_files.py
```

当前清单应显示22个不同路径，共49,287,831字节。官方参照有4项，标称路线登记7项，低摩擦开发路线登记10项；同一权重可能出现在不同清单中。若某个文件缺失或内容有误，终端会显示具体路径。随后再做第一个练习。[模型核对脚本](../../scripts/validation/check_simulation_model_files.py)

### 第一个练习　读懂“改到了几例，站起来几例”

1. 已有项目时，在VS Code选择“文件→打开文件夹”，选能直接看到`project.json`的`XGO-Duck`。只有GitHub页面时，在仓库首页选“Code→Download ZIP”，完整解压后再打开其中的`XGO-Duck`。先展开左侧的`records`，那里存的是已经跑完的实验。
2. 选择“终端→新建终端”。Windows下终端名称选PowerShell。复制整段命令，粘贴并回车。若第一行显示False，重新打开上述文件夹，再开终端。JSON是保存实验字段和数值的文本文件，第二行把它读入变量`$v`。

```powershell
Test-Path .\project.json
$v = Get-Content records/reports/getup-neck-order/verification.json -Raw | ConvertFrom-Json
[pscustomobject]@{
    '固定场景数' = $v.fixed_outcomes.PSObject.Properties.Name.Count
    '收到修改' = @($v.fixed_exposed).Count
    '共同恢复' = @($v.recovered).Count
    '允许续训' = $v.eligible
}
```

3. 预期看到True，接着是8、7、0、False。打开慢放，观察上排第三列的候选机器人。用自己的话填一句：“8个困难场景中，____个实际收到了修改，____个在两遍原控制都失败后通过了候选测试，所以本轮____。”这句话就是第一条学习笔记。[起身慢放录像](../../records/reports/getup-neck-order/neck-order.mp4) · [原始评分](../../records/reports/getup-neck-order/verification.json)

**先认三个词。** 策略是把传感器读数和运动指令变成关节动作的程序。PPO是用仿真采样来更新策略的方法。检查点`.pt`保存训练状态，导出的`.onnx`供运行时计算动作。一个项目可以做很多次仿真对照，却一次也不更新权重。

### 练习：观察头部离地后的400ms

先看[109和133的同步慢放](../../records/reports/getup-ground-reaction/head-release-slow.mp4)，遮住速度数字，猜哪只小鸭随后会向后移动。再按[逐行复查示例](../../records/reports/getup-ground-reaction/README.md)读出200ms和400ms的质心速度。最后打开[足底压力练习](../../records/reports/getup-pressure-patch/README.md)，区分一只脚竖直方向承受多少重量，以及它在水平方向把机身推向哪里。然后完成[延后站立接管的对照练习](../../records/reports/getup-path-window/README.md)，用相同初态检验接管时机能否解释速度差。最后用[水平制动练习](../../records/reports/getup-outward-force/README.md)读出左脚减载时间，区分整机移得更慢与机身逐渐倾倒。正式评分可用[固定8例的首次失分练习](../../records/reports/getup-braking-moment/README.md)复算第401至550状态的角速度。

## 第1课　在官方模型上认动作

在VS Code选择“文件→打开文件夹”，选含有`project.json`的XGO-Duck目录。打开[官方策略连续动作录像](../../records/evaluations/duck_switch_roll-stand-walk_development_s1235_20261114T104326/clip-step-0.mp4)。先看前滚翻，再看落地后的站立和前进。暂停在脚第一次碰地的地方，继续播放，看看机身是否稳住。打不开内嵌视频时，用本机播放器打开同一MP4。

![官方滚翻、落地与前进关键帧](../../records/reports/official-route-independent-s1235/keyframes.jpg)

**查答案。** 本工程用官方滚翻与行走模型、固定控制方案和种子1235评估128个仿真场景。120个完成滚翻落地，119个完成整条路线。录像展示一个场景，评分统计全部场景。把“落地”和“完成路线”分别记在笔记中就完成了第一课。[关键帧与原始评分](../../records/reports/official-route-independent-s1235/README.md)

九类动作对应三个原厂模型槽。站立、前进、后退、左转、右转、左平移、右平移共用行走槽；跌倒起身和前滚翻各用一个槽。练习时先固定一个动作，再练“起身→站稳→走停”等切换。[九类动作训练计划](full_training_plan.md) · [原厂和自训练权重清单](../../artifacts/delivery/key_model_iterations.md)

## 第2课　找到工程、训练环境和记录的位置

Windows上的XGO-Duck目录负责保存配置、手册和可查看的记录。WSL里的`~/XGO-Duck/workspace/xgoduck_rl`是实际训练副本。UNO Q在实机上执行推理。WSL是Windows中的Linux环境，CUDA让训练程序使用NVIDIA显卡，uv按工程锁定的版本安装依赖。本机使用Ubuntu 24.04；官方列出的训练依赖是CUDA显卡、Python 3.12和uv。复现本工程时，以归档提交和依赖锁为准。[官方中文训练教程](https://wiki.xgorobot.com/xgo/kb/xgo-duck/duck-reinforcement-learning) · [固定源码清单](../../official_resources/source_manifest.json)

**在已有电脑上检查。** 在XGO-Duck目录的VS Code终端选择PowerShell，依次输入：

```powershell
Get-Location
Test-Path .\project.json
wsl --list --verbose
wsl -d Ubuntu-24.04 --cd "$PWD"
```

出现Linux提示符后执行下列Bash命令。上一条命令让Linux从当前工程目录开始。运行第一行应看到project.json的文件名；找不到时输入exit回到PowerShell，重新核对目录。有些电脑的发行版名称不同，请使用列表中实际安装的名称。后文的`$duck_project`沿用这次终端会话。

```bash
ls project.json
duck_project="$PWD"
source scripts/setup/project_environment.sh
nvidia-smi
cd ~/XGO-Duck/workspace/xgoduck_rl
.venv/bin/python -c "import torch; print(torch.cuda.is_available())"
```

**完成标志：** PowerShell返回True，发行版为WSL2，Linux可见显卡，Python输出True。若某一步失败，先处理这一层。新电脑依次安装WSL、Ubuntu，再在工程根目录的可见Linux终端运行`bash scripts/setup/bootstrap_linux.sh --plan-only`查看路径，用`bash scripts/setup/bootstrap_linux.sh --mirror`安装锁定依赖。部署日志写入`records/deployment/`下的日期目录。原生Ubuntu可直接从Linux步骤开始。[首次部署逐步说明](../runbooks/essential_pc_workflow.md) · [本机安装与故障记录](../../records/deployment/2026-10-31/README.md)

## 第3课　做一组能解释的训练

**先读一份完成的实验。** 在Windows的工程根目录执行：

```powershell
$recipe = Get-Content configs/experiments/velocity_tracking.json -Raw | ConvertFrom-Json
$recipe.smoke
$recipe.change | Select-Object key, baseline, candidate
```

你会看到256个并行场景、种子42、5次迭代，唯一修改是线速度跟踪奖励从3.0提高到3.3。它让跟上指令速度在训练评分里占更大权重。是否走得更准，要在两组相同的测试指令下量出来。

**准备亲自复现时**，在已核验的Linux训练副本按冻结配方核对任务源文件哈希。训练副本由归档复制而来，脚本会按所选组别核验哈希。以下命令分段执行。第一段会启动历史短训练，适合在单独安排的复现实验中运行。

```bash
cd "$duck_project"
bash scripts/training/run_smoke.sh baseline
```

基线退出码为0后，按同一配方打补丁，再训练候选。补丁作用于Linux训练副本，实验配置与日志仍留在工程目录。

```bash
cd ~/XGO-Duck/workspace/xgoduck_rl
git apply --check "$duck_project/configs/experiments/velocity_tracking.patch" &&
git apply "$duck_project/configs/experiments/velocity_tracking.patch" &&
bash "$duck_project/scripts/training/run_smoke.sh" candidate
```

**在哪里看过程：** 每次运行会创建带时间戳的`records/experiments/baseline_smoke_…`或`candidate_smoke_…`目录。在VS Code中打开当次的`training.log`看更新进度，结束后查`exit-code.txt`是否为0，并在同目录读`training-request.json`中的`run_name`。检查点由训练器写在Linux副本的`logs/rsl_rl/xgoduck_velocity/`下，找到名称包含该run_name的子目录，里面的`model_*.pt`就是第6课的输入。脚本提示源码哈希不匹配时，核对工作副本和补丁状态。对照结束后，如需回到干净基线，在同一副本先用`git apply --reverse --check`带同一补丁路径检查，再用`git apply --reverse`带同一路径仅撤销这份补丁。[训练入口](../../scripts/training/run_smoke.sh) · [可视化、录制与性能比较](../runbooks/pc_training.md)

完整训练先定评价指标，例如速度误差、摔倒率、脚滑和续航步数。固定父权重、种子和预算，只改一个因素。并行数用短运行实测吞吐和显存余量选定；同一组比较使用相同预算。定期录像检查是否一直并腿或用头支撑，出现动作偏离时保留最近完整检查点，先看轨迹再决定是否接续。[历史两组训练结果](../reports/pc_pipeline_validation.md)

完成短训练后，可以用普通电脑做[小鸭站住了，为什么还没往前走？](../../records/reports/first-walk-comparison/README.md)。先看三组同步慢放，再从逐步表找出候选开始倾斜、左脚失去接触和仿真判定摔倒的三个时刻。

接着做[把前进指令从0.15调到0.20，小鸭迈步了吗？](../../records/reports/baseline-forward-020/README.md)。用同一份权重、同六个初态，数一数支撑脚有没有轮换，再比较实际前向速度。

接下来学习[第一只脚离地以前，哪项先变了？](../../records/reports/reference-step-020/README.md)。以参考策略第一次抬脚为零点，向前读关节指令与实测角，再看只替换一个关节能否让基线迈步。最后用“左膝动到了，脚起来了吗？”的两行数据，自己区分膝角接近参考和脚真正离地。

### 跟着录像看脚底受力

从[左脚抬起之前，右脚什么时候接过重量？](../../records/reports/walk-load-transfer/README.md)打开四组同步慢放，停在第15步。先猜哪只脚承重，再用PowerShell读出同一时刻两脚各承担多少牛顿。完成后，换一个种子检验自己的判断，并查表区分一次抬脚和持续交替迈步。

### 从一次抬脚追到下一次换脚

打开[左脚落地以后，为什么只有一个初态完成换脚？](../../records/reports/walk-second-switch/README.md)。先把双画面慢放停在+320ms，猜下一步哪一边会抬左脚。再读四行接触数据，检查这次抬脚持续了几步。掌握这个例子后，你可以自己区分脚触地、脚承重和连续交替迈步。

### 在右脚重新着地时检查左脚

打开[右脚落地时，左脚为什么还有重量？](../../records/reports/walk-right-landing/README.md)。把慢放停在−40ms，用左脚速度的正负判断哪只小鸭已经开始抬脚。再看到0ms，读脚底间隙和载荷，核对你的判断。最后看一次侧向速度修正能否改变换脚结果。

### 分辨整只脚偏低和脚掌倾斜

打开[左脚是整只偏低，还是一侧先压住地面？](../../records/reports/walk-sole-edge/README.md)，把双画面停在−160ms。先比较两只脚橙点的位置，再把中心高度差和倾斜贡献相加，复算最低点相差多少。最后检查左髋侧摆目标改变后，初态0能不能靠自己把左脚抬起来。

### 分清后内侧相对变低和整脚离地

在[脚底中心升高时，后内侧为什么反而更低？](../../records/reports/walk-rear-inner/README.md)打开四画面慢放。先跟踪左脚后内侧同一个点，用中心高度加上相对高度，检查它到底升高还是下降。再切换到同一步号的表，判断最早拉开差距的是左髋侧摆、左踝还是机身侧倾。

### 用两个时钟看右脚何时接手

打开[右脚晚一步着地，左脚多抬了多少？](../../records/reports/walk-delay/README.md)。先看同一步号慢放的第72步，再切换到各自着地的0ms。两次读数可以帮你区分“脚停止抬升”和“脚继续抬升，但右脚已承重”。完整进度见[九类动作训练总计划](full_training_plan.md)。

再用[右脚接手后，左脚何时真正离地？](../../records/reports/walk-substeps/README.md)练习读5ms数据。把地面接触点数和竖直力放在一起看，找出成功例左脚第一次完全离地的那一行。

接着看[左脚最后怎样离地？](../../records/reports/walk-left-clear/README.md)。先读脚底最低点，再核对左髋指令实际在哪个初态发出。这样可以自己区分“参数改了”和“这个场景真的用到了新参数”。

最后做[从同一状态复测左髋俯仰](../../records/reports/walk-pitch-fork/README.md)。先检查两遍原控制是否逐项相同，再用第71和74步区分指令变化和实际关节响应。

起身示例见[左脚为什么提前受力？](../../records/reports/getup-left-impact/README.md)。把297和677的82ms样本放在一起看，先查脚底是否越过地面，再查这一帧脚与地面的竖直力。然后用[固定8例逐例表](../../records/reports/getup-left-impact/fixed-eight.csv)核对反向偏移是否让任一场景完成起身并站稳。

再做[双脚都受力以后，为什么还没站起来？](../../records/reports/getup-recovery-stages/README.md)。用同一段影片分别按释放时间和躯干倾角对齐，找出双足承重、躯干转正和连续站稳三个条件中最先缺少的条件。

最后用[在60°处给右膝一次额外指令](../../records/reports/getup-tilt-knee/README.md)核对三个结果：右膝是否收到指令、躯干是否更快转正、整段是否通过。

## 第4课　从一帧看到修改的效果

打开[颈部与左脚的50倍慢放](../../records/reports/getup-neck-order/neck-order.mp4)。上排依次是297的两遍原控制、297的候选、同姿态成功例798。观察录像底部的仿真时钟。0ms表示释放，策略每20ms给出一次目标，物理状态每2ms记一帧。

**动手复查。** 在Windows工程根目录的PowerShell中执行：

```powershell
$t = Get-Content records/reports/getup-neck-order/formal-series.json -Raw | ConvertFrom-Json
$t.'original-first'.'297' | Where-Object { $_.ms -in 2,14,84 } |
    Format-Table ms,command_ms,target,speed,left_moment -AutoSize
```

每对数字先读297，再读798。在14ms两者颈速约为1.610和1.489rad/s，左脚力矩均为0；到84ms，左脚力矩约为−1.140和0N·m，负号表示使机身向外倾倒。先有颈速差，随后才看见持续的左脚力矩差。把“出现先后”变成“改了会怎样”，还要从同一快照只改一条指令再跑。可以在[逐帧学习例子](getup_learning_path.md)中自己核对候选列。[修改依据及阈值](../../records/reports/getup-neck-order/README.md)

### 用428复查一次前后倾角

[沿前后方向找出428离地前的偏差](../../records/reports/getup-planted-ankle-feedback/README.md)。按同一阈值测量，前后方向的偏差比侧向早360毫秒。练习用实测与计划的同方向夹角复算。打开表格，先看一组原控制，再切换第二遍确认时序。能解释为什么前后角和侧向角要分开读，就可以进入第5课。

<details>
<summary>起身接触、关节指令与两遍原控制（选读）</summary>

先打开[按倾角对齐的起身慢放与曲线](../../records/reports/getup-turn-window/README.md)。画面中的“70°”表示机身距离直立还有70°。暂停在297首次经过70°的画面，再找798经过同一角度的画面。两者起身用时不同，用同一角度比较可以看出谁在这一段转得更快。

随后打开[颈部目标下限对照](../../records/reports/getup-neck-limit/README.md)。先查297实际接收到几步修改，再看它能否进入站稳阶段，最后看全部896个场景。单个画面、一次角速度改善和整段成功率分别回答不同问题。报告内有可在工程根目录运行的PowerShell命令。

**再练习一次判断介入时机。** 打开[回倒后的等待时间与颈部对照](../../records/reports/getup-rebound/README.md)。先用里面的命令找出404和836第一次回倒的时刻，再比较两例用了多久重新达到此前最小倾角。最后打开慢放，看延迟帮助的实际结果。你可以用同一方法区分“暂时晃了一下”和“持续无法起身”。

**怎样找一条可供模仿的动作？** 看[35°时的右髋对照](../../records/reports/getup-35-transfer/README.md)。先暂停同姿态慢放，选同一行比较接触状态，再把两条轨迹都从这个时刻开始计时。报告里的PowerShell示例会显示右髋目标的差值，以及此后实际多转了多少。最后用同起点实验核对，单独给这项指令是否真的能让小鸭站起来。

**怎样验证模型真的换上了？** 在[回倒后的官方起身策略对照](../../records/reports/getup-official-retry/README.md)里，选择404，找出切换开始时间。把换模期间的14维输出、发给关节的目标和下一帧观测里的上一动作对照起来，然后看它是否站稳。这也是以后在仿真中试用自己训练的ONNX时可以照做的检查。

**怎样知道抬脚指令改变了落点？** 用[右脚前摆的2ms受力复查](../../records/reports/getup-swing-step/README.md)比较脚心前移与质心前移。先看首次受力，再看是否连续承重，最后回到整段起身成绩。

**怎样知道成功例从哪一帧开始持续转正？** 打开[仰卧起身的释放时钟对照](../../records/reports/getup-momentum-balance/README.md)，先读同一时刻的倾角，再用20ms内的角度变化算转速。照示例把两项转速贡献相加，最后看同一快照只改一帧后，整段起身成绩是否改善。

**哪些场景真正收到了改过的指令？** 跟着[起身触发条件复查示例](../../records/reports/getup-release-velocity/README.md)在VS Code里对照297和672，再查触发与未触发两组的整段成绩。

**同一快照、同一个控制器，轨迹会完全重合吗？** 在[两遍原控制的2ms重放](../../records/reports/getup-right-replay/README.md)中，查562和836的第一行物理记录。先核对接触点与执行器输入，再找速度差第一次超过阈值的时刻。

**会识别卡住，是否等于能把它救回来？** 在[右侧卧接管示例](../../records/reports/getup-side-retry/README.md)中，先数其他开发种子命中的场景，再看新运行的接管录像，最后用脚底范围核对质心位置。

**实际右侧卧成绩相同，为什么请求右侧卧还少1例？** 用[四组起身对照](../../records/reports/getup-paired-route/README.md)中的一条PowerShell命令把336例分成两行，查出747实际落成了什么姿态。

**如何在俯视图上读支撑区？** 打开[428的双脚与质心投影](../../records/reports/getup-planted-shift/README.md)，找叉号与阴影边界，再用给出的命令对照428和747。

**自己判断一次“起身成功”。** 打开[转脚动作与站立高度复查](../../records/reports/getup-planted-pivot/README.md)，先遮住数据，只看428在3500ms的姿态，记下你的判断。再看同一拍的头部接触和4000ms的机身高度，和119.16mm的下限比较。最后查固定8例表，找出真正执行转脚的场景和最终恢复的场景。

**自己核对“策略接手”和“起身成功”。** 按[站立交接复查示例](../../records/reports/getup-pivot-stand-entry/README.md)运行两条PowerShell命令，找出428交接时双脚分别承担多少体重，再看机身最高点是否达到站稳下限。最后用固定8例表查看297和439走了哪条路径。

</details>

<details>
<summary>模型、续训和整段路线评分（选读）</summary>

**自己读一次真实的配对续训。** 按[仰卧释放动作的等预算续训](../../records/reports/getup-release-guidance/README.md)对照同一个8秒回合、17次更新曲线和同一批观测。先核对两组采了多少步，再找腿部目标角误差。判断机器人能否起身，还要读取动作复验的持稳计数。

**同一条观测和真实起身有什么区别？** 先读[冻结权重的动作复查](../../records/reports/getup-release-guidance-evaluation/README.md)中297的三行第103拍误差，再播放同步慢放，查最终持稳标志。注意候选在第100拍就已改变右髋动作，两段录像的第103拍输入也随之不同。

**自己判断一次能否进入独立验收。** 打开[低摩擦路线复验](../../records/reports/getup-guidance-full-route/README.md)，先遮住结论，只看两遍的逐指令表。第一遍有865例完成滚翻，找出哪两项指令已经凑不齐122例。再看第二遍整段录像和逐指令完成数。你应能解释为什么整段完成863例的一遍可以通过，而两遍合起来还需要继续改进。

**把慢放放大到1ms。** 在[滚翻起步复查](../../records/reports/roll-entry-response/README.md)按步骤筛选103与874，分别读目标角、力矩、实测角和载荷，看看同一条指令要多久才表现为可见的膝角变化。

**在电脑上核对当前路线使用哪份权重。** 打开[低摩擦开发路线模型清单](../../artifacts/delivery/low-friction-development.json)，找到`supine_slot`（仰卧起身）和`roll_slot`（滚翻）。在已部署的训练环境中，从工程根目录运行`python scripts/validation/check_low_friction_delivery.py`。预期末行是`10 route slots, 9 distinct ONNX files verified`。其中两个名字指向同一份仰卧起身权重。脚本先核对文件指纹，再给每个网络输入61个零值，检查能否输出14个有限关节指令。判断机器人能否完成动作，还要看对应路线的仿真结果。[两遍连续路线](../../records/reports/getup-guidance-full-route/README.md)

**用一条前进指令顺着清单找文件。** 在同一清单中搜索`seven_command_routes`，前进对应`official`。往下查看`models`中的`forward-official`，它的`onnx`指向官方行走模型。再找右转，指令映射到`ppo-candidate`，模型条目`turn-right`指向自训练权重。要看某份训练权重导出后动作是否一致，打开[四份开发权重的导出对照](../../records/reports/roll-entry-knee-pulse/development-export-check.json)，从该文件名下读`count`（验证观测数）和`maximum_abs_error`（同批观测上的最大动作差）。


**一个场景看起来更好，能否续训？** 在[滚翻左膝三路对照](../../records/reports/roll-entry-knee-pulse/README.md)先看103的慢放和转角，再查两遍原控制的落地列。三路都已落地，转角增加不能算新增成功。接着找出候选中准入少于122例的指令，核对19个原控制两遍都能落地而候选失分的场景。

**从CSV复算一次晋级结果。** 下载[滚翻中段颈部俯仰对照](../../records/reports/roll-midpoint-neck-contact/README.md)，用标准Python从每组896行逐场景结果重新数七项指令。再从头部曲线读出指令、角度和接触之间的区别。

**短对照通过后，再查整段能否通过。** 在[颈部候选的完整路线复验](../../records/reports/neck-contact-full-route/README.md)找到两遍均为120/128的指令，再按场景777复查540ms和580ms。你可以用这两拍区分“已经失去滚翻支撑”和“收到左平移指令后跌倒”。

**自己比较动作时机。** 在[滚翻颈部动作提前40ms](../../records/reports/roll-neck-pulse-timing/README.md)中看同一个场景的三列慢放。先看540ms这一帧的脉冲状态和实测角，再用逐场景表检查两遍原控制之间的差异，以及提前40ms后七项指令分别能否准入。

</details>

<details>
<summary>头部支撑、规划高度与滚翻交接（选读）</summary>

[两例起身时的头部重新承重](../../records/reports/getup-223-428-load-response/README.md)记录了223和428的两遍2ms回放。先在慢放里找双脚同时承重，再看头部何时重新压地。428在晚段能够转正，但机身仍低于站立下限。

[转正阶段双脚压力中心复查](../../records/reports/getup-pivot-pressure-response/README.md)显示428两遍都在第207拍由头部持续承担超过半个体重，第244拍双脚完全卸载。按第299拍的脚底受力位置复查它为什么转正后仍靠头支撑。

[双踝调平的同快照复验](../../records/reports/getup-pivot-ankle-level/README.md)中，两遍原控制和候选分别有888、888和886例完成起身并进入滚翻。候选实际只触发428，固定8例共同新增0例，保留原权重。

[起身路径自身碰撞复查](../../records/reports/getup-support-path-physical/README.md)中，三组共用第175拍状态。候选在8个场景实际触发，固定8例共同新增0例；223和428规划时头部与躯干严重重叠，实际关节未能跟上。

[自己复查428的三帧](../../records/reports/getup-self-contact-path/README.md)：在表格中查第21、22和72拍，判断起身时双脚何时能独立承担体重，再对照头部高度。

[自身碰撞约束的四组动力学复验](../../records/reports/getup-self-contact-physical/README.md)：候选在固定8例中共同新增0例，四组对照的每个场景均已逐项复核。

[先移重心再抬头的动力学复验](../../records/reports/getup-head-release-balance-physical/README.md)：按同一第175拍复核，固定8例共同新增0例。[复查颈部目标与实测角](../../records/reports/getup-neck-target-handoff/README.md)可解释开始起身时关节目标为什么还在机械范围外。

[按跌倒姿态选择滚翻模型](../../records/reports/supine-release-roll-actor/README.md)：在相同入口比较两遍自训练滚翻和按姿态切换官方模型，候选完成滚翻落地865/896。

[428站稳3秒后为什么没能滚翻](../../records/reports/getup-stand-handoff/README.md)：在交接慢放中暂停第550、555和560拍，找出最早越界的读数。

[把起身终点抬高8毫米后，脚和头怎样接地](../../records/reports/getup-terminal-height-reserve/README.md)。从223的第265拍开始，分别读规划高度、实测倾角和双脚接触，再自己复算固定8例的成绩。

</details>

### 自己判断428有没有站稳

打开[428的实测逐拍数据](../../records/reports/getup-settled-leg-tracking/two-scene-stability.csv)。一行代表一个场景在某一拍的状态。先用下面的PowerShell命令，只保留428在第550拍的四行数据。

```powershell
Import-Csv records/reports/getup-settled-leg-tracking/two-scene-stability.csv |
    Where-Object { $_.world -eq '428' -and $_.state -eq '550' } |
    Select-Object role,height_mm,tilt_deg,head,stable
```

看最后一组`bounded-leg-tracking`。高度约120.59毫米，倾角约15.65°，头部离地（head为0）。倾角门槛是15°，因此这一拍的stable为0。然后看[下一轮慢放和逐拍对照](../../records/reports/getup-settled-target/README.md)，自己判断目标改为8°后，实际机身能否连续3秒站稳。

<details>
<summary>从同一存档到末段姿态的全部对照</summary>

[用同一个存档复查起身](../../records/reports/getup-disk-fork/README.md)。第175拍保存物理状态和控制器历史，用新的进程恢复，比较随后26拍。

[起身末段的躯干倾角](../../records/reports/getup-terminal-tilt/README.md)。在同一存档上，末段倾角规划收紧约5.5度，223和428实测均只减少约0.8度。固定8例共同新增0例。

[末段双足承重时的腿关节跟踪](../../records/reports/getup-settled-leg-tracking/README.md)。固定8例仍通过3例。428连续双脚承重且头部离地由20毫秒延至2020毫秒，第550拍倾角15.65°，仍超过15°。可沿逐拍数据复查。

[相同腿部跟踪下的末段目标姿态对照](../../records/reports/getup-settled-target/README.md)。428连续站稳3.68秒，切换到站立控制后左脚在第557拍离地；176的切换观测有9/25拍倾角超限。固定8例仍通过3例，沿用原权重。

</details>

[双膝跟踪余量对起身和交接的影响](../../records/reports/getup-knee-reserve/README.md)。9例实际收到修改，固定8例共同新增0例。223连续站稳由两遍2.24秒缩短至1.10秒，请求与实际仰卧的限时通过数均比两遍原控制少1例。

[在双脚支撑下把颈部转回站立姿态](../../records/reports/getup-supported-neck-return/README.md)。第400拍后颈部成功回正，但5例在260至360毫秒时质心已越过双脚前缘。固定8例仍通过3例，保留原权重。

[抬头时用双踝抑制机身前倾](../../records/reports/getup-forward-support/README.md)。5例踝角均发生变化，第414拍的质心前向速度均高于两遍原控制，223前向越界提前40毫秒。固定8例仍通过3例。

[双踝修正方向的同状态对照](../../records/reports/getup-ankle-polarity/README.md)。223和428的前向越界分别延后80和40毫秒，固定8例仍通过3例。配合逐拍表和慢放复查。

[抬头前预留后移距离](../../records/reports/getup-rearward-reserve/README.md)。在第375至400拍对照规划位移与实际质心位置。场景428在开始抬头时规划后移6.74毫米，实际后移6.27毫米。候选886/896例完成起身并进入滚翻，固定8例共同新增0例。打开[质心和足底载荷图](../../records/reports/getup-rearward-reserve/rearward-transfer.png)，在500毫秒虚线处比较蓝线和橙色虚线，再对到同一时刻两脚的载荷。

[双脚接住后让站立策略接手](../../records/reports/getup-upright-transfer/README.md)。从第400拍共用状态比较两遍后移路径与一次有条件的站立接手。候选886/896例通过，固定8例共同新增0例。

[放宽站立接手时的倾角](../../records/reports/getup-transfer-tilt/README.md)。从第400拍共用快照，只比较8°与15°接手条件，站立评分保持原值。候选886/896例通过，固定8例共同新增0例。404和428均获滚翻准入，末段分别连续站稳2.38秒和2.52秒。

[缩短起身路径中的等待](../../records/reports/getup-dwell-timing/README.md)。从第331拍共用快照移除32拍重复目标，核验404和428能否连续站稳满3秒。

## 第5课　决定晋级、继续查还是归档

在上例中，候选只在60ms把颈部目标提高0.10rad、持续20ms。三组各896例。请先预测：颈部确实动了，是否足以恢复起身？

```powershell
$v = Get-Content records/reports/getup-neck-order/verification.json -Raw | ConvertFrom-Json
$v | Select-Object exposed,fixed_exposed,recovered,maintained,eligible
# 每组三行依次对应原控制第一遍、第二遍和候选，每行保存通过数和总数
[pscustomobject]@{
    '候选按请求仰卧分组' = $v.rates.requested.supine[2] -join '/'
    '候选按实际仰卧分组' = $v.rates.actual.supine[2] -join '/'
}
```

**核对答案：** 535例实际收到修改，固定8例中触发7例、共同恢复0例。请求仰卧的候选为211/224，实际落地仰卧为522/535。前者按预设跌姿分组，后者按真正落地的姿态分组，所以分母不同。本阶段要求至少2个困难例在两遍原控制均未恢复而在候选中恢复，且两种口径的四姿态通过率都保持；本轮PPO更新0次。其他动作使用各自的冻结门槛。[连续训练记录](../../records/training-current.md)

**记下你亲眼确认的结果。** 例如：“原控制第一遍，297与798在14ms已有颈速差，84ms左脚力矩也不同。本轮候选触发了7个固定困难例，共同恢复0个。下一次对照要验证哪条指令能让脚持续承重。”前两句都能回到同一份数据逐项查证。

**自己写下一次目标。** 可以照这个句式填：“我想改善____动作；在____帧看到____；只改____；与____父权重或快照比较；用____场景和____指标验收。”把输入、改动原因和预算放入`configs/experiments/`；日志、轨迹和视频跟运行编号保存；在阶段报告写下触发数、实际动作、最终评分和接续点。正式选定权重时，在交付清单登记模型、配置、哈希和对应报告。[工程分类](../project_structure.md) · [当前目标与验收条件](../current_goal.md)

## 第6课　把训练检查点变成可验证的部署文件

在Linux训练副本中选定**同一任务**的实际检查点。下面用环境变量明确输入，先把`ckpt`换为自己选定的真实文件，输出使用新的文件名。

```bash
cd ~/XGO-Duck/workspace/xgoduck_rl
find logs/rsl_rl/xgoduck_velocity -name 'model_*.pt' | head -20
# 将下一行引号中的内容换成上面与本次run_name匹配的一个完整路径
ckpt="你的检查点路径"
test -f "$ckpt" && uv run --locked --offline play Mjlab-Velocity-Flat-XgoDuck --checkpoint-file "$ckpt"
```

回放时给定前进、后退和转向指令，观察跟踪、脚滑和摔倒。退出回放后导出：

```bash
onnx="${ckpt%.pt}-walk.onnx"
test -f "$ckpt" && test ! -e "$onnx" && uv run --locked --offline python scripts/export.py Mjlab-Velocity-Flat-XgoDuck --checkpoint-file "$ckpt" --num-envs 1 --onnx-file "$onnx"
```

**验证示例。** 打开[基线导出检查](../../records/experiments/baseline_smoke_20261031T230120/export-validation.json)和[候选导出检查](../../records/experiments/candidate_smoke_20261031T230835/export-validation.json)。历史短训练两组各用ONNX驱动仿真1000帧，同时让原网络读取同一批观测，两组超过数值容差的帧数均为0。回放重置数分别是1和6，包含超时。由此可以接受这两份导出的数值一致性；步态质量仍要用第5课的独立任务评分判断。[对比脚本和本机导出流程](../runbooks/essential_pc_workflow.md)

要核验自己刚导出的平地行走模型，在同一Linux工作副本沿用上面的两个变量，运行下列闭环检查。输出目录按时间命名。完成后打开其中的`export-validation.json`，确认`status`为`passed`、`steps_completed`为1000、`mismatch_frames`为0。

```bash
check_dir="$duck_project/records/evaluations/walk-export-$(date +%Y%m%dT%H%M%S)"
uv run --locked --offline python "$duck_project/scripts/validation/validate_export.py" --checkpoint "$ckpt" --onnx "$onnx" --output-dir "$check_dir" --steps 1000 --seed 42
```

**板端接口再查一遍。** 本机已安装构建的输入为单帧61维float32、输出为14维float32。逐项核对关节顺序、默认角、方向、归一化、动作缩放、上一帧动作和50Hz控制周期。嘴部舵机单独控制，所以板上15台舵机与策略14维输出可以同时成立。换舵机ID时，用同一张映射表同时检查读取和下发。[策略关节映射表](../../configs/hardware/policy_joint_mapping.csv) · [板端同版运行时预检与试装步骤](../runbooks/xgo_duck_self_trained_policy_replacement.md)

## 第7课　用原厂程序验自己的套机

先读[现场部署记录](../../records/hardware/2026-11-22/README.md)。最近一次登记为原厂App已自启、15台舵机在线并报告卸力，但IMU初始化反复失败，机械零点待标定。**本机接续点是恢复IMU反馈并完成标定。** 原厂全量包、安装日志和重启后的读回已保存。新板首次部署才从App Lab配网、核对套件、选原厂包和重启验收做起。[原厂安装、参考视频与手柄步骤](../runbooks/xgo_duck_first_deployment_and_vader4pro.md) · [本机全量包清单](../../artifacts/packages/README.md)

官方图文教程标注适用AI 0.3.9，包含15台统一标定后单独复核30号颈部的步骤；本机现场记录是AI 0.3.6。先读控制台构建，再按对应页面上的参考姿势和操作入口执行。手柄也以该机识别名和实测轴向为准。[官方标定与第一次行走](https://wiki.xgorobot.com/xgo/kb/xgo-duck/duck-guide-07) · [官方蓝牙手柄说明](https://wiki.xgorobot.com/xgo/kb/xgo-duck/duck-ai-gamepad)

**先练读一次旧记录。** 下列PowerShell只读本机文件。它展示了一个很容易混淆的现象：舵机全部在线，机器人仍可能没有准备好。

```powershell
$boot = Get-Content records/hardware/2026-11-22/10-control-after-reboot.json -Raw | ConvertFrom-Json
$state = $boot.samples[0].control
$state.servo_ids.Count
$state | Select-Object imu_ok, enabled, full_robot_ready
```

这次记录的答案是15、False、False、False。网页能打开后，现场仍要看IMU数据是否持续更新。下面四步由操作者在实机旁执行。

1. **通信。** 托架支撑机身、腿和头部留出空间，确认卸力。先在Arduino App Lab核对板子当前的IP地址，再按现场手册在同一Wi-Fi下读取状态。SSH能连说明板子可达，控制服务还要单独检查。IMU是测量机身运动的惯性测量单元，舵机在线数反映关节通信，两者要分别核对。保存当天的状态原文和时间。
2. **关节与IMU。** 对照[逐舵机登记表](../../configs/hardware/commissioning_record_template.csv)核对每个ID、安装位置和方向。按已安装构建的参考姿势摆正，执行相应机械中位流程，拍正面和侧面照片并重启读回。恢复IMU连续读数后，按该构建的参考方向静置标定，复查水平、前倾和侧倾响应。机械中位和策略默认站姿分别记录。
3. **原厂动作。** 确认机械中位已读回、IMU连续反馈且方向正确后，先在托架检查默认姿势和卸力，再在地面测试原厂站立10秒。前后、左右平移和左右转各输入并回中3次，录像要包含发令、动作和停下。起身与滚翻各自验收，留出完整动作空间。
4. **飞智黑武士4Pro。** 使用当前运行时支持的连接方式，在托架上看输入监视器，核对前后、平移、转向三轴的方向、回中值和实际卸力键，再测断联与重连。保存手柄识别名、模式和映射截图，然后才在地面短距离走停。[现场验收表](../runbooks/hardware_acceptance_checklist.md)

## 第8课　只替换一个模型，做完一次实物对照

先备份这只机器的标定、持久设置、原厂App和模型哈希。复制与已装构建匹配的原厂应用作为独立试验App。在电脑副本中一次替换一个槽：行走用`python/xgoduck_walk.onnx`，起身用`python/xgoduck_getup.onnx`，前滚翻用`python/xgoduck_roulade.onnx`。专门训练仰卧的模型还需要保留其仿真已验证的姿态选择与回退路径。[原厂运行时](https://github.com/LuwuDynamics/xgoduck_runtime_arduino) · [本机换模与回退操作](../runbooks/xgo_duck_self_trained_policy_replacement.md)

**亲手验收的顺序：** 卸力检查模型加载及输入输出→托架检查默认姿态和轴向→同一地面、相同指令对比原厂与候选→记录走停、异常与电压→切回原厂复测。若出现方向错误、抖动或断联后仍有动作，先支撑机身并卸力，再停止试验App，按备份恢复原厂应用、服务指向和默认启动项。复核15/15舵机、IMU、站姿和一次走停。

完成后把日期、套件与应用构建、原厂及候选哈希、标定读回、成对录像和回退结果放入`records/hardware/<日期>/`。到这里，你能从任一段实机录像追溯到当时的模型、训练改动、仿真验收条件和这一台机器的标定状态。

从训练种子的第175拍开始，练习区分几何可行和真实承重。打开[从训练轨迹筛选起身示例](../../records/reports/getup-training-entry-screen/README.md)，按步骤检查场景150和852。

用[头部离地后能否靠双脚站稳](../../records/reports/getup-training-floor-entry-dynamics/README.md)练习把关节目标、同步慢放和实际受力对在同一拍。

[同一交接姿态下比较官方和自训练策略](../../records/reports/getup-training-standing-actors/README.md)记录了两例的左脚减载、头部重新受力和右脚减载顺序，可按4毫秒载荷表复查。

交接时长和首次动作历史各做了一次单变量对照。用[25拍和12拍交接](../../records/reports/getup-training-standing-blend/README.md)及[第一次站立指令的历史输入](../../records/reports/getup-training-standing-history/README.md)检查策略请求、发送目标和实测关节角的差距。

想区分策略请求、实际发送的角度和关节受力，可跟着[左膝目标与实测角度的差距](../../records/reports/getup-training-standing-motor/README.md)复查第6拍。

只想先弄懂权重文件怎样变成关节指令，可以用CPU完成[在电脑上复算一次站立策略输出](../../records/reports/standing-onnx-example/README.md)。示例随工程附上25拍观测。

[支撑稳定后提前离开第一段等待](../../records/reports/getup-early-settled-dwell/README.md)中，428连续站稳3.16秒，固定8例新增1例。下一步用同快照核对机身转速对交接的影响。

跟着[控制拍边界的规划与实测姿态](../../records/reports/getup-measured-path-dynamics/README.md)复查为什么规划路径能够转正，实际机器人却重新靠头部支撑。

练习区分不同起始条件下的通过编号，可查看[交接转速与固定场景复验](../../records/reports/getup-settled-transfer-speed/README.md)。

## 按问题选择实测案例

[为什么同一拍的动作要看两个时间](#为什么同一拍的动作要看两个时间)

[为什么出现提示却没有改动作](#为什么出现提示却没有改动作)

[为什么同一声提醒有时可以不改动作](#为什么同一声提醒有时可以不改动作)

[为什么能提前预警却挽不回成绩](#为什么能提前预警却挽不回成绩)

[左脚载荷明明大于零为什么还扣分](#左脚载荷明明大于零为什么还扣分) · [为什么同一条命令还要换顺序再跑](#为什么同一条命令还要换顺序再跑)

[看着已经站住为什么还丢两拍](#看着已经站住为什么还丢两拍) · [模型多要了一个角度为什么关节目标没变](#模型多要了一个角度为什么关节目标没变)

[看懂接手时刻](#为什么最后一个色块不能决定是否接手) · [自己算第415步并核对异常包](#为什么少了七个错误窗口仍不采用新方法)

[同样四个点为什么支撑位置会变](#同样四个点为什么支撑位置会变)

[同一拍为什么没接手](#两遍膝角都够了为什么晚一步接手) · [四个触点](#四个触点为什么撑不住) · [重叠窗口](#只离地一拍为什么会错46次)

[左脚支撑与力臂](#左踝角度减小为什么反而卸力) · [只差一拍的复查](#看起来都站稳了为什么差一拍) · [两次读取头部载荷](#为什么同一时刻头部读数会不同) · [排查改令前的差异](#为什么改了右膝却要回看右踝) · [反转时刻对齐](#两个场景为什么要看不同步号) · [右踝是否改令](#如何确认是右踝改令起了作用) · [力矩差的三项来源](#如何读懂力矩差) · [同一路径步号的不同结果](#为什么两次都走到第405步却只有一次站稳) · [局部成功与全批复验](#为什么局部站稳还要从更早的状态重跑) · [求解与下一拍的读数](#为什么同一拍头部有力又没力) · [脚底载荷与评分](#脚上有载荷为什么还会丢分) · [站起与转速超限](#站起来了为什么还过不了) · [等待和实际交接](#等了3拍为什么还要等到第9拍) · [脚掌受力位置](#怎么看脚掌到底压在哪里) · [短时减速与最终站稳](#为什么看着转慢了最后仍没站稳) · [单拍与连续站稳](#为什么单拍看着更好却没有站稳) · [旋转与失去接触](#脚先离地还是身体先转起来) · [目标与实测角](#目标角增加后膝盖一定会跟着动吗) · [只改一拍会怎样](#为什么只改一拍还要看下一拍) · [早接手与站稳](#早接手就一定站得稳吗) · [等待时间和实际接手](#设置少等一拍为什么反而更晚接手) · [677号提前一拍](#等3拍能让677号站稳吗) · [同一快照的两遍起身](#为什么297号站稳一次仍要再跑) · [单脚接触判断](#第408步如何用两个场景检查支撑判断) · [模型回退复查](#如何知道恢复的模型已经生效)

|我想弄懂什么|可以自己做的检查|
|---|---|
|为什么左髋还在反向移动？|[策略请求与实际下发](#为什么策略想动左髋却还在往另一边转)|
|录像里站起来就合格了吗？|[只差一拍为什么还不能算站稳](#只差一拍为什么还不能算站稳)|
|没有柱子的时刻是什么意思？|[怎样区分改善和保持原输入](#怎样区分改善和保持原输入)|
|关节限速怎样算？|[为什么限速0.04rad，两组指令还能相差0.08rad](#为什么限速004rad两组指令还能相差008rad)|
|怎样分开检查两个传感器？|[怎样查出回正被看成外倾的原因](#怎样查出回正被看成外倾的原因)|
|能只看双脚承重时间吗？|[双脚更早承重就能站稳吗](#双脚更早承重就能站稳吗)|
|怎样自己复查接触误判？|[怎样检查一个阈值换个场景还能不能用](#怎样检查一个阈值换个场景还能不能用)|
|怎样看脚底哪里在承重？|[左脚有4个受力点就站稳了吗](#左脚有4个受力点就站稳了吗)|
|怎样区分一瞬间减速和持续站稳？|[右髋变慢了，为什么还站不稳](#右髋变慢了为什么还站不稳)|
|如何判断修改真的生效了？|[触发了为什么指令没有改变](#触发了为什么指令没有改变)|
|怎么看清录像帧之间发生了什么？|[右脚有四个接触点为什么还会转](#右脚有四个接触点为什么还会转)|
|怎样判断改动有没有用？|[同一个动作怎么做公平对照](#同一个动作怎么做公平对照)|
|看着已经站起来，为什么还失分？|[297号的7拍](#怎么找出297号失分的7拍)|
|接地判断怎么影响落地？|[连续100拍的两个例子](#为什么少报几次接地也可能错过落地)|
|指令和实际动作怎么分开看？|[右膝收到新目标，就一定按要求动了吗](#右膝收到新目标就一定按要求动了吗)|
|步末为零就没踩过地吗？|[为什么步末为零，右脚仍然接过力](#为什么步末为零右脚仍然接过力)|
|膝盖弯到位就能接手吗？|[左膝达到目标，为什么还要等](#左膝达到目标为什么还要等)|
|翻过一圈为什么还不能左转？|[机器人明明翻过去了，为什么没拿到左转资格](#机器人明明翻过去了为什么没拿到左转资格)|
|回包快就能获得新姿态吗？|[读到两包就等于更新两次吗](#读到两包就等于更新两次吗)|
|头部是否离地能用姿态估算吗？|[为什么角度只差0.1°就会误判](#为什么角度只差01就会误判)|
|交接前为什么还要等？|[多等几拍能让起身更稳吗](#多等几拍能让起身更稳吗)|
|如何判断共同恢复？|[为什么两个成功案例只能算一次恢复](#为什么两个成功案例只能算一次恢复)|
|为什么双脚接地还会失分？|[双脚着地就算站稳了吗](#双脚着地就算站稳了吗)|
|怎样区分头部接触和离地高度？|[间隙为负就代表头部在承重吗](#间隙为负就代表头部在承重吗)|
|两遍原控制为何都要看？|[对照合格拍，手算一次限速](#两遍原控制为何都要看)|
|左髋输入为什么会影响左膝？|[只改左髋输入，为什么要看左膝](#只改左髋输入为什么要看左膝)|
|同一步的接触信号如何刷新？|[同一步号下，哪个读数决定交接](#同一步号下哪个读数决定交接)|
|模型请求改变后会下发多少？|[怎样判断一项修改有没有传到电机](#怎样判断一项修改有没有传到电机)|
|延迟补偿会漏掉接触吗？|[姿态延迟12ms会发生什么](#姿态延迟12ms会发生什么)|
|同一步号的两个载荷怎么看？|[同一步为什么有两个头部载荷](#同一步为什么有两个头部载荷)|
|两次读数之间发生了什么？|[为什么两帧都显示离地，中间却碰到了地面](#为什么两帧都显示离地中间却碰到了地面)|
|总分多了1例，单个场景能否变差？|[总分提高了，为什么还要看297号](#总分提高了为什么还要看297号)|
|为什么视频里腿伸直了，评分还是零？|[为什么膝伸直了还没站稳](#为什么膝伸直了还没站稳)|
|怎么比较两只小鸭的同一个动作阶段？|[接手后20ms看哪一帧](#接手后20ms看哪一帧)|
|为什么舵机读数能让等待提前结束？|[自己算一次速度计数](#为什么同一个转速会让判断提前)|
|为什么多等了一拍，指令却没变？|[对齐等待时刻](#读懂一拍等待)|
|站立策略要转很多，为什么最后只动一点？|[自己算一次右髋目标](#关节目标算出来了为什么还要限速)|
|相同指令也会出现不同接触吗？|[按步号读三列数据](#同一道指令脚部接触为什么会不同)|
|目标越界，指令真的被改了吗？|[跟着223号查三列数据](#目标越界了控制器真的动手改了吗)|
|站稳片刻后又摔倒，先看哪一列？|[对照两遍原控制](#站稳了5步为什么最后还是摔了)|
|视频里两脚都着地，怎么查短暂卸载？|[跟着677号读4ms曲线](#慢放看着没抬脚右脚一直在受力吗)|
|已经站直为什么还扣分？|[看躯干转速和评分时间](#站直后为什么还会扣分)|
|下发目标怎么算出来的？|[自己算一次左膝目标](#自己算一次左膝目标)|
|规划通过就能站起来吗？|[跟着316号复查动态起身](#从规划通过到真正站起来)|
|画面相同，接地怎么不同？|[复查85号的1ms差异](#为什么只差1ms接地结果就会不同)|
|想自己复算一组结果？|[检查脚底高度和滚翻转角](#如何复查脚底高度和滚翻转角)|
|已经滚翻，起身怎么没通过？|[跟着297号区分150拍和25拍](#为什么已经滚翻起身还会被扣分)|
|只看一拍能猜到439号会不会站稳吗？|[用两行数据认出误报和漏报](#只看一拍能猜到439号会不会站稳吗)|
|指令差0.08rad，为什么膝盖几乎没动？|[从下发目标读到实测角](#指令相差008rad膝盖也动了这么多吗)|
|为什么左膝一直往下走？|[区分限速和策略记忆](#策略改了主意为什么发出去的角度一样) · [找出影响最大的一项输入](#先看蓝柱还是红柱)|
|独立验收有9例进入检查，多少例真正改了颈部指令？|打开[筛选表](../../records/reports/standing-transfer-independent/neck-cases.csv)，找neck_packets大于0的行。再数[电机指令表](../../records/reports/standing-transfer-independent/neck-delivery.csv)，只有784号，第344至349步共6拍，乘20ms得到120ms。|
|879例开始执行指令，为什么最终只算876例？|[跟着复遍左转组算一次](../../records/reports/online-standing-transfer/README.md)。在[七组成绩](../../records/reports/online-standing-transfer/commands.csv)查找selected-repeat和turn-left。127例进入左转，316和677号起身持稳不足3秒，767号左转太慢。127减3等于124。再把复遍七组的complete相加。|
|为什么第384步和第385步都没改到右髋？|[用677号查一次触发条件](../../records/reports/standing-right-hip-lead/README.md)。在[逐拍表](../../records/reports/standing-right-hip-lead/trace.csv)里查找`hip-lead,677,384,`。下一行的previous_target_rad减这一行的angle_rad得到0.0997rad。再看本行yaw_rate为−0.162rad/s。下一拍转速达标时，领先量只有0.0463rad。两个条件需要在同一拍成立。|
|怎么区分短暂转身与持续失稳？|[比较677和223号的曲线](../../records/reports/standing-yaw-onset/README.md)。在[逐拍表](../../records/reports/standing-yaw-onset/motion.csv)找到677号候选第384至402步，数出19拍，每拍20ms，合计380ms。再数223号第383至390步，合计160ms。|
|双脚都着地，为什么还没站稳？|[跟着677号算一次机身角速度](../../records/reports/standing-transfer-repeatability/README.md)。先看[三栏同步慢放](../../records/reports/standing-transfer-repeatability/handoff.mp4)右下角第401步，再在[逐拍表](../../records/reports/standing-transfer-repeatability/trace.csv)查找`neck-release,677,401,`。把roll_rate、pitch_rate、yaw_rate分别平方，求和后开平方，得到约2.94rad/s。对照持稳要求≤1rad/s。|
|新增2个成功例，为什么只计1个收到修改？|在[逐例成绩](../../records/reports/standing-transfer-repeatability/worlds.csv)里分别查看316和531号的三行。比较complete是否从两遍0变成1，再查候选的packets。316有4拍，531有0拍。再查固定8例名单，二者均不在其中。打开XGO-Duck目录下的终端，运行`python scripts/validation/recount_standing_transfer.py`核对全部记录。|
|两遍站稳数相差3例，可以算改进吗？|[第330步同状态复验](../../records/reports/online-handoff-snapshot/README.md)，先筛选672号，再比较第330步的指令和第331步的实测角。|
|两遍都落地873例，为什么只有一遍能走？|[左转组的7个缺口](../../records/reports/online-second-dwell-route/README.md)，先算128−4−3，再运行复算命令。|
|同一编号为什么有时不用规划起身？|[比较第175步](../../records/reports/online-second-dwell-route/step-175.png)，看176号的姿态，再看[677号同步慢放](../../records/reports/online-second-dwell-route/focus.mp4)的第375步。|
|明明倾角合格，为什么还没站稳？|[超速扣分、三栏慢放与复算](../../records/reports/getup-second-dwell-training/README.md)，先看+240ms两排的转速，再算末尾150拍持稳数量。|
|省下440ms，机器人究竟多早站稳？|[第二段等待、三栏慢放与复查](../../records/reports/getup-second-dwell/README.md)，先查176号第322步结束等待，再查第323步真正下发变化和第390步开始持续站稳。|
|为什么进入滚翻的有893例，完整通过的只有890例？|[指令差与三轴转速复查](../../records/reports/getup-standing-knee-carry/README.md)，用一条命令找出218、223、677号，再看第401步677号左膝指令差与偏航速度。|
|两脚都踩着地，为什么还没有站稳？|[第401步截图、三栏慢放与逐拍复查](../../records/reports/getup-standing-knee-history/README.md)，把677号的第401步和402步连起来看。确认两脚载荷仍大于零，机身转速从0.792升至1.087rad/s。|
|明明站起来了，为什么仍然差1例才能续训？|[看677号的三栏慢放](../../records/reports/getup-standing-early-blend/README.md)，在第401步暂停，找出超速的那一格。复制两条只读命令，核对提前540ms和360ms后，最长连续站稳仍为2260ms。|
|总通过数提高了，为什么还要看每个编号？|先用244号复算三组头部承重时长，再查原控制两遍都通过、候选却失分的18例。[取消颈部偏移与同步慢放](../../records/reports/roll-midturn-neck-ablation-resume/README.md)|
|滚翻在慢放里一直贴地，为什么一拍能少计近8°？|筛选600ms的17对记录，比较拍末接触标志和整拍实际承重毫秒数。[读懂逐帧接触与评分](../../records/reports/roll-midturn-solved-loads/README.md)|
|如何判断一条指令确实送到了电机，最后又站了多久？|跟着176号，对照实际目标、前倾角和站稳时长。[质心前移与右髋补偿](../../records/reports/getup-standing-foot-bearing/README.md)|
|右脚压地时，为什么还会向前倒？|用176号比较竖直力的作用位置，再看电机有没有收到修正。[接触位置与角冲量](../../records/reports/getup-standing-rotation-axes/README.md)·[俯仰反馈与三组慢放](../../records/reports/getup-supported-pitch-damping/README.md)|
|一拍显示腾空，这20ms里脚一直没有用力吗？|看21号从821至840ms的20次力读数，再自己数有载荷的次数。[1ms接触力与20ms评分曲线](../../records/reports/roll-midturn-solved-loads/README.md)；[只换首拍头部偏航的对照](../../records/reports/roll-entry-head-yaw-only/README.md)|
|机器人看着已翻过一圈，为何没有开始计时？|从244号的几何转角扣去腾空折减，再与330°门槛比较。[两遍完整路线的逐场角度复查](../../records/reports/online-roll-failure-stages/README.md)|
|怎么判断一次改动的效果能否重复？|看82号三列慢放，再用PowerShell筛出两批都失分的553号。[同一滚翻入口复跑与逐场核验](../../records/reports/roll-entry-lateral-response/README.md)；再看第三批发生了什么。[553号连续站稳的100拍](../../records/reports/roll-entry-repeated-loss/README.md)|
|双脚都踩地，为什么一遍站稳、一遍失稳？|在第404号交接慢放中暂停于0ms，分别读取仿真机身和传感器估计的倾倒方向。[站立交接曲线与慢放](../../records/reports/standing-handoff-motion/README.md)|
|程序请求了修正，电机实际收到多少？|比较176号的首次触发步号、请求值和限幅后目标差。再查223号原控制是否也站稳。[换向后右髋反馈](../../records/reports/getup-reversal-yaw-damping/README.md) · [首秒偏航与髋角](../../records/reports/getup-supported-yaw-damping/README.md)|
|一拍的改动怎样对应到最后3秒？|在慢放中找出第一个改动，再核对逐拍站稳判据。[起身接管首拍](../../records/reports/getup-blend-one-packet/README.md) · [接管速度与双脚载荷](../../records/reports/getup-outward-rate/README.md)|
|脚底的力怎样让机身旋转？|先看两脚的水平力箭头，再比较转速的先后和方向。[接触点示意与逐拍复算](../../records/reports/getup-standing-yaw-wrench/README.md)|
|一个场景改好了，整组是否通过？|在244号六栏慢放中读40ms的头部角度，再到第二个入口的七指令表找到前进组。对照每组122/128的要求，写出还差几例。[滚翻首拍与整组准入](../../records/reports/roll-entry-lateral-median/README.md)|

## 如何读一次扰动试验

**先猜，再核对。** 如果一组机器人大多能站住，能否断定这组比原方案更稳？打开[六画面滚翻慢放](../../records/reports/roll-factor-check/factors.mp4)，观察同一个7号。左上和中上是两次原控制，左下只给一次向右的速度变化。看最后一帧Angle和Best hold，前者记录转角是否足够，后者记录已经连续站稳多少拍。

1. 在[分组表](../../records/reports/roll-factor-check/groups.csv)找forward。两遍原控制分别有122和124例完成滚翻持稳，向右扰动组121例。这里的forward说明下一项分配的是前进，机器人此时还没有开始执行前进指令。
2. 再看[汇总表](../../records/reports/roll-factor-check/summary.csv)。模拟供电7.4V的试验共有881例站稳，超过两遍原控制。回到分组表搜`supply,turn-right,`，该组125例，原控制乙126例。总数增加和每个分组都保持，是两项不同的要求。
3. 在XGO-Duck目录执行`python scripts/validation/recount_roll_factor_check.py`，核对5376条记录与42行分组统计。程序里的PASS表示数字和录像核对一致，是否通过逐组验收要看每项对照结果。

## 总数增加，46号为什么还要单独看

先打开[三栏慢放](../../records/reports/roll-center-mass/mass.mp4)。三栏都是同一只仿真小鸭从同一个姿势出发，前两栏空载，第三栏在躯干质心加了约40g。先猜哪一栏能完成滚翻，再用表格核对。

1. 在VS Code打开[逐场景结果](../../records/reports/roll-center-mass/worlds.csv)，按Ctrl+F搜索`,46,strafe-left,`。应有三行。左右两个逗号能帮你排除146号等其他编号。
2. 看表头中的angle和hold，分别表示转角是否达标、是否完成持稳。1表示通过，0表示未通过。两次空载都是1和1，附加质量后是0和0。这个例子要先查滚翻转角。
3. 再看[分组结果](../../records/reports/roll-center-mass/groups.csv)，搜索strafe-left。附加质量组持稳总数和较好的空载组相同，可46号的结果变了。只看总数会漏掉具体场景的变化。这里的左平移是随后计划执行的动作，本段只看到滚翻落地。

在XGO-Duck目录运行`python scripts/validation/recount_roll_center_mass.py`。看到PASS以及2688条记录、21个分组统计，就完成了这次复算。这里假设增加原模型总质量的5%，实际装配要用实测质量和安装位置。

## 收到回复就能证明脚踩实了吗

这一练习全程在电脑上进行。脚本使用6帧人工数据，不需要开机或插线。在XGO-Duck目录运行以下命令。

```powershell
python scripts/validation/recount_board_support_audit.py
```

输出数字从左到右是消息序号、状态间隔、惯性采样间隔、未回复的舵机编号、序号中断帧数。间隔以微秒计。看第3条数据`0 10000 0 12 0`。

1. 序号从4294967295变成0，计数用完一圈继续。最后一列为0，说明中间没有漏帧。
2. 状态间隔10000微秒，即10ms。惯性采样间隔为0，说明这一帧沿用了同一份惯性样本。
3. 12号舵机没有回复。即使表里还留着上一拍角度，也不能把它当成本拍新读数。反过来，所有舵机都回复，也无法据此确定双脚同时踩在地面上。

打开[原厂状态包与策略输入](../../records/reports/board-support-audit/README.md)，检查61个输入里有没有接地标志。再看下一例，试试能不能只靠关节角推测接地。

## 两脚一样高，能算站稳吗

先在[滚翻后的计数曲线](../../records/reports/roll-support-signals/signals.png)看左图。橙线先数满100拍，蓝线晚了9拍。两条线都来自同一段动作，差别在于是否检查脚有没有接触地面。

1. 打开[893号的脚底高度差](../../records/reports/roll-sole-gap/example.csv)，按Ctrl+F搜索`671,893,`。两脚最低点相差0.247mm，低于这次试验设定的1mm。猜测值guess为1，实际双脚接触值real为0。
2. 在[原始接触表](../../records/reports/roll-support-signals/examples.csv)搜`893,671,`。left是0，right是1，说明这一拍左脚离地。连续计数从5回到0。
3. 搜索`893,762,`。只看姿态和转速的计数已到100，原判据只数到91。还要等9拍，每拍20ms，一共180ms。

再看右图的1号。同一张表搜`1,762,`，几何转角约358°，有效转角约322°。后者按接地与侧倾情况计算。能看到身体转了一圈，还要检查它怎样完成这一圈。

在XGO-Duck目录用Python复算。第一条核对1778次滚翻准入，第二条会打印第671步对应的原始读数。

```powershell
python scripts/validation/recount_roll_support_signals.py
python scripts/validation/recount_roll_sole_gap.py
```

## 站直后为什么还会扣分

打开[起身转速图](../../records/reports/rise-yaw-window/aligned.png)，先看左上图。橙色背景从第401步开始，红线是297号，绿线是677号。两条线都越过1rad/s，只有红线在橙色区内越线。切到右上图，两条线从各自站立接手的时刻开始对齐。回看[第401步画面](../../records/reports/rise-early-integral/step-401.png)，再检查接下来的9拍。

在XGO-Duck目录运行以下命令。

```powershell
python scripts/validation/recount_rise_yaw_window.py
python scripts/validation/recount_route_drive_preflight.py
```

第一条会列出297号在第361步接手，第409步最后一次转速超限，677号对应第347、391步。两次相减就能得到从接手到最后一次超限用了多少拍。第二条检查[模拟供电和执行延迟](../../records/reports/route-drive-preflight/README.md)。对比供电组和延迟组，确认每组相对原控制只改变一个条件。输出的0个物理步表示只检查了起点。

### 脚离地的标志可信吗

看[脚底接触图](../../records/reports/rise-foot-return/alignment.png)最右下角。蓝色方点表示原来读取的标志是“离地”，同一拍没有橙色点，说明重新计算后仍有接触。

打开[逐拍接触记录](../../records/reports/rise-foot-return/contact.csv)找`early-integral,677,360`。左脚缓存列`left_cached`为0，但即时列`left_fresh`为1，`left_points`有4个约束点，`left_mm`约为−0.060mm。负号表示碰撞网格略低于地面。这一拍仍有接触。要判断脚接了多少重量，还需要足底力数据。

运行`python scripts/validation/recount_rise_foot_return.py`，最后应看到3096次单脚读数，差异121次。[逐例分析](../../records/reports/rise-foot-return/README.md)

### 目标增加不等于关节已经转动

打开[465号右踝对照](../../records/reports/rise-outward-turn/README.md)。建议在纸上画一条数轴，先标出实测角−0.9336rad，再标出目标−1.1470rad。把目标向右移动0.20rad，得到−0.9470rad，仍在原先实测角的左边。再看看图的右下角，这段的实测角变化很小。

在XGO-Duck目录运行`python scripts/validation/recount_rise_outward_turn.py`。三组的目标都增加0.20rad，实测角变化却依次为+0.1026、+0.1011、−0.0036rad。下次看到舵机“没跟上”时，先看起始目标和起始实测角分别是多少，再查限制与载荷。

### 自己算一次右踝限速

先看[右踝目标与响应](../../records/reports/rise-ankle-blend/README.md)左半边的虚线。465号候选上一拍下发−1.0691rad，站立策略希望到−1.2667rad。每拍最多改0.04rad，你预计这拍会下发多少？

在XGO-Duck目录运行`python scripts/validation/recount_rise_ankle_blend.py`。找到`465 early-integral t 14`。用上一拍减0.04，得到−1.1091rad，和sent一栏一致。最右边的−0.8006rad才是这时的实测角。再看右图167号第32拍，目标往下走，实测角还在上升。用上下两排曲线分开回答“想去哪”和“到了哪”。

### 看懂同一动作的两个时间起点

打开[交接前后的转速图](../../records/reports/rise-entry-motion/README.md)。图上的0表示刚接手，评分从整段仿真的第401步开始。297号第361步才接手，所以它只有40拍可以调整。677号第347步接手，有54拍。

用`python scripts/validation/recount_rise_entry_motion.py`查看结果。297号从第27拍开始连续10拍转速合格，但最后一次超限在第48拍。算一下361+48，得到409。677号算347+44，得到391。这就解释了两者看上去都能站起来，计分却不同。

### 同样没完成左转，怎么知道卡在哪一步

先看[297号的四画面慢放](../../records/reports/route-supply-full/comparison.mp4)，在第401步暂停。下排两只小鸭还没站直。再打开[逐例成绩](../../records/reports/route-supply-full/worlds.csv)，选condition为supply的行，分别查297号和325号。

|场景|滚翻准入roll_entry|末段动作command_ok|怎么看|
|---|---:|---|---|
|297号|0|空白|起身阶段就停了，左转没有执行|
|325号|1|0|进入了滚翻，查admitted为1，确认左转实际执行过|

在XGO-Duck目录运行`python scripts/validation/recount_route_supply_full.py`。看最后的complete行，lost twice后面是297和325。两者最后一列都是0，下一步要分别查起身和左转。再对照[按阶段统计的原始结果](../../records/reports/route-supply-full/README.md)。

### 在纸上算两拍补偿

假设关节连续两拍都差0.10rad。第一拍从0起算，误差乘0.10，得到0.01rad。第二拍原控制保留上次全部补偿，再加0.01，得到0.02rad。把旧补偿保留九成，第二拍就是0.01×0.90+0.01=0.019rad。第一拍相同，第二拍才有区别。

打开[早期补偿对照图](../../records/reports/rise-integral-memory/README.md)。用`python scripts/validation/recount_rise_integral_memory.py`检查297号的峰值。把它和[直接改小误差系数](../../records/reports/rise-gain-midpoint/README.md)比较。两张图都沿用先前实测角，动态仿真中的关节会跟着新目标移动，所以还要单独看起身成绩。

### 为什么有时最多只能恢复一例

看[六次原控制结果](../../records/reports/rise-original-variance/README.md)最后两列A和B，用手遮住其他列。找出两格都是橙色的行。只有439号。297号原控制甲通过，677号原控制乙通过，所以这两例都不算本组共同遗漏。

在XGO-Duck目录运行`python scripts/validation/recount_rise_original_variance.py`，检查第三组的maximum recoverable。再运行`python scripts/validation/recount_rise_memory_pair.py`，看到fixed recoveries为空。打开[同步慢放](../../records/reports/rise-memory-pair/rise.mp4)，在第401步找677号。候选站得很直，但仍要把整个第401至550步看完。它只有129拍合格。

下一次评估先固定两遍原控制，记录共同遗漏，再看候选。保持原门槛，避免从不同试验拼出一组容易通过的对照。

### 同一个目标角，为什么画面还能不一样

先翻到[恢复前后的记录](../../records/reports/rise-restore-boundary/README.md)。第175步先记录上一拍，再载入存档开始控制。在XGO-Duck目录运行`python scripts/validation/recount_rise_restore_boundary.py`。六份控制输入摘要相同，说明对应输入一致。

再看[第一次物理更新的图](../../records/reports/rise-first-solver/README.md)。一拍20ms分成5次更新，每次4ms。橙色曲线是677号，从第二个点开始高于灰线，对应8ms。蓝色曲线是297号，到第五个点才越线。用`python scripts/validation/recount_rise_first_solver.py`复算。第一个数字15表示896例中有15例的角速度差超过复查阈值。它描述两次仿真之间的差别，不能当成摔倒数。

### 数字从206降到25说明什么

看[排序前后对照](../../records/reports/rise-matched-graph/README.md)右图。蓝线和绿线各代表同一设置重复两遍。末尾的206和25表示两次运行间出现较大转速差的场景数。

在XGO-Duck目录运行`python scripts/validation/recount_rise_matched_graph.py`，找到20ms这一行。原先206例里有192例回到阈值内，同时新增11例。按206−192+11计算，结果是25。这个数越小，首拍越容易重复。要判断小鸭能不能站起来，还得看后面连续150拍的表现。

### 把第一拍的判断放到2.5秒后再看

先读[2.5秒的重复性曲线](../../records/reports/rise-order-horizon/README.md)左上角。蓝线和绿线刚开始离得远，几十拍后已经接近。打开[逐步统计表](../../records/reports/rise-order-horizon/summary.csv)，找到field等于rate的行。把同一控制步的original和ordered两行配成一对。

- 第176步算192−26，减少166例。
- 第187步算802−813，反而增加11例。
- 第300步算860−856，只减少4例。

这是一轮重新开始的长窗口试验，各时刻都用本轮原控制作比较。上一个例子中的206和25属于另一轮首拍试验。最后回到[297号的起身慢放](../../records/reports/rise-memory-pair/rise.mp4)，理解为什么数值重复性和真正站稳需要分别检验。

### 297号是电机先变，还是接触先变

小鸭每20ms收到一次关节目标，中间做5次4ms物理计算。第5次计算结束后，仿真器还要更新一次接触和受力信息。这次更新称为刷新，仿真时间仍停在20ms。

1. 打开[297号所在的固定场景表](../../records/reports/rise-refresh-trace/fixed.csv)。在表格工具中筛选mode为native、world为297。每个数表示两遍重放的最大分量差，0表示完全相同。电机力差为0时，两遍电机仍可能同时在用力。
2. 找到post5和after176。两行都处于20ms。前一行全零，后一行先看qfrc_constraint（约束广义力）和qacc（加速度），已经出现非零差值。rate（躯干转速）仍是0。
3. 向下读到post6，转速开始出现差值。再看qfrc_actuator（电机广义力），到post8才出现差值。换成677号重复操作，电机广义力在post7出现差值。
4. 看[刷新前后曲线](../../records/reports/rise-refresh-trace/README.md)，绿线表示刷新时也按固定顺序排列接触行。接着打开[第300步的统计表](../../records/reports/rise-refresh-horizon/summary.csv)，筛选k为300、field为rate。两行above相减得到855−712＝143。这个数字说明超出重复性阈值的场景净减少143例。起身恢复数还需要看带反馈控制下每例能否持续站稳。

在XGO-Duck目录用安装了NumPy的Python复查，两条命令都读取现成数据，不启动训练。

```powershell
python scripts/validation/recount_rise_refresh_trace.py
python scripts/validation/recount_rise_refresh_horizon.py
```

第一条末行显示720项汇总和720行单例记录，第二条显示500项汇总和4000行单例记录。

### 看懂交接后的前100ms

先在[起身交接图](../../records/reports/rise-hold-alignment/README.md)里找到297号的下排曲线。第0步表示站立策略刚开始参与。每步20ms，向右数5步就是100ms。水平虚线表示机身倾角15°，线下更接近直立。

1. 用表格软件打开[交接记录](../../records/reports/rise-hold-alignment/entry.csv)，筛选world为297、group为rise-memory-pair。
2. 第一行entry为351，表示第351步才开始交接。first_in_15为5，表示第356步进入15°以内。第二行虽然第347步就交接，却又等了15步，到第362步才进入15°以内。
3. 比较bad与bad_rate。第二行都是4，说明末段有4步转速超过1rad/s。这4步足以打断连续3秒的持稳。再查同表的rise-nominal-resume第一行。它只用1步就转正，最后却丢了150步。

打开XGO-Duck文件夹中的终端，运行`python scripts/validation/recount_rise_hold_alignment.py`。输出应有18条交接记录、15个峰值和4次通过。这个例子选择了3个难例，每个初态重复6次。评价整个方案时要看全部896个初态。

### 为什么多通过两例，能算作改进的只有一例

播放[三组同步慢放](../../records/reports/rise-entry-tilt/rise.mp4)，在第401步暂停，或打开[同一帧截图](../../records/reports/rise-entry-tilt/step-401.png)。三列是原控制甲、原控制乙和候选。先看右边一列，三个场景都站在双脚上，最下面的677号显示1.98rad/s，超过原来的1rad/s上限。

1. 在[持稳图](../../records/reports/rise-entry-tilt/hold.png)下排看绿色区间。297号和439号都合格150步，677号只有148步。每步20ms，连续150步就是3秒。
2. 打开[交接明细](../../records/reports/rise-entry-tilt/handoff.csv)，筛选role为entry-tilt。eligible是原条件首次允许交接的步号，entry是实际交接步号。297号两列都是351，effective为0，说明这次通过时没有用上新条件。439号从354等到358，多等了80ms，effective为1。
3. 继续看439号的angle和observed_deg。前者是仿真机身的真实倾角15.75°，后者是根据控制器收到的重力方向换算出的15.18°。同一个15.5°条件在两者上会作出相反选择，后续需要单独验证观测误差。
4. 打开[677号逐拍曲线](../../records/reports/rise-late-rebound/README.md)。右下角的红线先超过1rad/s，回落时刚好错过评分窗口开头两步。橙色字幕表示当步有项目未达标，具体原因要对照数值。

在XGO-Duck目录运行下面的命令。第一条用Python标准库，后两条需要NumPy。

```powershell
python scripts/validation/recount_rise_entry_tilt.py
python scripts/validation/audit_rise_entry_tilt.py
python scripts/validation/recount_rise_late_rebound.py
```

第一条会显示实际改变指令的场景为223、439、677，共同恢复只有439，最后为`pass False`。这表示验收门槛尚未达到。后两条分别核对1209600个采样点、228行轨迹与28项关节比较。

### 第371步左髋想转多少，实际转了多少

打开[左髋指令对照图](../../records/reports/rise-hip-request/request.png)。先读左上角。橙线表示站立策略提出的目标角差，蓝线表示最终发给关节的目标角差，绿线表示实际关节角差。三条线都在比较两条677号轨迹，纵轴单位是弧度。

1. 打开[逐拍数据](../../records/reports/rise-hip-request/request.csv)，筛选world为677、k为371。guard677是交接倾角对照，prior677是历史通过例。用request列相减，绝对差约为0.0427rad。
2. 同一行用target减previous。两行都是约+0.04rad。因为单拍只能改变这么多，两个目标之间的距离仍只有约0.0132rad。
3. 换到第372步。第一条目标往上走，第二条往下走。此时target两行相差约0.0407rad，而angle列的实测角只差约0.0024rad。
4. 在XGO-Duck目录运行`python scripts/validation/recount_rise_hip_request.py`。三行依次显示371、372、392。它们是两条轨迹相差超过0.04rad的时刻。判断单个舵机收到命令后多快开始转动，还要在同一条轨迹里查请求、力矩和速度。

### 用677号查一查，脚先松还是身体先转快

先打开[三组同步慢放](../../records/reports/rise-entry-wait/rise.mp4)，看等待对照中的677号。对照[第401步截图](../../records/reports/rise-entry-wait/step-401.png)，试着判断此时右脚是否还在承重。用下面三步验证。

1. 打开[载荷表](../../records/reports/rise-entry-wait/loads.csv)，筛选role为entry-wait、world为677。k是控制步，每步20ms。right_bw为右脚法向力与整机重力之比，body_speed为躯干角速度大小。
2. 从第392步读到第396步。第392步转速1.173rad/s，右脚还有0.307倍体重的支撑力。第394、395步右脚载荷为零。第396步回到0.719倍体重。两件事相隔(394−392)×20=40ms，先出现的是转速越过1rad/s。这一顺序还不能确定原因。
3. 打开[动作表](../../records/reports/rise-entry-wait/motion.csv)，用相同条件筛选。第401、402、403步的speed_rad_s依次是2.547、1.754、0.847。对照stable列，刚开始评分就丢了两步，后面148步全部合格。再看第423、424步，left_fresh与left不同，前者是即时接触记录，后者参与原评分。查看载荷时回到第一张表。

![677号交接后的支撑和转速](../../records/reports/rise-entry-wait/onset.png)

在VS Code中打开XGO-Duck目录，用同一个终端执行下列命令。第一条核对3030条载荷记录，第二条复核固定8例中共同恢复的编号，第三条复算两轮共48次倾角判断。

```powershell
python scripts/validation/check_loads_rise_entry_wait.py
python scripts/validation/recount_rise_entry_wait.py
python scripts/validation/recount_rise_observed_tilt.py
```

**自己算一次。** [逐例成绩](../../records/reports/rise-entry-wait/worlds.csv)里，先找两遍原控制都没通过、候选通过的场景，再核对固定名单。439号计入，346号在名单外，最终为1例。接着看[465号第350步](../../records/reports/rise-observed-tilt/README.md)，用15.5°分别判断单拍与五拍读数，理解为什么误差变小仍可能选错交接时刻。

### 把两个视频的时间对齐

打开[交接后的五条曲线](../../records/reports/rise-rebound-sequence/README.md)，把开始交接的一步设为第0拍。等待对照677号第354步交接，第392步超速，经过392−354=38拍，即760ms。倾角对照677号用391−355=36拍，即720ms。比较这两段视频时，先对准各自开始交接的那一帧。

到[逐拍表](../../records/reports/rise-rebound-sequence/aligned.csv)筛选t为34和35，选wait677看knee列。−0.259变成−0.402，两个数都小于零，说明方向没变，转动更快了。再找prior677第33和34拍，观察左髋请求request和实际下发target如何变化。运行`python scripts/validation/recount_rise_rebound_sequence.py`可复核255行。

### 用同一只脚检查两种数据

先看[第382步的接触与受力](../../records/reports/rise-gate-timing/mismatch.csv)。找role为entry-wait、world为346、signal为fresh的行。contact等于1表示两脚都接触地面。left约0.087，right约1.055。要求两脚各达到0.1倍体重时，这一拍还不能算双脚都接住了。

再看[倾角时刻表](../../records/reports/rise-gate-timing/timing.csv)中等待组677号。entry是实际交接步，true、single、mean是离线检查额外倾角条件时分别得到的步号。用(374−355)×20=380ms算出五拍平均相对真值的时间差。[看提前和推迟的图](../../records/reports/rise-gate-timing/README.md)

### 模型输出和下发角有什么区别

打开[站立模型对照图](../../records/reports/stand-package-feedback/feedback.png)。深蓝线是仿真下发角，绿点是模型包递推结果，橙线表示误把下发目标减默认角当成模型的历史输出。上图第388步的左踝目标差0.08rad。想自己算，在[逐拍表](../../records/reports/stand-package-feedback/per-step.csv)筛选sent、entry-wait、677和388，计算predicted与reference之差。

在XGO-Duck目录运行以下两条命令。第一条核对24个交接窗口和3030次受力记录。第二条先复算三种输入对照，再核对99次双膝历史更新和9072个目标值。只需Python和NumPy，电脑端推理包的完整复查见[站立策略历史](../../records/reports/stand-package-feedback/README.md)。

```powershell
python scripts/validation/recount_rise_gate_timing.py
python scripts/validation/recount_stand_package_feedback.py
```

### 四组对照多过了3例，能算限速的功劳吗

看[四组同步慢放](../../records/reports/rise-hip-slew/rise.mp4)的最后一行。第401步，单独等待组的677号已经倾倒，等待加限速组还能站住。先别急着下结论。

1. 在[逐例表](../../records/reports/rise-hip-slew/worlds.csv)里按world对应entry-wait和hip-slew，找complete从0变1的行。答案是167、223、465号。
2. 在[限速表](../../records/reports/rise-hip-slew/slew.csv)中筛选effective等于1，只找到677号第400和401步。刚才多过的3例都没有触发。
3. 在[载荷表](../../records/reports/rise-hip-slew/loads.csv)中筛选677号第400步。单独等待组右脚载荷为零，等待加限速组为0.465倍体重。说明两组进入这一步时的状态已经不同。

运行`python scripts/validation/recount_rise_hip_slew.py`检查实际限速的步号，再运行`python scripts/validation/history_rise_hip_slew.py`对照6对原控制。[完整报告](../../records/reports/rise-hip-slew/README.md)列出了剩余6个失分点和后续验证方法。

### 为什么策略想动，左髋却还在往另一边转

看[左髋俯仰的三张曲线](../../records/reports/rise-pitch-delivery/pitch.png)。横轴是交接后经过的拍数，每拍20ms。先看上排297号的红线。左图是站立策略希望到达的角度，中图是控制器实际发出去的角度，右图是这一拍发指令前测得的关节角。不能用同一拍右图的读数判断新指令有没有生效。

在XGO-Duck目录的PowerShell执行。下载公开工程后即可读取，不需要连接小鸭。

```powershell
$hip = Import-Csv records/reports/rise-pitch-delivery/hip.csv
$hip | Where-Object { $_.id -eq '1' -and [int]$_.offset -le 4 } |
    Format-Table k,offset,base,request,blend,sent,measured,next_measured,clipped
```

1. 找第349步，即交接后第2拍。起身给出的角度`base`约为−0.16104rad，站立请求`request`约为−0.12463rad。这一拍站立控制只占12%。
2. 在PowerShell输入`0.88 * (-0.16104) + 0.12 * (-0.12463)`，得到约−0.15667rad。混合结果`blend`与实际下发`sent`相同，`clipped`为0，表示最后一步没有碰到限速。
3. 上拍下发约−0.16715rad。新目标−0.15667rad已经增大。对比`measured`和`next_measured`，关节在接下来20ms内仍朝较小角度移动。用[离线试算](../../records/reports/rise-pitch-delivery/preview.csv)第1号记录核对，如果再走一次上拍的减小量，新目标会是−0.18463rad。
4. 打开[同快照实际对照](../../records/reports/rise-pitch-guard/README.md)。只有闭环仿真才会把修改后的新角度带入后续每一拍。对照时同时查看实际触发与第401至550步的合格数。

### 脚上有载荷为什么还会丢分

用浏览器打开[离线逐帧复查页](../../records/reports/rise-contact-phase/review.html)，选“297号·左脚”，点“回到关键时刻”。从GitHub下载工程后双击本地HTML文件即可，无需启动服务器。

再看[297号的左脚图](../../records/reports/rise-contact-phase/left.png)中间那一行。蓝点是每4ms求解一次的左脚载荷，橙色叉号是更新位置后重算的读数。找到第413步。蓝点在0，橙色叉号接近25%。这两个数都来自同一条轨迹。

在VS Code打开XGO-Duck文件夹。进入PowerShell，粘贴下面的命令。读表不需要训练环境。

```powershell
$phaseDir = 'records/reports/rise-contact-phase'
Import-Csv "$phaseDir/left.csv" |
  Where-Object { $_.arm -eq 'alternate-a' -and $_.k -eq '412' } |
  Format-Table k,ms_end,before_um,after_um,left_bw
Import-Csv "$phaseDir/timing.csv" |
  Where-Object { $_.tag -eq '297' -and $_.arm -eq 'alternate-a' -and $_.part -eq 'left' -and [int]$_.k -in 413,414,415 } |
  Format-Table k,flag,last_bw,next_bw
```

1. **先看时间。** 第412步发令后，20ms内有5次求解。最后一次从16ms走到20ms，结束就到了第413步。
2. **再看位置。** 第一张表最后一行的before_um约为+33.48，表示脚底最低点在地面上方33.48微米。after_um约为−8.58，表示更新位置后脚底已重新进入仿真接触范围。1000微米才是1毫米，肉眼很难在视频里看出这个变化。
3. **最后看评分。** 第二张表第413步的last_bw为0，flag也为0。这拍因此失分。next_bw约为0.251，表示重算时左脚承担了约25.1%的体重。前一次求解的接触标志仍为0。

试着把第一条命令的412改成413和414。两次都能看到前4次有力，第5次为0。这三次中断之间都重新受力了。[查看完整说明](../../records/reports/rise-contact-phase/README.md)

### 为什么同一拍的动作要看两个时间

先看[677号三路慢放](../../records/reports/rise-before-unload/matched.mp4)。画面停在420ms时，先遮住底部成绩，读每列顶部的步号。左边374，中间372，右边371。三列都在站立控制接手后的第21拍。就像三个人错开时间出发，比较谁先迈第二步要从各自出发时开始计时。核对第401步是否站稳，三列又要回到同一个步号。

**自己算一次左髋转向。** 在VS Code打开XGO-Duck目录，在PowerShell运行下面的只读命令。只需工程里的表格。

```powershell
$folder = 'records/reports/rise-before-unload'
Import-Csv "$folder/aligned.csv" |
    Where-Object { $_.age -eq '21' } |
    Select-Object path,k,age,@{Name='目标变化';Expression={
        [math]::Round(([double]$_.left_hip_pitch_target - [double]$_.left_hip_pitch_previous),3)
    }},left_hip_pitch_speed
```

预期有三行。reference是历史通过例，A和B是上一轮右踝对照的两次记录。目标变化依次为+0.025、−0.040和−0.011rad。看最后一列，三路实际转速仍为正。指令已经开始减小，关节仍可能继续向原方向转。[对照截图](../../records/reports/rise-before-unload/age-21.png)

**再看新试验有没有真的改动作。** 打开[左髋逐拍复查页](../../records/reports/rise-before-unload/review.html)，选297号，点击跳到改令的按钮。也可以用下列命令查看所有发生改动的行。

```powershell
Import-Csv "$folder/commands.csv" |
    Where-Object { [math]::Abs([double]$_.received - [double]$_.normal) -gt 0.00002 } |
    Select-Object role,world,k,age,normal,received,angle
```

normal是当前状态下原控制想发的目标，received是仿真实际收到的目标，angle是发令前已经测到的角度。比较前两列目标能确认改动是否送到。再到[转向前后记录](../../records/reports/rise-before-unload/around-turn.csv)找同一组、同一编号，比较ms为0与60时的angle，才能看出随后三拍实际转了多少。

预期输出4行。phase-a对应左髋对照甲，在439号第386步和677号第377步改令。phase-b对应左髋对照乙，在297号第378步和439号第385步改令。以439号甲为例，第386步发令前实测−0.3190rad，实发−0.2708rad，先算出约+0.048rad的差。40ms后再算，这个差变成−0.030rad。[第386步截图](../../records/reports/rise-before-unload/group-1-step-386.png) · [实测曲线](../../records/reports/rise-before-unload/trial.png)

**最后判成绩。** 在[逐例判定表](../../records/reports/rise-before-unload/decisions.csv)找439号。原控制甲已站满150拍，乙只合格3拍，所以它属于要保住的编号。两遍都缺的是677号。即使这次能把677号救回来，也只有1个编号，达不到共同恢复2例的要求。看[历史重复运行图](../../records/reports/rise-before-unload/repeats.png)第7组，两遍总分相同，四个编号的通过情况却不同。这就是要核对编号的原因。

[完整复查步骤](../../records/reports/rise-before-unload/README.md#自己复算) · [四组慢放](../../records/reports/rise-before-unload/trial.mp4)

### 为什么出现提示却没有改动作

这次只看右踝。把关节目标想成你要拨到的刻度，把实测角想成指针现在的位置。控制器可以临时把目标保持在上一拍，指针还会继续动。

1. 下载工程后，进入XGO-Duck目录，双击打开[右踝逐拍复查页](../../records/reports/rise-sagittal-return/review.html)。网页直接读取内置数据。若GitHub只显示代码，先下载工程再打开本地文件。
2. 选择297号，点“下一次改令”。第379步的右踝对照甲一行变橙。原始目标是−0.705rad，实发目标是−0.745rad，实测角是−0.814rad。负数从−0.745变成−0.705，数值增加了0.040。控制器取消了这次增加。
3. 点“下一拍”。前倾读数已经降到9.36°，这一拍恢复原令。实际角从−0.814走到−0.786rad。保持目标一拍没有让踝关节立即停下。
4. 选择677号，点“评分起点”，退3拍到第398步。右踝对照甲有提示，左脚却是0%，右踝目标也在减小。右踝对照乙第394步也有同样情况。观察[同步慢放](../../records/reports/rise-sagittal-return/matched.mp4)第一段第三行，看看两个候选的脚什么时候离地。

**自己算提前量。** 在XGO-Duck目录打开PowerShell运行以下命令。这条命令只读表格，不会启动训练。

```powershell
Import-Csv records/reports/rise-sagittal-return/opportunities.csv |
    Where-Object { $_.world -eq '677' -and $_.role -like 'phase-*' } |
    Format-Table role,warning,support,support_and_positive,opportunity_gap_ms,edited
```

warning是提示步，support是截至提示时最后一次头部未接触且双脚各承担至少10%体重的步号。support_and_positive还要求右踝目标在增加。每拍20ms，甲为(398−390)×20=160ms，乙为(394−385)×20=180ms。edited两行都是0。要是把这两条算成已改动作，就会把其他原因造成的波动记到右踝身上。

[查看完整结果和跨批复核](../../records/reports/rise-sagittal-return/README.md) · [首次改令截图](../../records/reports/rise-sagittal-return/group-1-step-379.png)

### 为什么同一声提醒有时可以不改动作

先看[第395步画面](../../records/reports/rise-early-spin/step-395.png)下排。左边和中间的677号都显示“首次提示”。这表示转得快。要知道它能不能站稳，还得看第401步起的150拍。画面上的“持稳”是录像结束后统计的成绩。

**自己查一次。** 用VS Code打开XGO-Duck文件夹，在PowerShell终端执行下面的命令。只读表格，无需显卡或训练环境。

```powershell
$folder = 'records/reports/rise-early-spin'
Import-Csv "$folder/pairs.csv" |
    Where-Object { $_.world -eq '677' -and $_.k -in '395','396','401' } |
    Format-Table source,arm,k,hit,observed,actual,stable
```

应当看到12行。每3行是同一次动作。k为步号，hit是首次提示步，observed是发令前读数，actual是仿真实际转速，单位为rad/s。stable数的是150拍中合格的拍数。先用纸遮住最后一列，比较第395、396步。

- 找到rise-knee-batch的phase-a。实际转速从2.993升到3.204，第401步还在1.201，超过1的上限。最后合格149拍。
- 再看rise-knee-phase的677-alternate-b。它也在第395步提示，但实际转速从2.621降到2.390，第401步只剩0.299，最后合格150拍。

**换一批再查。** 在同一个终端执行下一段。把可能误改的通过例数出来。

```powershell
Import-Csv "$folder/replays.csv" |
    Where-Object { $_.stable -eq '150' -and $_.hit } |
    Group-Object world |
    Select-Object Name,Count
```

应该看到297号3条、677号2条。这5条原本都站满，说明提醒还不足以决定何时改动作。打开[同步慢放](../../records/reports/rise-early-spin/aligned.mp4)观察全批两遍，再看[曲线](../../records/reports/rise-early-spin/comparison.png)左下角的虚线。虚线是局部回放，起点与全批不同。想核对其余编号，可以看[逐步分析和复算命令](../../records/reports/rise-early-spin/README.md)。

### 为什么能提前预警却挽不回成绩

打开[两段慢放](../../records/reports/rise-second-spin/aligned.mp4)。先看左上角合格1拍的677号，记下提醒出现的步号。再看[全批第401步](../../records/reports/rise-second-spin/batch-401.png)，右边两格的鸭子看起来都站着，实际转速却都超过了1rad/s。

在XGO-Duck目录打开PowerShell，复制第一条命令。

```powershell
Import-Csv records/reports/rise-second-spin/cutoff.csv |
    Where-Object { $_.second } |
    Format-Table schedule,arm,second,trigger,first_bad,latest_action,stable
```

找stable等于1的那一行。second是第407步，first_bad是第401步。它在第407步确实预警了之后的左脚卸力，但比第一次失分晚了6拍，即120ms。要改变第401步读到的姿态，最迟得在第400步发令。所以latest_action是400。这个数只说明最迟时刻，实际刹住转身可能还要更早。

再看较早的全批验收。下面每个场景有甲、乙两行。

```powershell
Import-Csv records/reports/rise-second-spin/fixed.csv |
    Where-Object { $_.role -like 'phase-*' -and $_.world -in '297','439','677' } |
    Format-Table role,world,first_bad,last_bad,stable,start_failed
```

677号两行的first_bad与last_bad都是401，说明确实只差这一拍。297号乙从401到550步都不合格。即使修好677号，仍需另外一个场景在两遍中都恢复，才能达到共同新增至少2例的要求。[对照原始得分和曲线](../../records/reports/rise-second-spin/README.md)

### 左脚载荷明明大于零为什么还扣分

先打开[三路同步慢放](../../records/reports/rise-spin-order/contact.mp4)。白线是当前时刻，下面的橙色格代表左脚没有受力。看最右边的机器人，它在0ms时只有一格橙色。每格4ms，左脚很快又接住了。再看左边两格，橙色持续多久？

在VS Code的PowerShell中进入XGO-Duck目录，复制下面一段。只需要已经下载的表格。

```powershell
Import-Csv records/reports/rise-spin-order/loss.csv |
    Format-Table schedule,arm,k,zero_ms,last,flag,fresh,next_solve,stable
```

按顺序看最后一行的三个时刻。

1. **刚才发生了什么**　last为0。第420步最后一次物理求解时，左脚没有受力。
2. **这一拍怎么评分**　第421步接触标志flag仍然为0，这一拍扣分。按新姿态刷新得到的fresh约0.278，说明此刻左脚已经可以承担约27.8%的体重。
3. **下一次有没有接住**　next_solve约0.264，左脚在接下来的求解中也确实受力。整段合格146拍，另外3拍因机身转得太快失分。

第一、二行的zero_ms是72和56。算一下，分别是18和14个连续零载荷采样。试着在[零点前40ms](../../records/reports/rise-spin-order/contact--40.png)找出哪两遍机身仍在上升。打开[全部5遍记录](../../records/reports/rise-spin-order/unloaded.csv)还会发现两次只发生在控制器两次读数之间的短暂卸力。

### 为什么同一条命令还要换顺序再跑

[运行顺序对照图](../../records/reports/rise-spin-order/comparison.png)上方的每格是一遍。A是实验基准，B是右膝单拍减量。左图把候选排在中间，右图把候选排在两端。只看左图，两次候选甲都没站住。再看右图，同一个候选甲有一遍站满。只挑最好的一遍会漏掉什么？

```powershell
Import-Csv records/reports/rise-spin-order/comparison.csv |
    Where-Object { $_.one -like '*probe*' } |
    Format-Table schedule,one,two,load_ms,rate_ms,delta_ms
```

从第356步起计时。load_ms指两遍候选的脚底载荷差首次达到体重1%的时间，rate_ms指转速差首次达到0.02rad/s的时间。前两行算出208−164=44ms。后两行分别是252−252和216−216，都是0ms。说明在4ms采样下，交换运行顺序后看不到同样的提前量。最后对照[完整评分表](../../records/reports/rise-spin-order/README.md)，判断是否值得继续改右膝。

### 看着已经站住为什么还丢两拍

先打开[第401步画面](../../records/reports/rise-second-knee/step-401.png)。第二行是677号，最右边两格运行的是同一条改动。两格脚都落地了，为什么一格写着失分，一格写着合格？从[同步慢放](../../records/reports/rise-second-knee/phase.mp4)里看它们转身的速度。

在VS Code打开XGO-Duck目录，选择PowerShell终端，复制这一段。命令只读本地表格。

```powershell
Import-Csv records/reports/rise-second-knee/rotation.csv |
    Where-Object { $_.tag -eq '677' -and $_.arm -like 'probe-*' -and $_.k -in '401','402' } |
    Format-Table arm,k,rate,spin,tilting,gyro
```

1. 先看rate。它是仿真里机身实际转多快，评分要求每秒不超过1弧度。甲（probe-a）两拍约1.67、1.05，乙（probe-b）约0.30、0.53。甲正好少了两拍，150−2=148。
2. 再看spin。把它想成身体原地向左或向右转的速度，负号代表方向。甲第401步的绝对值已经有1.63。其余方向的转速大小tilting约0.33。把两者分别平方、相加、开方，就得到rate。最后一列gyro是控制器收到的传感器读数，评分用rate。
3. 打开[曲线](../../records/reports/rise-second-knee/comparison.png)，上排比较两遍，下排每条线代表一遍。第367步两图一起跳高。两个点之间隔了20ms，还不能说一定是脚先动。[核对原始记录和判据](../../records/reports/rise-second-knee/README.md)

### 模型多要了一个角度为什么关节目标没变

把控制器想成在每20ms检查一次关节目标。这次允许右膝的目标一拍最多增加0.04rad。打开[前100ms的复查](../../records/reports/rise-first-hundred/README.md)，只看297号反馈甲。

```powershell
Import-Csv records/reports/rise-first-hundred/joints.csv |
    Where-Object { $_.tag -eq '297' -and $_.arm -eq 'alternate-a' -and $_.joint -eq 'right_knee' } |
    Format-Table ms,prev,actual,output_change,sent_change
```

用40ms那行的actual减prev，约为−0.52991−(−0.56991)=0.04rad。这里的actual是执行器收到的目标角，实测膝角要另查。清空上一拍的模型动作后，模型请求差output_change约+0.249rad，但目标原本已到上限，所以最终发送差sent_change是0。换到20ms那行，原增量约0.02065rad，还能增加约0.01935rad。对照最后一列，看看算得是否一致。这次只在存档输入上重新计算，没有改动下一拍的观测。

### 为什么最后一个色块不能决定是否接手

打开[交接前60ms图](../../records/reports/rise-unload-duration/comparison.png)，看上面两行。每个色块代表4ms，蓝色表示头部没有垂直力。297号两遍各有6格蓝色，累计都是24ms。数一数最长连在一起的蓝色，甲有3格，乙有2格。两遍最后一格都是橙色。为什么乙可以交接？

在XGO-Duck目录的PowerShell运行下面一段，只读取表格。

```powershell
Import-Csv records/reports/rise-unload-duration/decisions.csv |
    Where-Object { $_.tag -eq '297' -and $_.arm -like 'alternate-*' -and $_.k -eq '352' } |
    Format-Table arm,total,longest,prior_bw,head_bw,role
```

**预期结果**　prior_bw是上一次求解记录，两个数都大于0。head_bw是发令时读到的载荷占体重的比例，甲约0.101，乙为0。查看role，甲是wait，乙是enter。其他条件已经满足，控制器按当前接触标记决定是否接手。比较[第352步画面](../../records/reports/rise-knee-feedback/step-352.png)和[动作慢放](../../records/reports/rise-knee-feedback/phase.mp4)，试着找出甲实际接手的步号。[核对答案](../../records/reports/rise-unload-duration/README.md)

### 为什么少了七个错误窗口仍不采用新方法

先打开[复遍677号曲线](../../records/reports/stand-brief-lift/comparison.png)。横轴为控制步，橙色叉号表示一只脚失去接触，空心圆是新检查拦下的时刻。看第414步和第415步，哪一步更需要被拦下？

```powershell
Import-Csv records/reports/stand-brief-lift/cases.csv |
    Where-Object { $_.world -eq '677' -and $_.event -eq '414' -and $_.group -eq 'repeat' } |
    Format-Table k,left,right,original,screen,peak,error
```

**先看脚，再看判断。** left为0表示左脚失去接触。original为1表示原方法确认支撑，screen为1表示加检查后仍确认。第414步左脚接触为0，两种方法都判为1。第415步两只脚都已恢复接触，新检查反而判为0。

**自己算一遍。** [关节明细](../../records/reports/stand-brief-lift/joints.csv)中第415步的左髋侧摆关节left_hip_roll从41格变为31格，实际走了−10格。本拍末速度为−15个计数，按[刻度换算](../../records/reports/stand-servo-resolution/README.md)推算约−14.996格，两者相差4.996格，超过首遍上限3.002格。位移变化很大时，脚已经重新着地了。

第415和418步被错误拦下，连带影响末步为561到567的7个窗口。不能把这些窗口算成找回了7次离地。[查看全部对照](../../records/reports/stand-brief-lift/README.md)

**再查一次切换。** 把下面命令的最后一列trial理解成“允许在电脑上试算”。它不向机器人发送命令。

```powershell
Import-Csv records/reports/stand-brief-lift/focus.csv |
    Where-Object { $_.role -eq 'selected-repeat' -and $_.world -eq '428' } |
    Format-Table fault,requested,timely,errors,locked,trial
```

正常包normal的trial为1。重复整包whole、惯性时间戳停更imu、关节有效位缺失joint三行的locked都为1，trial都为0。把428改为316，正常包也不能试算，因为第550步没有按时站稳。换回原厂模型后还需核对新推理对象的输出，见[电脑端回退演练](../../records/reports/slot-runtime-recovery/README.md)。

### 同样四个点为什么支撑位置会变

先打开[24ms静帧](../../records/reports/rise-replay-momentum/contacts-24.png)，只看左边上下两格。大圆里有个小圆，代表两个很近的点。圆点越大，该处向上托的力越大。把所有点的力合成一股，十字就是它的作用位置，叫压力中心。图里两次都是4个点。先猜十字会不会重合，再用表格验证。

在VS Code打开XGO-Duck目录，从“终端”菜单打开PowerShell，复制下面一段。它只读文件，无需启动仿真。

```powershell
Import-Csv records/reports/rise-replay-momentum/distribution.csv |
    Where-Object { $_.mode -eq 'motor' -and $_.one -eq '677-1-1-a' -and $_.elapsed -eq '24' -and $_.region -eq 'left' } |
    Format-List points1,points2,force1_N,force2_N,cop_mm,H_before,H_after
```

**读结果**　前两项都是4。两次垂直力约4.136N和3.900N，压力中心相距6.01mm。最后两项是整机角动量差，单位mN·m·s。把命令里的677-1-1-a换成677-3-1-a再看。此时同样是4个点，压力中心只差约0.005mm。对照这两行，你能看出只数接触点会漏掉什么。

**再试一步**　看慢放右列32ms，两遍头部都还有力，但一遍2个点，另一遍1个点。再过4ms，只有一遍仍有力。接触点数、受力位置和是否卸载是三个不同的问题。

[接触慢放](../../records/reports/rise-replay-momentum/contacts.gif) · [方法和完整结果](../../records/reports/rise-replay-momentum/README.md)

**判断接触点为什么改变。** 打开[原位与平移对照图](../../records/reports/rise-contact-translation/comparison.png)，看上排蓝圈和橙叉。左图有一处蓝圈找不到附近的橙叉，移近坐标原点后两者几乎重合。自己查一次同一对记录。

```powershell
Import-Csv records/reports/rise-contact-translation/pairs.csv |
    Where-Object { $_.one -eq '677-1-1-a' -and $_.region -eq 'left' -and $_.ms -in '24','40' } |
    Format-Table ms,orig_mm,shift_mm,sensor_equal_34
```

24ms那一行，原位点集距离约35.71mm，平移后不足0.00005mm。最后一列为1，表示这对记录在本拍发令前的34项反馈完全相同。40ms那一行，两种位置都相差约1.99mm。每一行都是单独取原记录重算，不能当作平移后小鸭接着走了16ms。[详细条件和结果](../../records/reports/rise-contact-translation/README.md)

**试着判断是否应该加快转动。** 打开[逐遍读数](../../records/reports/rise-contact-translation/observations.csv)，只看mode为fixed的行。gyro是第349步的转速大小，good是随后三拍里头部无力且两脚达到载荷要求的次数，最多15次。

|第1组甲|第一次转速与次数|第二次转速与次数|
|---|---|---|
|677号|0.117150rad/s，6次|0.117137rad/s，7次|
|297号|0.071328rad/s，7次|0.081593rad/s，8次|

两组都增加1次，但一组转速略降，另一组上升。仅凭这张表就统一加快转动，缺少共同依据。再看[全部配对](../../records/reports/rise-contact-translation/screen.csv)中的gyro_higher和gyro_lower，分别数出同一对里转速更高的那遍有多少次表现更好或更差。这里比较的是样本中的对应关系，不能证明转速变化导致了支撑差异。

### 两遍膝角都够了为什么晚一步接手

**先看图。** 打开[677号第355步](../../records/reports/rise-knee-feedback/step-355.png)。第2行是677号，右边两格分别是反馈甲和反馈乙。看画面上方的“接手”和“等待中”。[同步慢放](../../records/reports/rise-knee-feedback/phase.mp4)会在关键步多停一会儿。

**再看表。** 在VS Code打开XGO-Duck文件夹，打开PowerShell终端，复制以下命令。只读取本地记录，无需安装仿真环境。

```powershell
$folder = 'records/reports/rise-knee-feedback'
Import-Csv "$folder/handoff.csv" |
    Where-Object { $_.tag -eq '677' -and $_.step -eq '355' } |
    Format-Table arm,step,sensor,prior_head_bw,head_bw,head,entry

Import-Csv "$folder/pairs.csv" |
    Format-Table tag,original_a,original_b,candidate_a,candidate_b,gain
```

第一段输出两行。sensor是两侧膝角分别取绝对值再求平均。甲约38.43°，乙约38.41°，都超过38°。prior_head_bw为前一段求解里的头部载荷，两行都是0。看head_bw这一列，发令当下甲仍是0，乙约0.127，相当于体重的12.7%。head为1代表头还碰着地面，站立控制要再等。最后的entry列告诉你甲在355步接手，乙在356步接手。

第二段数第401至550步中合格了几拍。677号的candidate_a是150，candidate_b是0。只看最好的那遍就会漏掉这个问题。gain为1要求固定名单中的同一个编号在两遍原控制都未通过，两遍候选都实际改令而且都通过。

**自己换个编号。** 把第一段的677和355换成297和352。仍然两遍膝角都够，这次等待的是甲。对照[头部载荷曲线](../../records/reports/rise-knee-feedback/contact.png)，先看横轴零点，再找前4ms的读数。每一步控制有20ms，其中包含5次4ms求解。

[完整反馈角复验](../../records/reports/rise-knee-feedback/README.md) · [从第175步开始的交接配对](../../records/reports/rise-handoff-peers/README.md)

**进阶练习**　打开[头部几何表](../../records/reports/rise-feedback-head/geometry.csv)，找297号在−68ms的两行。两行height_um都小于0，意味着按网格计算头部最低点都略低于地面。原位的count却是0和2。只平移水平坐标后，shift_count都变成2。再看677号−100ms，两列都是甲2、乙0。两个场景出现相似的头部受力差，原因可能不同。[对照图和复查命令](../../records/reports/rise-feedback-head/README.md)

### 四个触点为什么撑不住

用时约3分钟。先看[左脚受力图](../../records/reports/rise-sole-regions/comparison.png)右上角。蓝色是原样，橙色是左踝目标减小0.001rad。想象把左脚底分成田字格，靠小脚趾的是前外侧，靠脚跟外缘的是后外侧。看哪一格受力，再看整只脚有没有离地。

在VS Code打开XGO-Duck文件夹。选择“终端→新建终端”，使用PowerShell。下面的命令只读已下载的表格，无需启动仿真。若提示找不到路径，先用`Get-Location`确认当前目录最后一级是XGO-Duck。

```powershell
Import-Csv 'records/reports/rise-sole-regions/regions.csv' |
    Where-Object { $_.kind -eq 'exact' -and $_.tag -eq 'run1a' -and
        $_.role -in 'base1','change1' -and $_.ms -in '52','56','68' } |
    Format-Table role,ms,rear_out_um,front_out_N,rear_out_N,left_N
```

应看到6行。base1是原样，change1是改动。找56ms的两行，rear_out_um是后外侧最低点相对地面的高度，单位为微米。原样约+0.46，改动后约−0.84。再看前外侧和后外侧两列，原样前外侧1.29N，改动后后外侧0.76N。此时整脚仍有力。到68ms，改动组最后一列才变成0。[对照慢放](../../records/reports/rise-fixed-sole-677/replay.mp4)看后半段，第1行左两格是原样，右两格是改动。

自己试一次。把run1a换成run2a，再找56ms的两行。两行后外侧都有力。相同的指令变化，在不同的起始姿态上效果不同。[完整分析](../../records/reports/rise-sole-regions/README.md)

### 只离地一拍为什么会错46次

先看[连续路线复遍的逐拍图](../../records/reports/stand-route-freshness/comparison.png)右上角。绿色表示通过，橙色叉号表示未通过。584号第555步只有最上面一行打叉。仿真里左脚离地，关节和惯性读数仍像在站立。

```powershell
$folder = 'records/reports/stand-route-freshness'
Import-Csv "$folder/examples.csv" |
    Where-Object { $_.world -eq '584' -and $_.step -in '554','555','556' } |
    Format-Table step,valid,imu,vote,judge

Import-Csv "$folder/disagreements.csv" |
    Where-Object { $_.rule -eq 'three' } |
    Format-Table world,issue,first,last,count
```

第一张表中valid是仿真三项检查，imu看惯性，vote看关节，judge是组合判断。第555步从左到右应为0、1、1、1。第二张表中fp是误确认，miss是漏确认。找584号的first与last。检查第555步结束的150拍会包含这次离地。往后挪到第600步结束，窗口从第451步开始，仍包含第555步。因此600−555+1=46个窗口都受影响。它们来自一次离地。

再看316号。第409步左脚离地，正常读数能发现。若第408至409步都重复第407步的关节票，异常就被遮住了。[停更试验和复查命令](../../records/reports/stand-route-freshness/README.md)

### 左踝角度减小为什么反而卸力

**用两张截图找区别。** 先看[从第363步恢复](../../records/reports/rise-fixed-sole-677/pulse-68.png)，再看[从第365步发令前恢复](../../records/reports/rise-fixed-sole-677/exact-68.png)。两张图都停在68ms。只看第一行，前两列为原样，后两列为改动。红点表示这一刻左脚没有竖向力。第一张图红点在左边，第二张图红点在右边。[两段同步慢放](../../records/reports/rise-fixed-sole-677/replay.mp4)

为什么恢复位置这么重要？一个控制步20ms，内部求解5次。从第363步出发，改令前还有10次求解，细微的差异可能已经改变触地状态。把快照存到第365步，才能让四遍在发令前的位置和速度一致。即便这样，后续求解仍会有差异，所以要重复。

**用数据复查。** 在VS Code打开XGO-Duck文件夹，在PowerShell里运行下面两段命令。仅读取已有的表格。

```powershell
$folder = 'records/reports/rise-fixed-sole-677'
foreach ($file in 'pulse-pairs.csv','exact-pairs.csv') {
    Write-Output $file
    Import-Csv "$folder/$file" |
        Where-Object { $_.tag -eq 'run1a' } |
        Format-Table tag,base1,base2,change1,change2
}

Import-Csv "$folder/ankle-moment.csv" |
    Where-Object { $_.tag -eq 'run1a' -and $_.pair -eq '1' -and $_.ms -in '52','56','60','68' } |
    Format-Table ms,motor_diff,ground_diff,angle_diff,vertical_diff
```

第一张表数的是左脚零载荷次数，越少越好。第1组甲第一轮依次为1、1、0、0，第二轮为0、0、1、1。这里的0表示整段都有力。

第二张表只看发令前恢复的第一对，所有差值都是改动减原样。motor_diff是电机力矩差，ground_diff是地面对左踝的力矩差，两者单位均为毫牛米。56ms时电机力矩差约−0.61，地面力矩差约+9.89。可以把力臂想成推门时手离门轴的有效距离。用同样大小的力推门，推的位置不同，转动效果也不同。看angle_diff这一列，56ms还是负数，60ms就转正了。最后看vertical_diff，68ms改动后左脚比原样少承受约1.94N。

[力矩曲线](../../records/reports/rise-fixed-sole-677/moment.png) · [完整报告与独立复算](../../records/reports/rise-fixed-sole-677/README.md)

### 看起来都站稳了为什么差一拍

**先看动作。** 打开[16格慢放](../../records/reports/rise-ankle-677-repeats/ankle.mp4)或[第401步截图](../../records/reports/rise-ankle-677-repeats/step-401.png)，只看第二行。前两格没有改右踝，后两格只把第363步右踝增加的角度减半。所有格子都是677号。第401步开始计分，连续150拍才算站稳。

**自己算。** 在VS Code打开XGO-Duck文件夹，打开PowerShell终端。复制下面的命令，仅读取已经保存的表格。

```powershell
$folder = 'records/reports/rise-ankle-677-repeats'
Import-Csv "$folder/window.csv" |
  Where-Object { $_.tag -eq 'run2' } |
  Format-Table arm,first_score_speed,valid,invalid
Import-Csv "$folder/solve_pairs.csv" |
  Where-Object { $_.tag -eq 'run2' -and $_.rule -eq 'original' -and $_.ms -in '56','60','64' } |
  Format-Table ms,left_points_a,left_points_b,left_N_a,left_N_b
```

1. 第一张表按名称找，不按行号找。original-a是原样甲，alternate-b是减半乙。valid是合格拍数，invalid是失分步号。减半乙的第一拍转速为1.0018189rad/s，超过1rad/s。先比较原始数值，再四舍五入，就能看出为什么只有149拍。
2. 第二张表每行隔4ms，a和b分别指原样甲和乙。先看左脚受力点数，再看左脚竖向力。60ms时甲为0N，乙约2.66N。64ms甲又超过6N。这段变化比相邻两帧视频的20ms更短，适合看[载荷曲线](../../records/reports/rise-ankle-677-repeats/comparison.png)。[完整复查](../../records/reports/rise-ankle-677-repeats/README.md)

**再练一次。** 另取历史数据，模拟一小段时间没收到新反馈。

```powershell
Import-Csv 'records/reports/stand-repeated-frame/affected.csv' |
  Format-Table length,role,world,start,end,true_misses,gate_misses
```

预期出现6行。逐行检查start和end，每个区间都包含410。world都是677，role都是floor-b。实际未通过的是第409、421步，估计器只在410步发现异常。旧值遮住这一拍，就会把整段误判为站稳。这里的6行是同一历史记录的6种用法。[判断依据与模拟包编号](../../records/reports/stand-repeated-frame/README.md)

### 为什么同一时刻头部读数会不同

打开[677号曲线](../../records/reports/rise-head-onset-677/onset.png)，看上图60ms的竖线。折线表示最后一次物理求解刚结束时的载荷。空心菱形是环境重新计算接触后，控制器发出下一条指令前读到的载荷。两次读取之间，仿真时间没有前进。

在XGO-Duck目录打开PowerShell。下面三段只读本地表格。

```powershell
$folder = 'records/reports/rise-head-onset-677'
Import-Csv "$folder/controls677.csv" |
  Where-Object { $_.k -eq '350' } |
  Format-Table role,prior_exit_bw,head_bw,head_flag
Import-Csv "$folder/solves677.csv" |
  Where-Object { $_.ms -eq '28' -and $_.role -like 'ankle-*' } |
  Format-Table role,left_points,left_max_x_mm,left_N,head_N,rate_after
Import-Csv "$folder/translation.csv" |
  Where-Object { $_.tag -eq '439a' -and $_.shift -eq '0' } |
  Format-Table group,original,only_forward,flips
```

1. **对照两次读取。** 第一张表看ankle-a。prior_exit_bw约为0.1142，乘100就是体重的11.42%。head_bw为0，表示刷新后读到的头部载荷为零。再看ankle-b，刷新后仍为体重的10.25%。
2. **往回找差异。** 第二张表看第28ms。left_points同为4，left_max_x_mm却从约63变为38。这一列是受力点相对机身原点沿世界X轴的最大距离。在[接触慢放](../../records/reports/rise-head-onset-677/contacts.mp4)里对比两侧绿色圆点的位置。
3. **一次只换一个量。** 第三张表比较439号的原样与右膝对照。看flips列，单独替换高度时，8组几何组合都改变了远侧接触分类。这里数的是几何变化次数，站稳仍要检查完整150拍。[报告和复查命令](../../records/reports/rise-head-onset-677/README.md)

### 为什么改了右膝却要回看右踝

打开[同步慢放](../../records/reports/rise-knee-brake-probe/knee.mp4)，上行439号，下行677号。先看第367步的目标变化，再看第401步是否合格。复制下面的命令，检查实际下发情况。

```powershell
$folder = 'records/reports/rise-knee-brake-probe'
Import-Csv "$folder/scores.csv" |
  Format-Table tag,arm,fork,proposal,actual,changed,stable
Import-Csv "$folder/prefix.csv" |
  Where-Object { $_.tag -eq '677' -and $_.prior -eq 'alternate-a' } |
  Format-Table field,first,first_unequal,at_ankle_step,prior_ankle,current_ankle
```

第一张表的changed为1表示右膝确实改令。439号两行对照都为1，但stable均为0。677号的changed全为0，合格拍数仍可能相差1拍。不能把这个差值算作右膝有帮助。

第二张表把本轮677号与上次右踝对照甲放在一起。first是起点，first_unequal是首次出现数值差异的步号。v表示速度，loads表示载荷，均从第348步出现差异。右踝按同一规则在第363步发令，但两轮发出的目标已经不同。回看更早的读数，能避免把干预前的差异算到后来改动上。[完整核对](../../records/reports/rise-knee-brake-probe/README.md)

打开[第347至363步分项读数](../../records/reports/rise-knee-brake-probe/early677.csv)，在k列找350。head_bw表示头部载荷占体重的比例，head_contact表示接触标记。上轮和本轮分别约为10.26%和9.67%，两次接触标记却都是1。接触是否存在和承担多少重量需要分别查看。

### 两个场景为什么要看不同步号

[打开对齐图](../../records/reports/rise-spin-reversal/reversal.png)。橙色代表439号，蓝色代表677号。两者转向反转的时间差4拍。把各自的反转拍记成0，向右数5拍，分别对应第372步和第376步。

```powershell
Import-Csv records/reports/rise-spin-reversal/turn.csv |
  Where-Object { $_.rel -eq '5' } |
  Format-Table tag,arm,k,wz,total,right
```

第一列tag是场景，k是原步号。wz是绕竖直轴的转速，total是地面合力矩，right是右脚贡献。观察8行数据。两个场景的wz都为负，677号的total为正，439号为负。把5改成6再查一次，符号关系保持。右脚何时出现差异可以看[分解表与逐步解释](../../records/reports/rise-spin-reversal/README.md)。

### 如何确认是右踝改令起了作用

先打开[四组同步慢放](../../records/reports/rise-ankle-ninth/ankle.mp4)。每行是一个场景，从左到右为双膝交接原样甲、原样乙、右踝对照甲、右踝对照乙。在677号一行停到第363步，看看右踝目标变化。再看第401步，观察哪两格的合成转速低于1rad/s。

在VS Code打开XGO-Duck文件夹，在PowerShell终端粘贴下面几行。已有记录足够完成练习。

```powershell
$folder = 'records/reports/rise-ankle-ninth'
Import-Csv "$folder/scores.csv" |
  Where-Object { $_.tag -eq '677' } |
  Format-Table arm,fork,previous,proposal,actual,stable
Import-Csv "$folder/window.csv" |
  Where-Object { $_.tag -eq '677' } |
  Format-Table arm,first_score_speed,max_speed,valid,invalid
Import-Csv "$folder/pairs.csv" | Format-Table tag,original_a,original_b,candidate_a,candidate_b,gain,lost
```

1. **先看是否改令。** 上拍目标previous约为−0.870319rad，原定目标proposal约为−0.859893rad。两数相减得到上调量0.010426rad。取一半加回上拍目标，得到−0.865106rad，对应两行alternate的实际下发目标actual。这里减半的是变化量。
2. **再看是否站稳。** 第401步是评分起点。第二张表里，original-a的invalid列为401和402，original-b只有401。两行alternate的valid都为150。一次站稳要求第401至550步每一拍都合格。
3. **最后数有几个场景改善。** 第三张表的gain代表两次都从未通过变为通过。677号两行对照都通过，只计1个场景。把上面两处677替换成297，四遍都通过，实际目标相同，gain仍为0。

再换成439，观察[转速、左脚载荷和倾角曲线](../../records/reports/rise-ankle-ninth/timing.png)的右列。对照组先在第376步出现持续转速超限，后在第386步失去左脚接触。10拍相差200ms。图上画的是左脚载荷，接触标记另查[事件表](../../records/reports/rise-ankle-ninth/timing.csv)中的left_lost。[完整实验与四条复查命令](../../records/reports/rise-ankle-ninth/README.md)

### 如何读懂力矩差

打开[右脚力矩分解](../../records/reports/rise-shear-terms/terms.png)右下角的图。想象推门时，推的力量和手离门轴的距离都会影响门怎么转。这里比较的是右脚与地面之间的水平力，以及脚底受力位置到全身质心的水平距离和方向。站立接手的那一拍记作第0拍。

```powershell
$folder = 'records/reports/rise-shear-terms'
Import-Csv "$folder/terms.csv" |
  Where-Object { $_.world -eq '297' -and $_.age -eq '12' -and $_.reference -eq 'phase-b' } |
  Format-Table force,arm,couple,total
Import-Csv "$folder/proposal.csv" |
  Where-Object { $_.applicable -eq '1' } |
  Group-Object hold | Select-Object Name,Count
```

第一行结果用补录甲减补录乙。force是水平力变化的贡献，arm是力臂变化的贡献，couple是脚底不同接触点形成的剩余力偶变化。三项相加得到total，约为23.42mN·m。把age从12改成11，观察水平力项如何变化。

第二个表按合格拍数分组，Name为150的Count是5。这表示拟议的控制规则会作用到5条已站稳的记录。需要从同一状态做对照，才能判断改动之后还能否站稳。[完整方法](../../records/reports/rise-shear-terms/README.md)

### 为什么两次都走到第405步却只有一次站稳

先看[四路慢放](../../records/reports/rise-turn-wrench/handoff.mp4)的第一排。左两列是从交接前快照开始的局部试验，右两列是从第175步重新起身的补录。第401步暂停，看右边两列的转速。

**先算时间。** 在XGO-Duck目录打开PowerShell。命令只读记录。

```powershell
$folder = 'records/reports/rise-turn-wrench'
Import-Csv "$folder/clock.csv" |
  Where-Object { $_.world -eq '297' -and $_.series -eq 'observed' } |
  Format-Table role,entry,advance_before,skip,entry_clock,hold
```

甲在第352步接手，加上之前跳过的31拍和本次跳过的22拍，得到路径第405步。乙为351＋31＋23，也等于405。路径步号说明控制器读到了动作表的哪一行。两次小鸭实际的脚掌位置和转速仍可能不同。

**再找差异。** 打开[相对交接时刻的对照曲线](../../records/reports/rise-turn-wrench/paired297.png)，绿色范围是三条最后3秒都站稳的记录，橙线是失分的补录甲。运行下面的命令。

```powershell
Import-Csv "$folder/onsets297.csv" |
  Where-Object { $_.factor -eq '1.0' -and $_.metric -in 'right_Nm','world_spin' } |
  Format-Table metric,threshold,age,k_a,k_b
```

right_Nm表示右脚让机身绕竖直方向转动的力矩，world_spin是躯干沿该方向的转速。看age列，前者从接手后第12拍起持续偏离，后者从第14拍起持续偏离。相差2拍，约40ms。把1.0替换成0.5和2.0各试一次。这两行的起点都没变。再把right_Nm换成left_N，看看左脚竖直载荷的起点为什么更依赖判据。[完整记录和解释](../../records/reports/rise-turn-wrench/README.md)

### 为什么局部站稳还要从更早的状态重跑

先看[局部四场景慢放](../../records/reports/rise-knee-phase/phase.mp4)的第一行。297号左边两格按原控制起身，右边两格按双膝目标选择交接时机。交接就是从起身动作切到站立控制。每拍20ms。第347步到第352步差5拍，也就是100ms。

**第一步，找出多等了什么。** 在VS Code打开XGO-Duck目录，使用Windows PowerShell运行下面的命令。这里只读文件，无需启动仿真或连接小鸭。

```powershell
$localFolder = 'records/reports/rise-knee-phase'
Import-Csv "$localFolder/motion.csv" |
  Where-Object { $_.tag -eq '439' -and $_.arm -eq 'alternate-a' -and $_.k -in '348','349' } |
  Format-Table k,phase,head,ready,entry
```

第348步，phase约为36.09°。它来自上一拍左右膝**目标角**分别取绝对值后求平均。head为1，表示头部仍接触地面，ready为0。第349步头部离地，保护允许交接。entry在两行都写349，因为它记录整段实际交接的步号。

**第二步，自己判一遍成绩。** 下载工程后，用浏览器打开本地[逐拍复查页](../../records/reports/rise-knee-batch/review.html)，选择223号。从第401步拖到第550步。原控制甲合格0拍，乙合格150拍。两遍表现不一致，候选必须保留这个场景。按同样方式检查297号和677号。色带中任意一拍失分，最后3秒就没有连续站稳。

**第三步，检查前段是否已经改变。** 打开[全批同步慢放](../../records/reports/rise-knee-batch/batch.mp4)，再运行以下命令。

```powershell
$batchFolder = 'records/reports/rise-knee-batch'
Import-Csv "$batchFolder/focus.csv" |
  Where-Object { $_.world -eq '297' } |
  Format-Table role,entry,stable_controls,timely,terminal,roll,complete
Import-Csv "$batchFolder/divergence.csv" |
  Where-Object { $_.world -eq '297' -and $_.reference -eq 'local-prefix' } |
  Format-Table role,through_state,first_actual_rad_gt_0p00002,first_target_rad_gt_0p00002
```

第一张表的最后四列依次是按时起身、最后150拍全部合格、获准滚翻和三项都通过。第二张表比较全批与局部试验的前段，最后两列分别给出实测关节角、已收到的目标角首次相差超过0.00002rad的步号。空白表示比较区间内没有超过。这个小数用来找变化的先后，评价是否站稳仍看原有标准。

看selected-first这一行。实测角在第177步先超过复查差值，指令在第304步才超过。再看[实际是否改令](../../records/reports/rise-knee-batch/handoff.csv)的effective列。297号候选甲（phase-a）为0，虽然站稳了也不能把功劳算给新规则。换到677号，第401步两遍都超速，下一拍才回到1rad/s以内。

**自己复算。** 在同一目录执行`python scripts/validation/recount_rise_knee_batch.py`。应核对3584条结果。把输出中的common与[逐例复验结论](../../records/reports/rise-knee-batch/comparison.json)对照。只有固定8例里两遍原控制都未通过、两遍候选都实际改令且三项均通过的同一场景，才算共同恢复。

**再试一次对齐。** 打开[两种对齐方式](../../records/reports/rise-knee-batch/onsets.csv)。筛选metric为wz、threshold为0.1、steps为3的两行。clock按相同步号比较，甲、乙的起点都是396。entry先把站立接手那一拍当作0，向后数40拍。甲从354走到394，乙从355走到395。步号不同，但都指向评分前的那段转动。

**脚掌的转速能直接归到脚踝吗？** 在下面这张表里，trunk是躯干转动，relative是髋、膝、踝关节对右脚掌转动的合计贡献，foot是两者之和。三列都沿世界竖直轴，单位为rad/s。

```powershell
Import-Csv records/reports/rise-turn-history/spin.csv |
  Where-Object { $_.k -eq '380' } |
  Format-Table role,trunk,relative,foot
```

以全批甲（phase-a）为例，−0.2793加−0.5006约等于−0.7799。把四行中的relative从小到大排一排。局部两行都落在全批两行之间。这就是为什么看到右脚转得不一样，还要先扣掉躯干带来的转动。[对照曲线与解释](../../records/reports/rise-turn-history/README.md)

### 为什么同一拍头部有力又没力

先看[第391步定格图](../../records/reports/rise-pivot-contact/frame-155.png)和[297号四路同步慢放](../../records/reports/rise-pivot-contact/pivot.mp4)。青线是两踝连线的转速，橙线是身体的转速。看第三格，青线已经在零线下方，橙线仍在上方。再看第四格，它有两次转向。要查起因，先把不同录像的时钟分开。

**练习一　核对谁先转。** 在VS Code中打开XGO-Duck目录，打开PowerShell，复制下面几行。只读表格，无需显卡或连接机器人。

```powershell
$folder = 'records/reports/rise-pivot-contact'
Import-Csv "$folder/events.csv" |
  Where-Object { $_.tag -eq '297' } |
  Format-Table arm,line_all_ms,spin_all_ms,lag_ms
```

找左膝保持甲（alternate-a）。以第391步为0ms，两踝连线在−20ms转向，躯干在+8ms转向。自己算一下，8减去负20等于28ms。保持乙（alternate-b）的最后一列是−12，表示这次反过来，躯干先转。两个时间栏中各列了两次事件，这一列比较各自最接近0ms的事件。空白表示检查范围内没有找到符合条件的事件。

**练习二　区分求解中的力和发令前的读数。** 以下切换到更早的[最少等待1拍试验](../../records/reports/rise-load-timing/README.md)。每次发令相隔20ms，期间物理引擎每4ms计算一次，共5次。把第347步发令前设为0ms。40ms到达第349步。

```powershell
$folder = 'records/reports/rise-pivot-contact'
Import-Csv "$folder/handoff.csv" |
  Where-Object { $_.end_ms -eq '40' } |
  Format-Table arm,solve_bw,next_control,next_head_flag,next_bw,entry
```

1. 读等待乙（legacy-b）的solve_bw。第36至40ms这次求解里，头部承受的力是0。
2. 物理引擎更新姿态，再看next_head_flag和next_bw。第349步发令前，头部接触标志为1，载荷约占体重的13.6%。因此这一拍继续等待。
3. 看entry。乙在第352步才交给站立策略。对比等待甲（legacy-a），它在刚才那次求解里头部仍有力，更新后已经卸载，第349步就接手了。两次交接相差3拍，也就是60ms。

**自己检查一个推断。** 等待乙最终得150拍。是否把交接固定推迟60ms就能站稳？打开[接手后半秒统计](../../records/reports/rise-pivot-contact/entry.csv)，先筛选297号，再比较entry和stable。这里只观察到接触状态、接手时间与成绩一起变化。要证明固定等待的效果，还需要从分歧前同一状态改变等待时间，保留每拍原有保护，再做两遍对照。

[逐项读懂双脚的作用](../../records/reports/rise-pivot-contact/README.md) · [各场景转速](../../records/reports/rise-pivot-contact/scenes.png)

## 站起来了为什么还过不了

打开[左膝保持同步慢放](../../records/reports/rise-contact-pair/knee.mp4)。看第二排右侧两格，297号在第401步已经站起。绿色短线记录当拍合格，红色短线记录失分。把视频停在最后一帧，看绿色是否覆盖整条进度条。

```powershell
$pairDir = 'records/reports/rise-contact-pair'
Import-Csv "$pairDir/turn.csv" |
  Where-Object { $_.kind -eq 'current' -and $_.arm -like 'alternate-*' } |
  Format-Table arm,stable,first,last,peak,peak_speed,peak_spin,peak_other
Import-Csv "$pairDir/axes.csv" |
  Where-Object { $_.kind -eq 'current' -and $_.arm -eq 'alternate-a' -and [int]$_.k -in 390,391,392,405,411 } |
  Format-Table k,speed,spin,other,line,left_load,right_load
```

**先找失分原因。** 候选甲第405至416步转得太快，共12拍，所以只得138拍。候选乙第403至411步超限，共9拍，所以得141拍。每拍要求躯干角速度的大小不超过1rad/s。

**再看往哪转。** 想象从机器人正上方向下看。spin是绕竖直轴的转速，正负表示方向，other是其余方向合起来的大小。第411步候选甲的spin约为−3.10，other约为0.64。两者分别平方、相加、开方，得到总转速约3.16rad/s。超限的主要分量是绕竖直轴转动。

**往前找变化。** line表示从右踝指向左踝的连线从上方看转得多快。候选甲第391步line先变负，spin到第392步才变负。换成alternate-b，spin到第394步才变负。这个顺序帮你找到值得慢看的区间。判断脚掌是否在地面滑动还要看脚底接触点。[两踝连线与脚底运动](../../records/reports/rise-contact-pair/sole.png)展示了两者的差别。

[297号转速分解](../../records/reports/rise-contact-pair/turn.png) · [前后两轮成绩](../../records/reports/rise-contact-pair/scores.png) · [对照报告](../../records/reports/rise-contact-pair/README.md)

### 等了3拍，为什么还要等到第9拍

打开[677号的接手图](../../records/reports/rise-load-timing/head.png)。蓝色和橙色是同一条规则从同一起点跑的两遍。第347步首次允许接手，记成第0拍。每拍20ms，**至少等3拍**意味着第350步可以重新检查。你可以先猜猜两遍会不会一起接手。

在VS Code打开XGO-Duck文件夹，用PowerShell运行下面的命令。只读表格就可以做这道练习。

```powershell
$timing = 'records/reports/rise-load-timing'
Import-Csv "$timing/guard.csv" |
  Where-Object { $_.tag -eq '677' -and $_.arm -eq 'alternate-a' } |
  Format-Table k,age,observed_tilt,actual_tilt,head,blocked,entry
```

- 找到第348步。控制器看到的倾角约19.87°，仿真中实际约16.04°。控制器用前者判断，超过19°就得等。第349步也一样。所以即使把最短等待改成1拍，这两步仍然不能交接。
- 从第350步往下看。head为1表示头部接触地面。甲组到第356步才重新满足条件。用356减去347，实际等了9拍，合计180ms。把命令里的alternate-a换成alternate-b，乙组在第354步接手，实际等7拍。
- 打开[同步慢放](../../records/reports/rise-load-timing/wait.mp4)，找第二排右边两格。肉眼很难分辨4ms的接触变化，接着读下表。

```powershell
Import-Csv "$timing/repeat.csv" |
  Where-Object { $_.tag -eq '677' -and $_.head_positive_diff -eq '1' } |
  Select-Object -First 2 k,end_ms,a_head,b_head,max_command_delta
Import-Csv "$timing/pairs.csv" |
  Where-Object { $_.tag -eq '677' } |
  Format-Table tag,original_a,original_b,alternate_a,alternate_b,gain
```

第一行是第352步内、距起点116ms。a_head约0.124，表示这一小步头部承担了约12.4%的体重，b_head为0。再过4ms，两边对调。短暂出现一次0和控制器确认可以交接是两件事。看最后一张表，原控制甲乙都是0拍，候选甲0拍、乙150拍。要两遍都站稳才算共同恢复，因此gain为0。

[逐拍评分图](../../records/reports/rise-load-timing/windows.png) · [试验报告](../../records/reports/rise-load-timing/README.md) · [首次允许与实际交接的区别](../../records/reports/rise-ready-alignment/README.md)

### 怎么看脚掌到底压在哪里

打开[左脚受力图](../../records/reports/rise-sole-patch/sole.png)，只看左上角439号的橙框。原甲和候选甲各有4行，代表左脚前内、前外、后内、后外。内侧靠近另一只脚。橙框覆盖快照后的第76至80ms。颜色越深，地面向上托这块脚掌的力越大。

**先猜一下。** 3个点都有力，脚掌就一定踩得很平吗？

在VS Code打开XGO-Duck文件夹，选择PowerShell粘贴下面整段命令。只需要下载的表格。

```powershell
$footDir = 'records/reports/rise-sole-patch'
Import-Csv "$footDir/feet.csv" |
  Where-Object { $_.tag -eq '439' -and $_.ms -eq '80' } |
  Format-Table arm,count,width,front_inner_N,front_outer_N,rear_inner_N,rear_outer_N
```

找original-a和alternate-a两行，分别是原甲和候选甲。count是受力点数，width是最远两个点之间的水平距离，单位mm。原甲有4个点，跨度36.39mm。候选甲有3个点，跨度只有1.16mm。看最后4列，候选甲只有rear_inner_N约为3.71N，说明这些点挤在后内侧。把439换成677，看看是不是同一侧。答案是后外侧。

**再试一次。** 打开[右踝对照慢放](../../records/reports/rise-patch-pair/wait.mp4)。第一排是439号，左两格为原控制，右两格只调整右踝。视频主要看整段动作，4ms的一次受力要看[右踝对照受力图](../../records/reports/rise-patch-pair/sole.png)。两张图都是自己的原控制和候选配对。

```powershell
$trialDir = 'records/reports/rise-patch-pair'
Import-Csv "$trialDir/cross.csv" |
  Where-Object { $_.tag -eq '439' } |
  Format-Table test,arm,at80,front_ms,empty_ms,spin200,good
```

test为hip的4行来自右髋对照，ankle的4行来自右踝对照。先在同一组内把original-a和alternate-a配成一对，再看末尾为b的两行。at80是80ms那次求解中左脚受力的位置，front_ms和empty_ms分别是前200ms内前掌有力和整脚无力的累计时长。spin200是200ms时机身绕竖直轴转速的绝对值。good是评分期内合格的拍数，满分150。

右踝候选的前掌有力时间从172、172ms增加到180、184ms，但good仍为0。再对照[较早的起身慢放](../../records/reports/rise-wait-floor/rise.mp4)，看439号按支撑等待甲组和原控制首遍。两段的前端都略微下降，却只有按支撑等待甲组站稳。可以这样核对。

```powershell
Import-Csv 'records/reports/rise-patch-pair/history.csv' |
  Where-Object { $_.world -eq '439' -and $_.role -in 'selected-first','support-a' } |
  Format-Table role,entry,step30,step35,angle30,angle35,stable
```

这里的entry是站立接手步号。按支撑等待甲组在第358步接手，所以第30拍就是第388步。angle30约为+12.62°，前端朝上。原控制首遍第356步接手，第30拍是第386步，angle30约为−7.04°，前端朝下。两者到第35拍都减少了约半度。看清从什么姿态开始变化，比只记住“上升”或“下降”更有用。

[对照结果与复查入口](../../records/reports/rise-patch-pair/README.md) · [原控制的重复范围](../../records/reports/rise-patch-pair/repeat.png)

### 为什么看着转慢了最后仍没站稳

先打开[右髋限幅同步慢放](../../records/reports/rise-early-pair/wait.mp4)，只看第一排439号。左两格是原控制，右两格只把右髋前后摆动的目标每拍最多改动量减半。视频在第360步停一下，方便记住起点。第401步开始，底部每格绿色表示这一拍满足全部站稳条件。

**给自己一道题。** 如果只看改动后60ms，会不会选错方案？

打开VS Code的XGO-Duck文件夹，在PowerShell运行下面两段。它们只读表格，无需启动训练。在第一张表里，a和b表示两次独立恢复，dSpin表示候选转速绝对值减去原控制转速绝对值。负数表示转慢了。

```powershell
$pairDir = 'records/reports/rise-early-pair'
Import-Csv "$pairDir/response.csv" |
  Where-Object { $_.tag -eq '439' } |
  Format-Table rep,changes,dSpin60,dSpin140,dSpin200,old_good,new_good
```

60ms这一列约为−0.199和−0.216，到140ms一正一负，200ms变成+0.330和+0.340。最后两列是原控制和候选在150拍里有多少拍合格，均为0。把439换成223再看，两边都是150。这样你就知道脚本能区分站稳和失稳。

```powershell
$pairDir = 'records/reports/rise-early-pair'
Import-Csv "$pairDir/pressure.csv" |
  Where-Object { $_.tag -eq '439' -and $_.ms -in '116','156','200' } |
  Format-Table rep,ms,old_n,new_n,left,right,both
```

看[左脚接触曲线](../../records/reports/rise-early-pair/gap.png)的黄色窄条。116ms时old_n和new_n分别为4和0，表示原控制左脚有4个受力点，候选没有。左脚又很快接上了。录像在这一段每20ms才取一帧，单次4ms的变化要查表。

把脚对身体的转动影响一小段一小段累加，就是这里看的角冲量。left和right是每只脚累计角冲量的配对差，both是两者之和。甲组200ms时，左脚−1.018加右脚+0.130，约等于−0.888。439号本来就朝负方向转，合起来更助长这个方向的旋转。对照[累计曲线](../../records/reports/rise-early-pair/reversal.png)看乙组，试着自己算一次。答案约为−0.937mN·m·s。

再做个对照练习。打开[重力读数延迟复查](../../records/reports/stand-gravity-clock/README.md)，运行里面的命令。看677号第348步，旧倾角小于19°，新倾角大于19°。如果控制器收到旧数据，它会提前40ms交接。这个例子说明，分析起身时要同时确认读数对应哪一拍，以及真正发出命令的是哪一拍。

[右髋限幅对照完整记录](../../records/reports/rise-early-pair/README.md) · [从原始足底受力找线索](../../records/reports/rise-early-wrench/README.md)

### 为什么单拍看着更好却没有站稳

先打开[原控制的转速曲线](../../records/reports/rise-history-switch/timing.png)。上排的零点是站立控制器开始接管的一拍。曲线向上和向下代表两个相反的转动方向。下两排把第24至30拍放大，圈起来的点表示控制器改用真正发出的膝部目标作为记忆。

**先猜一猜。** 如果是切换引起最早的快速转动，圈出来的点应该在转动之前还是之后？

在VS Code打开XGO-Duck目录，在PowerShell中运行下面的命令。它按场景编号选出原控制的两遍，保留各自接手步号。

```powershell
$historyDir = 'records/reports/rise-history-switch'
Import-Csv "$historyDir/roster.csv" |
  Where-Object { $_.role -like 'selected-*' -and $_.world -in '439','677' } |
  Format-Table role,world,entry,first_growth,first_cap,first_switch
Import-Csv "$historyDir/rotation.csv" |
  Where-Object { $_.role -like 'selected-*' -and $_.world -in '439','677' } |
  Format-Table role,world,entry,spin3
```

看439号首遍。entry是第356步，spin3是接手后第7拍，first_switch是第27拍。加上接手步号，就是第363步开始连续快速转动，第383步才切换，相隔400ms。first_cap表示从第25拍起第一次达到左髋偏航限幅。每列的计时起点要先看清。

**再看一次真实的改动。** 在[同步慢放](../../records/reports/rise-left-knee-blend/wait.mp4)里，上两排分别是439、677号。每排左边两列保留原控制，右边两列只在切换时把左膝记忆改到两个目标的中点。视频来自新仿真，所以要重新读切换步号。

```powershell
$trialDir = 'records/reports/rise-left-knee-blend'
Import-Csv "$trialDir/summary.csv" |
  Where-Object { $_.tag -in '439','677' } |
  Format-Table tag,arm,control,trigger,yaw,stable
```

看control和trigger确认哪一步真的修改过。yaw表示当拍左髋偏航目标变了多少，单位为rad。stable表示最后150拍中有多少拍同时满足姿态、速度、高度、双脚接触和关节范围要求。用439号比较同一场景的原甲和候选甲，再用677号复查方向是否相同。

**自己查第378步。** 下面这条命令只保留677号两组甲的两拍记录。left_3、left_2、left_1是发令前三拍的左膝请求与实发角度差的绝对值。逐个相减，看是否连续两次都增加超过0.04rad。

```powershell
Import-Csv "$trialDir/switch.csv" |
  Where-Object { $_.tag -eq '677' -and $_.arm -like '*-a' } |
  Format-Table arm,k,modified,left_trigger,left_3,left_2,left_1
```

第378步两组的modified都是0，说明这一拍没有人为调整。候选甲alternate-a的left_trigger仍为1，原甲original-a为0。一次输入变化会影响下一次自动判断，这就是为什么值得让仿真继续跑到评分结束。

[历史数据复算](../../records/reports/rise-history-switch/README.md) · [闭环实验报告](../../records/reports/rise-left-knee-blend/README.md)

### 脚先离地还是身体先转起来

先打开[起身同步慢放](../../records/reports/rise-entry-ankle/wait.mp4)。第二行是677号。左两列是原控制，右两列只在接手第一拍让右踝少动0.02rad。对比[第352步](../../records/reports/rise-entry-ankle/step-352.png)和[第401步](../../records/reports/rise-entry-ankle/step-401.png)。如果画面里已经快倒了，怎么知道最先发生了什么？

**第一步，按时间找事件。** 在VS Code里打开XGO-Duck目录，选择“终端→新建终端”，在PowerShell中粘贴以下命令。只读表格即可完成本例。

```powershell
$folder = 'records/reports/rise-entry-ankle'
Import-Csv "$folder/events.csv" |
  Where-Object { $_.tag -eq '677' } |
  Format-Table arm,left_limit,spin3,left_off
```

看原控制甲组original-a。第378步左髋左右转动的目标增量达到上限，第385步开始连续3拍绕竖直轴快速旋转，第397步左脚才失去接触。每拍20ms，后两件事相隔12拍，也就是240ms。打开[转动与接触图](../../records/reports/rise-entry-ankle/spin.png)，用左栏中间和下方两条曲线核对顺序。视频显示的是合成转速，图中间画的是绕竖直轴的分量。

**第二步，看看模型记住了哪一个角度。** 沿用刚才的终端。模型会参考上一拍动作。有时它读到的是自己想发的目标，有时是经过限幅后真正发出的目标。这两个数都与传感器测到的关节角有区别。

```powershell
Import-Csv "$folder/switch.csv" |
  Where-Object { $_.tag -eq '677' -and $_.arm -eq 'original-a' -and [int]$_.k -in 378,379,380 } |
  Format-Table k,source,previous_left,sent_left,gap_left
```

第379步读到上一拍左膝请求约−1.064rad，实发约−0.141rad，差约0.923rad。source列从policy变为sent又变回policy。对照[左髋指令变化表](../../records/reports/rise-entry-ankle/policy.csv)的raw_delta和sent_delta，第379步模型想让左髋偏航目标减少0.1301rad，实际只减少0.0400rad。

**第三步，自己判断右踝改动值不值得保留。**

```powershell
Import-Csv "$folder/effects.csv" |
  Where-Object { $_.tag -in '297','677' } |
  Format-Table tag,rep,trigger,old_right20,new_right20,old,new
```

trigger为1表示确实改了右踝。两列right20表示20ms时右脚承受的体重比例。看677号甲组，0.5104降到0.4917，最后两列的合格拍数都是0。297号两遍原来都能站满150拍，改后仍然如此。这次改善了局部膝角响应，新增站稳场景为0。把第一条命令的677换成297再试。空白表示观察时段没有出现该事件。

[完整对照与复算命令](../../records/reports/rise-entry-ankle/README.md) · [右膝为什么还在反向转](../../records/reports/rise-entry-forces/README.md)

### 目标角增加后膝盖一定会跟着动吗

打开[膝踝实测对照图](../../records/reports/rise-knee-ankle-entry/entry.png)。左列是按支撑等待的甲组，右列是乙组。第0拍是控制器开始从起身过渡到站立的时刻。拿甲组297号试一下，在XGO-Duck文件夹的PowerShell终端运行以下命令。

```powershell
Import-Csv records/reports/rise-knee-ankle-entry/entry.csv |
  Where-Object { $_.role -eq 'support-a' -and $_.world -in '297','346' } |
  Format-Table world,k,right_knee,right_knee_actual,right,right_next,complete
```

找到297号的第355步。right_knee是新目标减旧目标，约+0.04rad。right_knee_actual是20ms后实测角减现在的实测角，约−0.00709rad。两项符号相反，说明控制器希望膝角增加的这一拍，关节还在沿原方向运动。右脚载荷由体重的46.2%增加到52.5%。

再看346号。它的实测膝角也在减少，complete却是1，说明这次最终通过。找一个同样现象却能通过的例子，是判断问题原因的重要一步。[查看完整数据与复算方法](../../records/reports/rise-knee-ankle-entry/README.md)。

### 为什么只改一拍还要看下一拍

假设你把颈部目标轻轻抬高一次，20ms后停止干预。控制器会沿用上一拍发出的目标来判断颈部是否还在下限。如果判断变了，下一拍的指令也可能变。我们用297号高载做一次不需要训练的复查。

**先看程序发了什么。** 在VS Code里打开XGO-Duck文件夹，用PowerShell运行下面的命令。只会读取项目里的表格。

```powershell
Import-Csv records/reports/rise-neck-hold/carry.csv |
  Where-Object { $_.tag -eq '297-high' } |
  Format-Table mode,rep,k,first_delta,second_delta,old_wait,new_wait
```

你会看到4行。tick表示目标只提高一个刻度，hold表示目标设为当时测到的颈部角度。a和b代表从同一快照重新跑的两遍。每行都与各自那一轮的原控制相比。first_delta与second_delta分别是首拍和下一拍的目标角差，单位为弧度。

看tick的a行。第一拍只差约0.00153rad，第二拍已经差约0.04153rad。为什么多了0.04rad？原控制上一拍的目标还在下限，old_wait为1，继续等。改过的目标已离开下限，new_wait为0，程序按原来的每拍限幅向下一处目标移动。用第二个数减第一个数，可以算出约0.04rad。

**再看小鸭实际做了什么。** 打开[指令和载荷图](../../records/reports/rise-neck-hold/response.png)。上排的0ms指令对应中、下排20ms的读数。先看中间一列，对照下表。

```powershell
Import-Csv records/reports/rise-neck-hold/response.csv |
  Where-Object { $_.mode -eq 'hold' -and $_.tag -eq '297-high' -and $_.arm -like '*-a' } |
  Format-Table arm,issued_ms,ms,requested,angle,head_bw
```

original-a是原控制甲，alternate-a是保持实测角甲。issued_ms是下发时刻，ms是读回时刻。requested是希望达到的角度，angle是实际角度。读回40ms时，原控制的head_bw为0，保持实测角一组约为0.1275，说明头部还在承担大约12.75%的体重。不能仅凭指令判断小鸭已经抬起了头。

**最后看接手与站稳。** 打开[同步慢放](../../records/reports/rise-neck-hold/wait.mp4)，找第二行左边的两遍原控制。再用下面的命令比较两轮均未调颈的记录。head是头部接触标志第一次不一致的步号，command是关节目标差第一次超过0.00002rad的步号。空白表示这项差异没有出现。

```powershell
Import-Csv records/reports/rise-neck-hold/repeat.csv |
  Where-Object { $_.tag -eq '297-high' } |
  Format-Table arm,head,command,tick_entry,hold_entry,tick_good,hold_good
```

original-b在第350步就有头部接触差异，指令到第351步才明显不同。两轮都没调颈，也能出现这种差异。比较新方法时，要先确认原控制有多稳定，再看新方法能否持续改善。

想继续追到4ms的物理求解过程，可以看[接触力与转速图](../../records/reports/rise-neck-force/balance.png)。沿第一列黄色区域往下看，下颌触地的时间不同，颈部和躯干转速差方向相反。[求解记录](../../records/reports/rise-neck-force/README.md)给出了分项计算，[保持实测角的试验报告](../../records/reports/rise-neck-hold/README.md)给出了完整成绩。

### 早接手就一定站得稳吗

先看[第401步截图](../../records/reports/rise-neck-tick/step-401.png)的第二行。左两格是原控制，右两格是只调了一次颈部角度的结果。每组都从相同姿态跑甲、乙两遍。右边最后一格已经倒下，为什么画面还写着“已接手”？因为接手只说明控制程序从起身切换到了站立。接下来还要连续站稳3秒。

**第一步，找出谁真的提前了。** 用VS Code打开XGO-Duck文件夹，选择“终端→新建终端”，把下面一段粘到PowerShell执行。命令只读文件，无须启动训练或连接小鸭。

```powershell
Import-Csv records/reports/rise-neck-tick/pairs.csv |
  Format-Table tag,rep,trigger,old_entry,new_entry,old_stable,new_stable
```

应该看到8行。tag是场景，rep的a、b代表甲、乙，trigger为1才表示真正改了指令。entry是接手步号，stable是第401至550步的合格拍数。每拍20ms，150拍全部合格才算通过。

* 看439号。两行都从361变成358，提前3拍即60ms，原来和现在都得150。提前接手没有增加通过数。
* 看297-high的b行。接手从351推迟到354，合格拍数从150变为0。打开[同步慢放](../../records/reports/rise-neck-tick/wait.mp4)，在第354步附近观察第二行最右格，再看到第401步。
* 看677号。两行trigger都是0。它能站稳，这次没有用到改动。

**第二步，找另一次失分。** 同一行第三格看上去站得挺好，为什么只有146拍合格？执行下列命令筛出从第401步开始不合格的拍。

```powershell
Import-Csv records/reports/rise-neck-tick/motion.csv |
  Where-Object { $_.tag -eq '297-high' -and $_.arm -eq 'alternate-a' -and [int]$_.k -ge 401 -and $_.good -eq '0' } |
  Format-Table k,speed,left,right
```

应看到第413、419、424、425步。第419步left为0，说明左脚没有接触地面。另三行的speed是机身转速，都超过了1rad/s。150减4就是146。可以对照[持稳曲线](../../records/reports/rise-neck-tick/handoff.png)复查。

**第三步，目标加了一个刻度，头为什么反而更低？** 打开[颈部响应图](../../records/reports/rise-neck-tick/response.png)，再按下列命令比较发出命令40ms后的甲组。数值均为调整后减原控制，单位为微米，1微米等于0.001毫米。

```powershell
Import-Csv records/reports/rise-neck-tick/geometry.csv |
  Where-Object { $_.ms -eq '40' -and $_.rep -eq 'a' } |
  Format-Table tag,base_um,rotation_um,neck_um,difference_um,old_head,new_head
```

297-high的头部最低点下降约21.46微米，其中机身转动对应下降18.36微米，颈部角度只对应下降0.22微米。439号的机身转动则对应上升26.36微米。要弄清头为什么碰地，需要把整个身体的姿态一起看。表里能读出各部分对高度差的贡献，哪股力先改变了转动还要看更密的采样。

**再练一次。** 打开[677号脚部接触记录](../../records/reports/stand-contact-refresh/changed.csv)，找到第421和422步。第421步刷新后左脚有4个接触点，第422步变成0个。把两拍一起看，就知道左脚离地的标记移到了下一拍。[接触刷新图](../../records/reports/stand-contact-refresh/refresh.png)也标出了这两拍。

[试验完整记录](../../records/reports/rise-neck-tick/README.md) · [固定电机输入的例子](../../records/reports/rise-motor-replay/README.md) · [脚部接触的两种时刻](../../records/reports/stand-contact-refresh/README.md)

### 设置少等一拍为什么反而更晚接手

打开[四行同步慢放](../../records/reports/rise-wait-transfer/wait.mp4)。看第二行297号高载。原规则至少等4拍，改后至少等3拍。第401步暂停，最左边站稳了，右边两列都失分。先别急着认定改动有害，查查两条规则在同一段输入上究竟会不会作出不同选择。

**第一步，比较同一行里的两个数字。** 在VS Code里打开XGO-Duck文件夹，把下面命令粘贴到PowerShell终端。只读表格即可。

```powershell
Import-Csv records/reports/rise-wait-transfer/prefix.csv |
  Where-Object { $_.tag -eq '297-high' } |
  Format-Table arm,wait,entry,original_on_prefix,three_on_prefix,good
```

wait是设置的最短等待拍数，entry是实际接手步号，good是150拍里合格了几拍。中间两个长列名表示把同一段输入分别交给原规则和3拍规则。四行依次得到351与351、354与354、357与357、355与355。同一行的结果都相同，换规则也不会让该段输入提前交接。

**第二步，找出为什么要等。**

```powershell
Import-Csv records/reports/rise-wait-transfer/guards.csv |
  Where-Object { $_.tag -eq '297-high' -and $_.k -eq '350' } |
  Format-Table arm,wait,phase,guards,head,sensed_tilt
```

第347步第一次有机会接手。等3拍到第350步，四行的观测倾角sensed_tilt都超过19°。其中三行还有头部接触，head为1。等到下一拍，最短等待要求两组都已满足，接下来取决于保护条件。

**第三步，固定指令看结果还会不会变。**

```powershell
Import-Csv records/reports/rise-contact-split/summary.csv |
  Format-Table run,head20,head40
```

这次是单独重放的四遍，依次编号。20ms时四遍头部都在接触，40ms时只有第3遍仍接触。对照[几何图](../../records/reports/rise-contact-split/clearance.png)最后两点，曲线上升越过零表示头部离地。再看[分析报告](../../records/reports/rise-contact-split/README.md)中36至40ms的一行，区分这一步求解时的支撑力与结束后的接触状态。

**自己练习。** 把第一条命令里的297-high改成677。会看到原规则在第352步接手，统一3拍在第354步接手，两遍合格拍数都从0变成150。表格中的空白表示已经切换控制，旧轨迹不能回答另一规则之后会怎样。再试读[惯性延迟例子](../../records/reports/stand-imu-shift/README.md)，查第409步判断错在哪里。

### 等3拍能让677号站稳吗

先打开[四列同步慢放](../../records/reports/rise-wait-third/wait.mp4)。左边两列等4拍，右边两列等3拍。甲、乙表示同样做法跑两遍。一拍是20ms。“已接手”表示控制器已经切换。想判断能否站稳，再看每列下方的分数条。

![第401步](../../records/reports/rise-wait-third/step-401.png)

**第一步，找出哪一列通过。** 在VS Code打开XGO-Duck文件夹，打开PowerShell终端。下面的命令只读取表格，不会启动训练。

```powershell
$folder = 'records/reports/rise-wait-third'
Import-Csv "$folder/summary.csv" |
  Sort-Object wait,arm |
  Format-Table wait,arm,first,entry,stable,first_miss,peak_rate
```

先看wait和entry。首次允许交接是第351步，等3拍就在第354步接手，等4拍在第355步。再看stable。第401至550步共150拍，3拍组两行都是150，4拍组是149和148。first_miss是首次失分的步号，留空表示全程合格。

**第二步，亲手查一拍。** 四列看起来都站着，为什么左边两列失分？在同一终端继续运行。

```powershell
Import-Csv "$folder/timing.csv" |
  Where-Object { $_.stage -eq 'third' -and $_.k -eq '401' } |
  Format-Table wait,arm,speed,sensed,lag
```

这次要看到4行。stage选third，只看本次同快照对照。speed是当拍实测转速，sensed是控制器读数，lag是观测滞后的拍数。用手遮住后两列，只看speed。4拍组为1.226和1.880rad/s，都超过1rad/s。3拍组约为0.256和0.254rad/s，都合格。

**自己试一遍。** 把401换成402。4拍甲的实测转速已降到约0.644rad/s，控制器仍读到约1.237rad/s。4拍乙实测约1.414rad/s，所以又少一拍。对照[转速图](../../records/reports/rise-wait-third/rates.png)看两条线相差多远。

[逐步解释和原始数据](../../records/reports/rise-wait-third/README.md) · [换一个快照看297号](../../records/reports/rise-wait-pair/README.md)

### 为什么297号站稳一次仍要再跑

这组练习只读文件。先看[甲组慢放](../../records/reports/rise-wait-floor/rise.mp4)和[乙组慢放](../../records/reports/rise-wait-floor/watch-rise.mp4)。两段最后一行都是297号。左列是原控制，中列按双脚载荷决定额外等待多久，右列增加一个条件，只有最近3拍观测倾角都超过15°才额外等待。

**第一步，查实际交接。** 在VS Code里打开XGO-Duck文件夹，在PowerShell终端执行下面三行。

```powershell
Import-Csv records/reports/rise-wait-floor/decisions.csv |
  Where-Object { $_.world -eq '297' -and $_.role -like 'floor-*' } |
  Format-Table role,first,delay,blocked,head_blocked,entry,tilt_skipped,stable
```

从左到右先读组名和首次可以交接的步号first。delay是额外等待的最少拍数。时间到了，原来的交接条件仍要满足，多等的拍数记为blocked，其中头部接地的拍数记为head_blocked。用first加delay再加blocked，结果应等于实际交接步号entry。每拍20ms。

**第二步，核对新增条件到底有没有改变决定。** tilt_skipped为1才表示新条件取消了额外等待。如果是0，继续沿用按支撑等待。最后一列stable是第401至550步中合格的拍数。甲为150，乙为0。再看[两次运行从哪一步出现差异](../../records/reports/rise-wait-floor/prefix.csv)，找297号的floor-a与floor-b。比较first_foot和eligible_a、eligible_b，判断两条轨迹在交接前是否已不同。

**第三步，找出谁两遍都改善。** 打开[正式复核结果](../../records/reports/rise-wait-floor/comparison.json)。先看两遍原控制共同遗漏的shared_omissions，再看每种方案的common。346号要另查是否退步，它属于观察组。

### 第408步如何用两个场景检查支撑判断

```powershell
Import-Csv records/reports/stand-foot-history/focus.csv |
  Where-Object { $_.k -eq '408' } |
  Format-Table world,arm,truth,predicted,triple,observed_rate,posture,combined
```

297号原控制甲和677号按延迟修正乙，真实接触truth都是right_only，表示只有右脚接触。关节相似的三个参考场景都让算法推测双脚接触。297号连续三拍都得到该判断，但观测转速已经达到5.629rad/s。677号观测转速为0.54117rad/s，前三拍没有连续确认。两行的combined都为0。单看这个例子很容易以为判断已经足够可靠，接着查[全部896例的复验](../../records/reports/stand-foot-batch/README.md)，关注被错过的合格窗口。

### 如何知道恢复的模型已经生效

文件保存在磁盘上。推理对象是程序已经加载到内存中的模型。先打开[三次回退记录](../../records/reports/slot-runtime-recovery/comparison.csv)，找files_changed等于3的三行。文件哈希已匹配，旧对象与原厂的最大请求差max_file_only_deg仍大于0。重新加载后，max_reloaded_deg才全部变成0。

```powershell
python scripts/validation/recount_slot_runtime_recovery.py
```

装有NumPy的Python会核对9条文件恢复记录和3150个关节请求值。计算方法是3次演练×3个模型槽×25帧×14个关节。[电脑端回退演练](../../records/reports/slot-runtime-recovery/README.md)只比较相同输入下的模型输出，实机验收另见[现场清单](../runbooks/hardware_acceptance_checklist.md)。

### 画面上有载荷为什么仍然扣分

打开[同步慢放](../../records/reports/rise-lag-pair/handoff.mp4)，看第二行右侧的677号。每20ms控制一次，仿真在这段时间里分5次计算运动。先看[第407步截图](../../records/reports/rise-lag-pair/step-407.png)，再在VS Code中打开XGO-Duck文件夹，选“终端→新建终端”，用PowerShell读取这四步。只需要下载工程文件。

```powershell
Import-Csv records/reports/rise-lag-pair/load_pairs.csv |
  Where-Object { $_.world -eq '677' -and $_.role -eq 'paired-b' -and [int]$_.k -in 406,407,408,409 } |
  Format-Table k,solved_left,decision_left,score_left
```

从左往右看控制步、最后一次求解的左脚载荷、下一次决策前刷新的左脚载荷、评分使用的接触标志。载荷为1表示承受整机重量。[曲线](../../records/reports/rise-lag-pair/contact.png)中第408步最后一次求解为0，刷新后约为0.370。评分标志依次是0、1、0、1，所以第406、408步都扣分。150拍中合格148拍。

**自己检查谁能计入正式验收。** 闭环表示策略每一步都根据新状态重新做决定。只回放原指令的场景无法检验新控制。读下面的表格，先看是否闭环，再看实际修正次数，最后看两遍各合格多少拍。

```powershell
Import-Csv records/reports/rise-roster-audit/coverage.csv |
  Where-Object { $_.stage -eq 'rise-lag-pair' } |
  Format-Table world,closed_loop,applied_a,applied_b,stable_a,stable_b
```

应有8行。152、176、404、428号的成绩空白，表示未测。677号实际修正30次和32次，成绩150和148。346号在视频里站稳了，却没有出现在这张表中。打开[名单复核](../../records/reports/rise-roster-audit/README.md)，看它属于哪一组。

### 只差一拍为什么还不能算站稳

打开[四组同步慢放](../../records/reports/rise-gyro-fork/handoff.mp4)，看最上面677号这一行。左边两列是原控制重复两遍，第三列只在两路观测都滞后时考虑预测，第四列还处理只有角速度滞后的情况。先拖到[第401步](../../records/reports/rise-gyro-fork/step-401.png)，你会看到第三列已经站起来了。

**自己找出扣分的一拍。** 打开XGO-Duck文件夹，在VS Code的PowerShell终端粘贴下面三行。只读表格，不用安装仿真环境。

```powershell
Import-Csv records/reports/rise-gyro-fork/motion.csv |
  Where-Object { $_.role -eq 'half' -and $_.world -eq '677' -and [int]$_.k -in 406,407,408 } |
  Format-Table k,stable,left_bw,right_bw,tilt,speed
```

你会看到stable依次为1、0、1。left_bw是左脚承受的力除以体重，从约0.30变成0，再回到约0.44。第407步倾角只有1.58°，总角速度也在限值内。打开[评分明细](../../records/reports/rise-gyro-fork/summary.csv)，在half、677这一行找到left等于1，说明这一拍左脚接触标记消失。评分需要第401至550步每一拍都合格。

**再分清两个起点。** [第349步的三组试验](../../records/reports/rise-gyro-trial/README.md)里677号合格150拍。[第353步的四组试验](../../records/reports/rise-gyro-fork/README.md)里，346号用分路条件合格150拍。346号属于额外观察组。正式8例要在同一批对照中由同一候选两遍共同恢复至少2例，并保持原有通过场景与两套四姿态通过率。

[看曲线再按时间复核](../../records/reports/rise-gyro-fork/timing.png) · [从模型请求追到最后下发](../../records/reports/rise-prediction-axes/README.md)

### 怎样区分改善和保持原输入

看[465号的误差图](../../records/reports/rise-prediction-gate/gate.png)。第373步没有柱子，下面写着0次。这表示8次回放都没有启用预测。第376步则有8次触发，橙柱比蓝柱高，预测后的关节目标偏离参考值更多。

在XGO-Duck目录的PowerShell里试一遍。

```powershell
Import-Csv records/reports/rise-prediction-gate/extra-windows.csv |
  Where-Object { $_.start -eq '369' } |
  Format-Table scene,fired,old_min,new_max,passed
```

结果有8行。先看fired，它是触发拍数。若为0，原样保持。若大于0，再比较新误差上界new_max和原误差下界old_min。用第一遍原控制original-1练习，右边的值应比左边小。换到original-2，这两个区间就重叠了。最后找到passed为0的3行，打开[完整区间](../../records/reports/rise-prediction-gate/README.md)复核。这里的passed只说明预测条件是否合格。

### 为什么限速0.04rad，两组指令还能相差0.08rad

打开[关节响应图](../../records/reports/rise-policy-input/response.png)。先看右上角。677号第397步头部已在承重，第398步再出现的左膝指令差解释不了更早的失稳。接下来自己算一次这两组指令。

1. 在VS Code中打开XGO-Duck文件夹，打开PowerShell终端。以下命令只读[逐关节明细](../../records/reports/rise-policy-input/focus.csv)，不需要安装训练环境。
2. 找677号第398步只调整角速度采样时刻的左膝。这里的sync表示把角速度读数对齐到当前时刻。

```powershell
Import-Csv records/reports/rise-policy-input/focus.csv |
  Where-Object { $_.world -eq '677' -and $_.k -eq '398' -and $_.mode -eq 'sync' -and $_.joint -eq 'left_knee' } |
  Format-Table previous,request,target,action,bounded,limited,cmd
```

3. 你会看到一行。previous是上拍目标−0.82484rad，request是原模型希望达到的−1.13626rad，target是限速后原控制给出的−0.86484rad。后三个数的含义尤其容易读错。bounded、limited和cmd分别是经过机械限位、每拍限速、最终反馈后的**两组差值**。action是模型输出差值。
4. 对齐后的模型请求为−1.13626+0.60377≈−0.53249rad。它在上拍目标的另一侧。这次只能向上加0.04rad，得到−0.78484rad。原控制向下减0.04rad，得到−0.86484rad。两者相减正好是cmd列的+0.08rad。实际膝角还要看关节传感器。
5. 试着读[297号慢放](../../records/reports/rise-hip-trial/trial.mp4)与[逐拍记录](../../records/reports/rise-policy-input/timeline.csv)。筛选p3-cap第397至399步，right是右脚载荷除以体重，speed是总角速度。你会看到右脚载荷先归零再恢复，转速却连续上升。

[查看完整对照和复算命令](../../records/reports/rise-policy-input/README.md)

### 怎样查出回正被看成外倾的原因

打开[第397步的方向图](../../records/reports/rise-sole-tilt/direction.png)。左图蓝线是仿真真值。变化率低于0时，机身离直立越来越近。橙色方点是用两路传感器算出的变化率。先猜一猜第397步哪个传感器的误差影响更大。

在XGO-Duck目录打开PowerShell。只读取结果表，无需显卡或实机。

```powershell
$path = 'records/reports/rise-tilt-direction'
Import-Csv "$path/directions.csv" |
    Where-Object { $_.scene -eq 'p3-cap' -and $_.k -eq '397' } |
    Format-Table actual,observed,true_up,true_gyro,mount_only
Import-Csv records/reports/rise-sole-tilt/reversals.csv |
    Where-Object { $_.scene -eq 'p3-cap' -and $_.k -eq '397' } |
    Format-Table actual,observed,equal,lower,upper,ambiguous
```

1. **看符号。** 第一行actual约−7.97，表示正在回正。observed约+5.71，表示观测推算的方向相反。单位是°/s。
2. **一次只换一个输入。** true_up只把重力方向换成真值，结果约−11.05。true_gyro只把角速度换成真值，结果约+8.00。只有第一种替换使符号与真值一致。mount_only是在真值上只加入模拟安装角，约−2.52。
3. **检查改动是否可靠。** 第二张表的equal约−0.81，表示假设两个脚底最低点等高后方向判对。lower和upper是只改变角速度读数时算出的上下界。范围从−5.51到+3.89，跨过零，因此ambiguous为1。这时继续看[分场景统计](../../records/reports/rise-sole-tilt/README.md)，检查别的编号有没有新增误判。

[第397步前后每4ms的记录](../../records/reports/rise-tilt-direction/substeps.csv)中，找到p3-cap。相对时刻为4ms时仍在回正，8ms时已开始外倾。一个控制周期为20ms，慢放只能展示当时保存的画面，方向切换要看更密的记录。

### 双脚更早承重就能站稳吗

打开[双脚承重和速度曲线](../../records/reports/rise-support-tail/support.png)，先遮住下半部分。绿色横条越长，表示双脚持续承重越久。猜一猜，两组绿色曲线会不会都比原控制低？

在XGO-Duck目录的PowerShell中执行下面的命令。

```powershell
Import-Csv records/reports/rise-support-tail/events.csv |
    Where-Object { $_.rule -eq 'tenth' -and $_.scene -match '^p[12]-' } |
    Format-Table scene,duration_ms,gap_ms,peak,over
```

a和b是两遍原控制，cap只在第362步限制了右髋侧摆。duration_ms是评分前最后一段双脚承重时长，gap_ms是这一段结束后离评分开始还有多久。peak是末段总角速度峰值，over是超过1rad/s的拍数。

第1组限幅后连续承重608ms，峰值降到1.65rad/s。第2组连续承重572ms，峰值却升到4.82rad/s。两组都接住了，站稳还要看躯干是否及时减速。[检查第3组为什么倾角大、峰值反而小](../../records/reports/rise-support-tail/README.md#第3组为什么是反例)。

### 怎样检查一个阈值换个场景还能不能用

先看[头部与脚底间隙图](../../records/reports/stand-sole-reference/gap.png)。横轴越靠右，头部相对脚底越高。试着画一条竖线，让所有橙色接触点都在左边，所有绿色离地点都在右边。阴影提示两类读数有重叠。

换一种试法。用两个场景确定阈值，第三个只做测试。下面的命令只读回放结果，无需连接小鸭。

```powershell
Import-Csv records/reports/stand-sole-reference/transfer.csv |
    Where-Object { $_.mode -eq 'dt20' -and $_.reference -eq 'high' } |
    Format-Table held_out,threshold_mm,touches,false_clear,free,recognized,entries
```

找到held_out为677的一行。只用297和439号得到的阈值约为0.371mm。touches是实际接触的15拍，false_clear是其中9拍被错判为离地。free是实际离地的9拍，recognized是其中正确认出的2拍。其余7拍保留为待确认。回看[分组复核](../../records/reports/stand-sole-reference/README.md)，比较姿态更新速度改变后会发生什么。

### 左脚有4个受力点就站稳了吗

打开[左右两组对照图](../../records/reports/rise-hip-momentum/contact.png)，从上往下看左脚远侧载荷、压力中心位置、躯干总转速差。压力中心可以想成地面托住左脚的平均位置。先看左边第1组的蓝底区域，再看右边第3组。

在XGO-Duck目录的PowerShell中运行下面的命令。

```powershell
Import-Csv records/reports/rise-hip-momentum/contact.csv |
    Where-Object { $_.batch -in '1','3' -and $_.ms -in '56','60' } |
    Format-Table batch,arm,ms,count,far_count,far_N,cop_mm,speed
```

1. 找到第1组56ms的三行。arm里的a和b是两遍原控制，cap是限幅组。count都是4，far_count却是2、2、0。原控制有两个点在离质心更远的一侧承重。
2. 看cop_mm这一列。原控制在约34mm处承重，限幅组只有约6mm。再查60ms，限幅组的远侧也开始受力了，晚了一次4ms求解。
3. 换到第3组。56ms的三行都有两个远侧受力点。比较两组60ms的speed列，只有第1组的限幅值高于本组两遍原控制。这里比较的是这两组同一时刻的躯干总角速度。

[查看四组的完整核算](../../records/reports/rise-hip-momentum/README.md)。这段时间很短，视频中不容易分辨。可以先读表，再回看[整段慢放](../../records/reports/rise-hip-trial/trial.mp4)。

### 右髋变慢了，为什么还站不稳

先打开[297号三路同步慢放](../../records/reports/rise-hip-trial/trial.mp4)。左上和右上是两遍原控制，左下只限制了第362步右髋向外摆动的目标增量。暂停在第1组第369步，左下总角速度约1.29rad/s，另两路约1.37rad/s。先猜一下，这一组最后能站稳吗？

在VS Code打开XGO-Duck目录，在PowerShell粘贴下面的命令。只读取两张表，无需启动仿真。

```powershell
$folder = 'records/reports/rise-hip-trial'
Import-Csv "$folder/early.csv" |
    Where-Object { $_.ms -in '32','40','60' } |
    Format-Table batch,ms,L_N_change,R_N_change,speed_change
Import-Csv "$folder/comparison.csv" |
    Format-Table tag,a,b,cap,zero_a,zero_b,zero_cap,qualifies
```

**先找变化。** 第一张表中，batch是第几次恢复，ms是距离第362步开始过了多少毫秒。每项差值都用限幅组减去同组两遍原控制的平均值。L_N_change和R_N_change是左右脚载荷差，单位为牛顿。speed_change是总角速度差，负数表示转得更慢。

- 找到32ms的4行。只有第1组的左脚载荷差是正值，约+0.015N。此时4组总角速度差都为正。
- 再看40ms。第1组总角速度差约−0.00057rad/s，另外3组仍为正。到60ms，第1组已变为约+0.040rad/s。看[前80ms曲线](../../records/reports/rise-hip-trial/early.png)可以复查变化顺序。

**再看能否站稳。** 第二张表中，a、b、cap分别为两遍原控制和限幅组在第401至420步的合格拍数。zero开头的三列是之前35次求解中左脚零载次数。第1组限幅后零载从5次减到4次，合格拍数也达到13拍，但要求连续20拍全部合格。4组的qualifies都是0，所以这项改动暂不采用。

想继续追原因，可以从[左脚力矩为什么会反向](../../records/reports/rise-hip-trial/README.md#左脚力矩为什么会反向)开始。试着把第1组56ms的三项相加，看看哪两项抵消了压力中心位置变化的影响。

### 触发了为什么指令没有改变

打开[四路同步慢放](../../records/reports/rise-turn-clock/clock.mp4)。先看第1次恢复右下角，暂停在第392步。提示“已到阈值，余量不足”时，控制器想把右髋目标再减小0.02rad。试着算一下这一拍能不能做。

在XGO-Duck文件夹的PowerShell终端执行下面三段命令。它们只读表格，不需要运行仿真。

**先查这一拍还能减多少。**

```powershell
Import-Csv records/reports/rise-turn-clock/room.csv |
    Where-Object { $_.scene -eq 'p1-advance' } |
    Format-Table k,previous,proposed,room,actual,changed
```

前一拍下发角`previous`约为−0.17786rad，每拍允许变化0.04rad，最低可发到−0.21786rad。本拍原目标`proposed`已经是−0.21529rad，因此`room`只剩0.00257rad。原逻辑在第392步检查一次就结束了。第393步有余量，`changed`仍是0。

**再看等一拍有什么不同。**

```powershell
Import-Csv records/reports/rise-turn-room/motion.csv |
    Where-Object { $_.scene -eq 'p1-wait' -and $_.k -in '392','393','401' } |
    Format-Table k,proposed,target,trigger,speed,ok
```

对照[等待余量的同步慢放](../../records/reports/rise-turn-room/room.mp4)左下角。第392步`trigger`为0，第393步变成1。这时`target`才比`proposed`小约0.02rad。两列都是指令。要看关节实际转了多少，可以在命令最后加上`,angle`，也可以看[力矩和角度曲线](../../records/reports/rise-right-pitch-drive/drive.png)。

**最后看有没有站稳。**

```powershell
Import-Csv records/reports/rise-turn-room/summary.csv |
    Where-Object { $_.scene -like '*-wait' } |
    Format-Table scene,crossed,fired,good,peak,speed_miss
```

`crossed`是达到转速和支撑条件的步号，`fired`是实际下发步号，`good`是第401至420步里全部条件都合格的拍数，`peak`是这段的总转速峰值。每一行先看是否下发，再看有几拍站稳。20拍全部合格才能继续检查剩余130拍。完整解释见[右髋余量对照](../../records/reports/rise-turn-room/README.md)。

### 右脚有四个接触点为什么还会转

打开[20秒慢放](../../records/reports/rise-right-pitch-response/response.mp4)，在约1.5秒暂停看上排。左中两格是原样重复，右格只把右髋目标减小0.02rad，持续20ms。第1次恢复的早触发写成`p1-s1`。这里看的是297号起身末段。

在VS Code中打开XGO-Duck文件夹，选择PowerShell终端。输入`Test-Path records/reports/rise-right-pitch-impulse/sole.csv`，看到`True`再继续。如果当前目录是RL-Project，先执行`Set-Location XGO-Duck`。下面的命令只读表格，不需要显卡或机器人。

**第一步，看看减速能维持多久。**

```powershell
Import-Csv records/reports/rise-right-pitch-response/paired.csv |
    Where-Object { $_.tag -eq 'p1-s1' -and $_.ms -in '60','200' } |
    Format-Table ms,a,b,trial,result
```

`a`和`b`是两遍对照，`trial`是调整组，单位为rad/s。首次录像60ms这一行约为1.467、1.467、1.368，结果为`slower`。到200ms变成1.073、1.027、1.120，结果为`faster`。再打开[补录对照表](../../records/reports/rise-right-pitch-impulse/comparison.csv)，同一组200ms的`result`是`overlap`。调整组仍比平均值快，但和较快对照的差已经小于两遍对照之间的差。这里能确认短时减速，长期效果还要复核。

**第二步，找出录像里看不清的4ms。**

```powershell
Import-Csv records/reports/rise-right-pitch-impulse/sole.csv |
    Where-Object { $_.scene -like 'p1-s1-*' -and $_.ms -in '180','184' } |
    Format-Table scene,ms,points,span_mm,near_mm,far_mm
```

看[接触分布图](../../records/reports/rise-right-pitch-impulse/impulse.png)左半边。180ms时三行的`points`全是4。两遍对照最远两点间距`span_mm`约49mm，调整组`minus`只有2.46mm。想象把两根手指并拢或分开放在桌上，尝试阻止一张纸转动。手指相距多远也会影响效果。

看`far_mm`这一列，正值表示脚底远端离地，负值表示仿真中已压入地面。调整组从180ms时的+0.085mm变到184ms时的−0.243mm，接触间距同时扩大到49mm。两个求解步起点只差4ms，录像每20ms才取一帧。

**第三步，看看两次延迟是否来自同一关节。**

```powershell
Import-Csv records/reports/rise-right-pitch-impulse/integrated.csv |
    Where-Object { $_.start_ms -eq '0' -and $_.end_ms -in '180','144' } |
    Format-Table tag,end_ms,extra_height_mm,hip_pitch,knee,ankle
```

对同一对脚底点，正值表示该项让远端相对近端更高，负值表示抵消部分高差。第1行右膝`knee`约+0.449mm，右踝`ankle`约−0.290mm。第2行右髋俯仰`hip_pitch`约+0.810mm。总高差还包含躯干和其他关节的贡献。可以用[完整分解](../../records/reports/rise-right-pitch-impulse/README.md)检查自己的读数。

### 同一个动作怎么做公平对照

看[297号三列慢放](../../records/reports/rise-pitch-fork/fork.mp4)。左边两列跑同一个程序，右边只在第349步改一次左髋目标。先暂停在开头，看三列的当前角是否一致，再比较下发角。拖到约6.75秒，观察谁还在用双脚站立。

在XGO-Duck目录打开PowerShell，复制下面两段命令。它们只读取已公开的表格。第一段复查最早的动作，第二段看后来重复4对的结果。

```powershell
Import-Csv records/reports/rise-pitch-fork/motion.csv |
    Where-Object { $_.k -in '349','350','354' } |
    Format-Table role,k,received,angle,speed
```

1. `role`表示组别。原控制为`original-a`和`original-b`，候选为`pitch`。第349步三组的当前角`angle`都是−0.16354rad左右。下发角`received`只有候选改变。
2. 第350步候选实测角约−0.17261rad，原控制约−0.17108rad。两者相差约0.00153rad。
3. 第354步距第349步正好5拍，即100ms。两遍原控制的左髋实测角还相同，候选已相差约0.01192rad。这个比较能看出关节响应，能否站稳还要看第401至550步。

```powershell
Import-Csv records/reports/rise-pitch-repeat/pairs.csv |
    Format-Table pair,first,control,pitch,gain,control_end,pitch_end
```

每行是一对新试验。`control`和`pitch`是原控制和候选的合格拍数。`gain`等于后者减前者。`pitch_end`只数直到最后一拍都连续合格的那一段。把这个数字乘以0.02就得到秒数。数到150拍才算整个末段通过。看[四对结果图](../../records/reports/rise-pitch-repeat/repeat.png)右下角，浅棕色的间断能帮助你理解总拍数和连续拍数的区别。

第一次三列慢放与后来四对试验分开记录。它们用同一个起点，能回答这一次改动重复运行是否可靠。要判断换一种初态还能不能站稳，仍要回到[固定场景与四姿态验收](../../records/reports/rise-pitch-guard/README.md)。

### 怎么找出297号失分的7拍

打开[左髋单拍慢放](../../records/reports/rise-pitch-guard/rise.mp4)，拖到约11秒，看右下角的297号。第401步它正站着。评分要求从这一步起连续150拍都站稳。用下面的命令列出它在哪些步失分。

```powershell
$rows = Import-Csv records/reports/rise-pitch-guard/motion.csv
$miss = @($rows | Where-Object {
    $_.role -eq 'pitch-guard' -and $_.world -eq '297' -and
    [int]$_.k -ge 401 -and [int]$_.k -le 550 -and $_.stable -eq '0'
})
$miss | Format-Table k,speed_rad_s,left,left_fresh,stable
150 - $miss.Count
```

结果应是143。第405至408步和第417至418步的转速超过1rad/s。第409步的转速只有0.943rad/s，为什么也失分？看原评分用的左脚接触标志`left`，0表示没检测到接触。画面用的刷新读数`left_fresh`为1。这两次读数不同，复查时按原评分计数。即使只看6次转速超限，也无法满足连续150拍合格的条件。

打开[第409步的两只脚](../../records/reports/rise-contact-clock/clock.png)。先看蓝色背景内的左脚载荷，再看最下面两行圆点。左脚载荷约为体重的15.7%，橙色圆点记录的是评分采用的缓存值。试着把这一步算回去，143加1得到144。用[逐拍表](../../records/reports/rise-contact-clock/steps.csv)中第409步的left_points核对，刷新后有3个接触点。保留原成绩，另把144写在自己的试算栏。

再打开[交接表](../../records/reports/rise-pitch-guard/handoff.csv)，查找`pitch-guard,297`这一行。第349步实际下发角约为−0.18528rad。对比[左髋指令与实测角](../../records/reports/rise-pitch-guard/response.csv)中第350步的实测角−0.17706rad。最后查[分姿态结果](../../records/reports/rise-pitch-guard/README.md)，判断仅凭这个画面能否决定续训。

### 为什么少报几次接地也可能错过落地

看[两个落地例子](../../records/reports/roll-sole-motion/motion.png)。同样要求连续100拍站稳，每拍20ms。对于17号，第一拍被错过就会差一拍。对于893号，一次本应归零的计数没有清零，就会提前切换。

```powershell
Import-Csv records/reports/roll-sole-motion/example.csv |
    Where-Object { $_.method -in 'original','motion' -and
        (($_.world -eq '17' -and $_.k -in '667','766') -or
         ($_.world -eq '893' -and $_.k -in '671','762')) } |
    Format-Table method,world,k,signed_mm,delta_mm,observed,predicted,count
```

`original`读取原始接触标志，`motion`从脚底相对位置及变化量估计。第667步17号的高度差绝对值只有0.062mm，最近一拍却变化了1.211mm。它已接地，估计没认出来。到第766步原始计数是100，估计只有99。再看第762步的893号，两个计数是91和100。到[落地复查报告](../../records/reports/roll-sole-motion/README.md)中核对两种误差各自发生的次数。

### 右膝收到新目标，就一定按要求动了吗

在[交接后的三张曲线](../../records/reports/rise-after-transfer/transfer.png)上找第384步。中图蓝线表示两次运行的膝关节目标差，橙线表示实测角度差。两条曲线每拍都选差值较大的一侧。要判断右膝有没有跟上，必须把同一侧单独取出来。

在XGO-Duck目录的PowerShell运行以下命令。需要Python和NumPy。`6`和`15`是[轨迹编号](../../records/reports/rise-after-transfer/traces.csv)，对应677号站稳和失分的两次记录。数组从0开始编号，右膝是第13个关节，下标为12。

```powershell
python -c "import numpy as np; a=np.load('records/reports/rise-after-transfer/signals.npz'); t=a['target']; q=a['angle']; print(round(float(t[15,31,12]-t[6,31,12]),4)); print(round(float(abs(q[15,:,12]-q[6,:,12]).max()),4))"
```

第一行约为−0.0683rad，是交接后第31拍的右膝目标差。把353加31，就得到第384步。第二行约为0.0359rad，是49拍内右膝实测角差的最大值。两条轨迹都可能在弯膝，这里比较的是它们之间相差多少。中图后段橙线超过0.04rad时，差异来自左膝。接着看[不同场景的复查](../../records/reports/rise-after-transfer/README.md)，判断相同先后顺序能否在其他记录中找到。

### 为什么步末为零，右脚仍然接过力

先看[载荷图](../../records/reports/rise-fixed-input/loads.png)右下角677号的阴影。一次控制指令持续20ms，物理仿真每4ms算一次，所以图中这段阴影包含5次求解。在XGO-Duck目录打开PowerShell，运行下面的命令。

```powershell
Import-Csv records/reports/rise-fixed-input/samples.csv |
    Where-Object { $_.world -eq '677' -and $_.step -eq '204' } |
    Format-Table sub,start_ms,end_ms,right_a,right_b,fresh_right_a
```

你会看到5行。`right_a`和`right_b`是两遍求解使用的右脚法向力与体重之比。第一行约为0.12，后面4行都是0。最后一列只在最后一行填值，前面留空代表还没刷新。这个0只描述580ms那一刻。换成297号第197步，第二行甲为0、乙约为0.159。两遍下发的关节目标相同，脚底承重仍能不同。对照[逐步复查报告](../../records/reports/rise-fixed-input/README.md)，留意图上用起始时刻，表中用结束时刻。

### 左膝达到目标，为什么还要等

先看[起身同步慢放](../../records/reports/rise-knee-clock/rise.mp4)。拖到约11秒，暂停在[第401步画面](../../records/reports/rise-knee-clock/step-401.png)。中间一行是677号。右边的机器人双脚已经着地，头也抬起来了。它算站稳了吗？

**先读画面。** 右下方的2.87rad/s表示躯干还在快速转动。站稳要求每拍不超过1rad/s，还要同时满足角度、高度、双脚接地等条件。看[站稳曲线](../../records/reports/rise-knee-clock/hold.png)第二行，浅绿色的区域从第401步开始。哪怕第401步只有转速超限，也会打断连续150拍的记录。

**自己算等待时间。** 在VS Code中打开XGO-Duck目录，打开PowerShell，复制以下命令。只读取已经保存的表格，下载GitHub工程后也能做。

```powershell
$folder = 'records/reports/rise-knee-clock'
Import-Csv "$folder/clock.csv" |
    Where-Object { $_.role -eq 'knee-clock' -and $_.world -eq '297' -and [int]$_.offset -ge 0 } |
    Format-Table k,offset,knee,head,tilt,ready,active
```

1. 找到第347步。这是第一次允许交接的时刻，计时从0开始。每拍20ms。左膝达到0.705rad或者等满4拍，额外计时就结束。
2. 找第350步。左膝已经达到0.70504rad，但头部仍接地，观测倾角约19.02°，也超过交接允许的19°。这一拍的`ready`为0。
3. 第351步才真正接手。`active`变成1，从第347步到这里等了4拍，即80ms。交接时允许19°，之后评分要求15°以内。

**再换成677号。** 两次都在第353步交接，就会在同一时刻站稳吗？先猜一次，再运行下面的命令。

```powershell
Import-Csv "$folder/same-entry.csv" |
    Where-Object { $_.k -in '204','205','300','353','395','401' } |
    Format-Table k,load_right,knee_right,target_delta,load_speed,knee_speed
```

`load`开头是上一轮按支撑等待，`knee`开头是本轮按左膝等待。`right`为1表示右脚接触，`speed`是躯干转速，`target_delta`是同一步所有关节目标角差的最大值。第204步两列接触值不同，目标差仍是0。第300步才首次看到目标差。第401步两条轨迹的转速分别约为0.81和2.87rad/s。[同拍交接曲线](../../records/reports/rise-knee-clock/same-entry.png)把这两段分开画了出来。

**核对总数。** 打开[交接结果](../../records/reports/rise-knee-clock/comparison.json)，看三组的`missing`。甲缺439号和677号，乙缺297号和677号，只有677号在两列都出现。候选仍缺677号，所以共同恢复为0。虽然候选总体比每遍原控制多通过2例，仍未达到固定8例共同恢复至少2例的要求。[完整实验记录](../../records/reports/rise-knee-clock/README.md)还列出了分姿态统计和读数延迟的影响。

### 机器人明明翻过去了，为什么没拿到左转资格

打开[首遍三场景同步慢放](../../records/reports/support-delay-route/roll.mp4)。拖到3.2秒，也就是[第632步](../../records/reports/support-delay-route/step-632.png)。左边的649号仍接地，中间的774号和右边的885号都没有接地。三例此时都还没收到左转指令。

在XGO-Duck目录执行以下命令。先只看首遍，再比较复遍。

```powershell
Import-Csv records/reports/support-delay-route/admission.csv |
    Where-Object { $_.command -eq 'turn-left' } |
    Format-Table role,hold,roll_entry,rise,angle,admitted,eligible,full
Import-Csv records/reports/support-delay-route/peaks.csv |
    Where-Object { $_.world -in '649','774','885' } |
    Format-Table role,world,geometric,air,side,effective,missing
```

1. 第一张表中，`rise`和`angle`是没进入滚翻和有效转角不足的例数。`hold`是通过起身评分的例数，`roll_entry`是获准尝试滚翻的例数。两列分别统计。首遍有128例，扣除5例和2例，只有121例获准进入末段。`full`留空表示该遍在指令发出前就停止。
2. 第二张表里，`geometric`是身体转过的角度，`air`是未接地时没有计入的正向转角，`side`是因侧倾扣掉的部分。在有效转角峰值那一拍，用前者减去后两项，得到`effective`。在这组记录中，首遍885号约为363.4668°−34.2742°≈329.1926°。用表中原始精度复算，和要求的330°比较。
3. 回到视频再看一遍。即使姿态看起来已经翻过一圈，仍要逐拍核对支撑并检查落地是否保持稳定。可用`python scripts/validation/gaps_support_delay_route.py`复查[全程报告](../../records/reports/support-delay-route/README.md)中的分组数字。


### 读到两包就等于更新两次吗

在PowerShell执行下面两条命令。前一条查看[原厂滤波复查](../../records/reports/stand-fusion-reference/README.md)里的前5次回包，后一条离线核对全部输出。

```powershell
Import-Csv records/reports/stand-fusion-reference/timestamps.csv |
    Where-Object { $_.case -eq 'repeat' } |
    Select-Object -First 5 | Format-Table receive,imu,updated
python scripts/validation/recount_stand_fusion_reference.py
```

`receive`是接收时间，`imu`是惯性样本时间，单位均为ms。前5包的`imu`值依次为0、0、20、20、40。所以`updated`只出现3次1，代表初始化和两次新采样。再看[交接误判对照图](../../records/reports/stand-fusion-reference/fusion.png)右栏最下面两行，解释为什么它们的数字相同。

### 为什么角度只差0.1°就会误判

[先看这张图](../../records/reports/stand-feedback-sensitivity/feedback.png)。你想知道机器人能否从起身切到站立。此时头部几乎贴着地面。用估计姿态计算头部最低点，离地为正，接触为负。下面的命令在XGO-Duck目录执行，只读取离线表格。

```powershell
Import-Csv records/reports/stand-feedback-sensitivity/windows.csv |
    Where-Object { $_.role -eq 'selected-first' -and $_.world -eq '297' -and $_.k -eq '351' } |
    Format-Table contact,ideal,base,'pitch-0.1','pitch+0.1'
```

先遮住答案看正负号。哪一列会让机器人误以为头已离地？

**答案是`pitch-0.1`。** `contact=1`表示仿真中头部仍接触地面。`ideal`约为−0.25μm，估计值`base`约为−24.36μm。只把俯仰估计减小0.1°后，间隙约为+81.16μm，判断反转。接下来读[62拍窗口统计](../../records/reports/stand-feedback-sensitivity/README.md)，分别数漏报和误报，看看全判成接触会有什么问题。

### 多等几拍能让起身更稳吗

打开[交接前的曲线](../../records/reports/rise-readiness-signal/before.png)。图里的0ms指控制器第一次判断可以从起身转入站立。先看439号和677号最下面一排，每个点都是当时承重较少的那只脚承担的重量，占整机重量的比例。

在VS Code的PowerShell中进入XGO-Duck目录，运行下面的命令。它只读取已经保存的表格。

```powershell
Import-Csv records/reports/rise-support-delay/clock.csv |
    Where-Object { $_.role -eq 'support-delay' -and $_.world -eq '677' } |
    Format-Table k,offset,left,right,ready,active
```

1. 找到`offset`为0的那一行。它与前4行共有10个左右脚载荷读数，取其中最小的一个。0.40表示单脚承担整机重量的40%。
2. 最小值达到0.40就至少等4拍，低于0.40就至少等1拍。每拍20ms。等待结束仍要确认头部离地、双脚支撑、机身高度、倾角和转速都满足原要求。
3. 找到`active`首次为1的行。它的`offset`就是实际等了几拍。`ready`为1表示身体状态符合原条件，计时条件可能还未满足。

再把677换成439复算一次。用下面的命令同时查看两例。

```powershell
Import-Csv records/reports/rise-support-delay/outcomes.csv |
    Where-Object { $_.world -in '439','677' } |
    Format-Table world,role,eligible,minimum,minimum_delay,entry,elapsed,stable,complete
```

`stable`是末段150拍中全部站稳条件都达标的拍数。`complete`为1还需要按时起身且第600步能进入滚翻。比较三行时，先看两遍原控制是否都没有通过，再看候选有没有实际改变指令。[完整对照](../../records/reports/rise-support-delay/README.md)与[同步慢放](../../records/reports/rise-support-delay/rise.mp4)使用同一批次。


**自己核对答案。** 677号第346至350步最低值约为0.3728，最短等1拍。把第一条命令的列名加上`head`，能看到第351、352步它的值都是1，代表头部又接触地面。第353步才接手，实际等3拍，共60ms。439号最低值约为0.4487，第355步开始等，到第359步正好80ms。两个候选都连续合格150拍。再把编号换成346，对照[第二段慢放](../../records/reports/rise-support-delay/watch-rise.mp4)的第一行，理解为什么还要跟踪固定8例之外的变化。

### 为什么两个成功案例只能算一次恢复

打开[历史对照图](../../records/reports/rise-gate-coverage/transfer.png)。绿色从第401步开始。每一条线代表一次单独的试验。上排的439号在三组候选里都站稳了，下排的677号只有蓝绿色这组连续150拍合格。为什么不能直接把蓝绿色这组记成共同恢复2例？

先在XGO-Duck目录的PowerShell读取这组记录。

```powershell
Import-Csv records/reports/rise-gate-coverage/cases.csv |
    Where-Object { $_.source -eq 'rise-early-integral' -and $_.world -in '439','677' } |
    Format-Table world,first,repeat,candidate,affected,recovered
```

`first`和`repeat`是两遍原控制，1表示通过，0表示失分。439号第一遍已通过。677号两遍都是0，实际改动了控制，候选又通过，所以只有它能记为共同恢复。还要看[这次改动影响了谁](../../records/reports/rise-early-integral/README.md)，167号和465号从通过变为失分。

#### 自己找到转速峰值

```powershell
Import-Csv records/reports/rise-gate-coverage/timing.csv |
    Where-Object { $_.world -eq '677' -and [int]$_.k -ge 380 } |
    Group-Object source |
    ForEach-Object { $_.Group | Sort-Object { [double]$_.speed } -Descending | Select-Object -First 1 } |
    Format-Table source,k,from_entry,speed
```

`k`是控制步号，`from_entry`是交给站立控制器后过了几拍。倾角组的峰值在第396步，交接在第355步，相差41拍。早期补偿组的峰值在第388步，交接在第347步，也相差41拍。前者距评分仅5拍，后者有13拍。两组还改变了不同的控制参数，这一对照只能提示接下来要查什么。

#### 肉眼看不出改动怎么办

先看[第401步的六组画面](../../records/reports/rise-right-roll-pulse/step-401.png)与[同步慢放](../../records/reports/rise-right-roll-pulse/right-hip.mp4)。同一行的起点完全相同。前两列是原控制，第三列是单拍候选。再查数值。

```powershell
Import-Csv records/reports/rise-right-roll-pulse/results.csv |
    Where-Object { $_.world -eq '439' } |
    Format-Table snapshot,role,change,actual_delta_20ms,stable
```

第一份快照的C组，目标差`change`约为0.02rad，实测差`actual_delta_20ms`约为7.7e−06rad，即0.0000077rad。第二份快照的C组目标差为0，没有触发。这张表里的`stable`只看23拍的双脚接触和转速，完整站立验收需检查150拍的全部条件。[从每4ms的受力开始复查](../../records/reports/rise-ground-torque/README.md)

### 双脚着地就算站稳了吗

先打开[四遍起身慢放](../../records/reports/rise-shift-feedback/standing.mp4)，暂停在[第401步](../../records/reports/rise-shift-feedback/step-401.png)。看第二行第三列的439号。它两脚都接触地面，再看评分表为什么还少了6拍。

在VS Code打开XGO-Duck文件夹，选择“终端→新建终端”或复用已有PowerShell。复制下面的命令。它们只读取已经保存的表格。

```powershell
Import-Csv records/reports/rise-shift-feedback/standing.csv |
    Where-Object { $_.world -in '223','439','677' } |
    Format-Table world,trial,location,entry,stable,first,rate,feet

Import-Csv records/reports/rise-shift-onset/excess.csv |
    Where-Object { $_.world -eq '439' -and $_.trial -eq '2' -and $_.k -eq '401' }
```

1. 在第一张表找到439号第2遍。`xy`表示移近原点，`stable`为144，表示150拍里合格144拍。`feet`为0表示没有因脚离地失分，`rate`为6表示有6拍转得太快。这里两列都是失分拍数。
2. 第二条命令只显示第401步。其中`left`和`right`都为1表示双脚都接触地面。`yaw`约为−2.85rad/s，负号表示转向，大小已经超过总角速度上限1rad/s。[转速怎么算](../../records/reports/rise-shift-onset/README.md)
3. 再看[677号左脚载荷曲线](../../records/reports/rise-ankle-increment/curve.png)的右上图。绿色线在100ms时高于红色门槛，到116ms又掉下去。试着用下面的命令查到这两行。

```powershell
Import-Csv records/reports/rise-ankle-increment/signals.csv |
    Where-Object { $_.location -eq 'xy' -and $_.role -eq 'C' -and $_.ms -in '100','116' } |
    Format-Table k,ms,left,right
```

预期两行都属于第358步。`left`从约0.484降到0，这里是每4ms求解一次的载荷，按体重归一化。[逐例表](../../records/reports/rise-ankle-increment/results.csv)里的`left_358`约为0.520，取自控制器读入状态的时刻。要判断整段是否更稳，再比较`double_count`，原控制甲、乙和候选分别为88、87、88次。[从快照复算](../../records/reports/rise-ankle-increment/README.md)

#### 再练一次，先看哪条线越过门槛

打开[站立前后转速图](../../records/reports/rise-rotation-window/rotation.png)，先看右下图的蓝点。677号第2遍在第407步总角速度已经超过1rad/s。再看右上图蓝点，单看竖直轴分量要到第408步才越线。这两点差一拍，也就是20ms。用下面的命令查原始读数。

```powershell
Import-Csv records/reports/rise-rotation-window/aligned.csv |
    Where-Object { $_.world -eq '677' -and $_.trial -eq '2' -and $_.k -in '407','408' } |
    Format-Table k,vertical,total,left,right
```

第407步的`vertical`约为−0.891，`total`约为1.018。判断是否通过看总角速度，找出向哪个方向转再看分量。[对照439号和原位置两遍](../../records/reports/rise-rotation-window/README.md)

### 间隙为负就代表头部在承重吗

先看[上下两排曲线](../../records/reports/rise-head-boundary/jaw.png)。右上图中439号在40ms时，三组头部最低点都略低于地面。再看右下图，同一时刻只有原控制甲还在承重。高度和力是两个不同的量。

在PowerShell执行`Import-Csv records/reports/rise-head-boundary/exceptions.csv | Format-Table world,role,ms,gap_um,head_bw,controller_head`。找到439号原控制乙的那一行。`gap_um`约为−0.075，`head_bw`和`controller_head`都为0。再看297号152ms那一行，最后一列空白，因为当时没有读取控制器标志。空白和0的含义不同。

[自己重算这3帧，再检查677号从哪一步达到限速](../../records/reports/rise-head-boundary/README.md)

### 两遍原控制为何都要看

先打开[第401步画面](../../records/reports/rise-pitch-only/step-401.png)。第一行是297号，第二行是439号。先遮住右边的候选，只对比左列和中列的两遍原控制。第401步是连续站稳计分的第一拍。一张截图只能说明当时的姿态，[同步慢放](../../records/reports/rise-pitch-only/rise.mp4)能看到它后来有没有倒下。

**第一步，自己数合格拍。** 在VS Code打开XGO-Duck目录，在终端使用PowerShell执行以下命令。

```powershell
$folder = 'records/reports/rise-pitch-only'
Import-Csv "$folder/hold.csv" | Where-Object { $_.world -in '297','439','677' } | Format-Table role,world,entry,stable,first,last,passed
```

`selected-first`和`selected-repeat`分别是原控制甲和乙，`pitch-only`是只接受左髋俯仰新输出的候选。`entry`是站立模型接手步号，`stable`是第401至550步合格的拍数，`first`和`last`是这段时间首次和末次失分的步号，空白表示这段全通过。`passed`还要求按时起身和第600步能进入滚翻。

**第二步，先判断哪些场景能计入共同恢复。** 297号甲有0拍合格，乙有150拍。439号甲有116拍合格，乙有150拍。即使候选这两例都能站稳，只要乙已经通过联合验收，就不能把它们算作两遍都失分后救回的场景。

**第三步，对照时钟。** 接着在同一终端执行下面的命令。

```powershell
Import-Csv "$folder/pairs.csv" | Where-Object { $_.world -eq '297' } | Format-Table pair,qfrc_constraint,post_qvel,target_above,load_above,site,first_effect_ms
python scripts/validation/pairs_rise_pitch_only.py
python scripts/validation/recount_rise_pitch_only.py
```

AB比较两遍原控制，AC、BC各把一遍原控制与候选比较。前四个数字列用求解序号，乘4就是从第342步起算的毫秒数。最后一列`first_effect_ms`已经是毫秒，表示候选首次真正改变下发角的时间。AB行也列出这个时间用于对照。看297号的BC行。载荷差出现在第38次求解（从0计数），也就是152ms，早于候选生效的220ms。AC行该栏为空，表示在这130次求解里载荷差始终没有超过0.05倍体重。

**第四步，手算一次限速。** 执行下面的命令。

```powershell
Import-Csv "$folder/layers.csv" | Where-Object { $_.world -eq '677' -and $_.k -eq '350' } | Format-Table prev,mix_a,mix_b,sent_a,sent_b
```

把上一拍的目标`prev`减去0.04，得到这一拍能到的最小值，约−0.24672rad。两个混合目标`mix_a`和`mix_b`都比这个数小，所以实际下发的`sent_a`和`sent_b`相同。沿用同一身体状态，才可以用这个办法检查只改了哪一项。

[逐步解释与曲线](../../records/reports/rise-pitch-only/README.md) · [再练一次，读取状态包的两种时间](../../records/reports/stand-packet-clock/README.md)

### 只改左髋输入，为什么要看左膝

先打开[第401步截图](../../records/reports/rise-pitch-memory/step-401.png)。从左到右是原控制甲、原控制乙、左髋动作记忆候选。第3行的346号在右图站住了。它属于固定名单外的场景。回到第1行的297号，右图头部和右脚接地。用下面两条命令，看看两者的成绩和首次动作变化。

```powershell
$dir = 'records/reports/rise-pitch-memory'
Import-Csv "$dir/hold.csv" | Where-Object { $_.world -in '297','346' } | Format-Table role,world,fixed,stable,passed
Import-Csv "$dir/coupling.csv" | Where-Object { $_.world -in '297','346' } | Format-Table world,first,first_main,peak_step,peak_joint
```

第一张表的fixed为1才属于固定8例。stable满分150拍，passed为1代表三项同时通过。第二张表的first_main是首次改动时目标变化最大的关节。两行都是left_knee，即左膝。模型一次计算14个关节，一项输入可以同时改变多项输出。

[三组慢放](../../records/reports/rise-pitch-memory/rise.mp4)里找到297号第362步。此时两种输入都会让左髋目标减少0.04rad，达到单拍限速。左踝目标却差约0.05783rad，这是两个不同目标间的距离。分别查看每个目标与上一拍的距离，才能判断有没有违反单拍限速。[试验报告和复查命令](../../records/reports/rise-pitch-memory/README.md)

### 同一步号下，哪个读数决定交接

先看[头部接触刷新图](../../records/reports/rise-contact-refresh/refresh.png)。沿左上角的橙色虚线，从左向右看297号原控制乙。地面是0线。起点在地面以下，终点到了地面以上。1μm是0.001mm，这里看到的是仿真碰撞网格的位置。

在XGO-Duck目录运行下面的PowerShell命令。

```powershell
$rows = Import-Csv records/reports/rise-contact-refresh/focus.csv
$rows | Where-Object { $_.world -eq '297' } | Format-Table role,k,prev_bw,decision_bw,flag,next_bw
python scripts/validation/recount_rise_contact_refresh.py
```

按时间顺序读第二行。prev_bw约为0.133，说明上一次求解时头部还承担约13.3%的体重。随后身体运动了4ms，仿真器刷新接触，decision_bw和flag都为0。原控制乙在第351步交接。接着下一次求解，next_bw也是0。交接逻辑实际检查的是flag。下一次求解发生得更晚，只能用来复核。

把命令中的297换成677，会看到原控制乙从无载荷变成有载荷。再换成439，两遍都读到0。复算预期看到783组对照，changed为38，pre_mesh_gap为1，at_mesh_gap为0。见[接触更新记录](../../records/reports/rise-contact-refresh/README.md)。

### 怎样判断一项修改有没有传到电机

[左髋俯仰反馈试验](../../records/reports/rise-pitch-feedback/README.md)把站立模型的输入拆成两份。两份都使用同一拍的传感器记录，只有下标36不同。这个数告诉模型上一拍左髋俯仰做了什么。原来填模型上次提出的动作，试验改成上次真正下发的目标相对站立参考角的偏移。

先找原控制甲的297号，看第353步。

```powershell
Import-Csv records/reports/rise-pitch-feedback/packets.csv | Where-Object { $_.role -eq 'selected-first' -and $_.world -eq '297' -and $_.k -eq '353' } | Format-List request,revised_request,projected,revised_projected,delta
```

模型请求从−0.32044变为−0.32545rad，差约0.00501rad。混合后准备发给电机的目标只差约0.00040rad。为什么差距变小了？站立模型刚接手，这是第2拍，权重只有2/25。用0.00501乘以2/25，结果约为0.00040。这里单独用旧记录试算。要知道机器人能否站稳，还得真的让它按新目标运动，记录后续的姿态和评分。

### 姿态延迟12ms会发生什么

打开[反馈时刻与误判图](../../records/reports/stand-contact-timing/delay.png)。右图蓝色柱子比红色高，说明补偿让误报变少。再看左图，同一组补偿却漏掉26次接触。下面用两条原控制试着复查原因。

```powershell
Import-Csv records/reports/stand-contact-timing/forecast.csv | Where-Object { $_.world -eq '297' -and $_.k -eq '351' -and $_.role -like 'selected-*' } | Format-Table role,contact,ideal,imu_lag12,imu_predict12
```

contact等于1说明头部接触。后三列依次是同步读数、延迟12ms和用旧角速度推算到当前的最低点高度，单位μm。假设大于零就离地，哪一行会从判错变成判对？原控制乙的第二行判对了，甲的第一行又判错了。两行都要保留。这里还借用了仿真提供的机身高度。详见[电脑端采样复查](../../records/reports/stand-contact-timing/README.md)。

### 同一步为什么有两个头部载荷

打开[297号的交接与转动曲线](../../records/reports/rise-turn-at-428/turn.png)。先看左上角，蓝柱来自一次物理计算结束时的记录，红柱来自控制器做决定时的记录。两次读取共用一个步号，程序在不同位置取数。再看右上角，观察哪条右膝曲线先改变。

在XGO-Duck目录运行以下命令。第一张表的flag中，1表示控制器看到了头部接触，0表示没看到。

```powershell
Import-Csv records/reports/rise-turn-at-428/readings.csv | Where-Object { $_.world -eq '297' -and $_.k -eq '351' } | Format-Table role,solved_head,decision_head,flag,right_knee
Import-Csv records/reports/rise-turn-at-428/windows.csv | Where-Object { $_.world -eq '297' -and $_.role -eq 'selected-repeat' } | Format-Table start,end,d_world_z,whole,relative
```

第一张表的前两行都是原控制。求解刚结束时两行都接近0.133。决策时一行约为0.101，另一行变成0。第2行先交接，右膝目标也先改变。第3行是三拍候选，第一次看到0时还得再等。

第二张表找427到428这一行。把whole和relative相加，0.3515加0.0172约等于0.3687rad/s。前一项表示整机角动量折算出的转速变化，后一项表示关节相对运动的合计影响。回到图的左下角，站稳判定看的是三轴角速率有没有超过1rad/s。**0.3687是一个方向的变化量，1是三轴合成后的上限。** 两者不能直接比较。

[完整转动分解](../../records/reports/rise-turn-at-428/README.md)

### 为什么两帧都显示离地，中间却碰到了地面

**先看上一批转速量化试验。** [四格曲线](../../records/reports/rise-count-onset/onset.png)左上角是439号。第355步两遍原控制的头部载荷已经降到0，量化组还承担约14%的体重。到了第357步量化组才可以接手。站立策略还没有发出量化后的第一条指令，身体已经有差别。

再看297号。一个控制周期有20ms，仿真器每4ms更新一次身体。控制器决定一次动作，仿真器就会算5次。在XGO-Duck目录的PowerShell里执行以下命令，查看第348步内的5次受力。

```powershell
$rows = Import-Csv -LiteralPath records/reports/rise-count-onset/ticks.csv
$rows | Where-Object { $_.role -eq 'velocity-counts' -and $_.control -eq '348' } | Format-Table ms,head,left,right
```

预期看到4、8、12、16、20ms。head列在8ms约为0.104，到20ms回到0。这个数字表示头部刚才承受了约十分之一体重。只看开头和结尾，会漏掉这段受力。

**再换到连续离地试验。** 打开[接触慢放](../../records/reports/rise-head-free-streak/contact.mp4)。每行的小鸭按各自首次满足原交接条件的时刻对齐。前60ms每格前进4ms，随后每格前进20ms。顶部的“离地”和“接触”只在做控制决定时出现，“拍间”表示还没到下一次读取。底部的头、左、右来自求解器。这次的动作和上面的转速试验分别记录，不能用前一批的步号直接找这一批的画面。

[三拍离地与站稳结果](../../records/reports/rise-head-free-streak/README.md) · [改变采样起点会漏掉什么](../../records/reports/stand-head-sampling/README.md)

**最后判断297号为什么只差一拍。** 在PowerShell中筛出失分时段。

```powershell
Import-Csv records/reports/rise-head-free-streak/hold.csv | Where-Object { $_.world -eq '297' } | Format-Table role,entry,stable,first,last,speed,roll,passed
Import-Csv records/reports/rise-head-free-streak/speed-428.csv | Where-Object { [double]$_.speed -gt 1 } | Format-Table ms,k,speed,local_z,head,left,right
```

第一张表的stable是150拍里站稳了几拍，speed是转速超限的拍数。第二行原控制乙站稳149拍，first和last都为428。第二张表的speed是每秒转过的弧度数。筛出的8行里只有0ms这行是控制器评分点，左右脚都有载荷，头部载荷为0。试着用你自己的话解释，为什么8个超限读数只扣了1拍。

### 总分提高了，为什么还要看297号

**用五分钟复查一次。** 这次给站立策略的速度读数加了刻度。每格约0.077rad/s，读到的转速就近取整，模拟舵机只能报告整数计数时会发生什么。其他控制规则沿用原值。

1. 打开[第401步截图](../../records/reports/stand-velocity-counts/step-401.png)。第一行是297号，第二行是439号。左、中两列各跑一遍原控制，右列用整数转速。两行谁站得更稳？再看[同步慢放](../../records/reports/stand-velocity-counts/rise.mp4)。
2. 打开[每例的评分](../../records/reports/stand-velocity-counts/cases.csv)，搜索`,297,`。两遍原控制的stable为146，量化组为0。验收看第401至550步是否连续站满150拍。三次都未满足，因此总分看不到这146拍的差别。再搜索`,439,`，这次从0拍变为150拍，才贡献了总分多出的1例。
3. 在[对照曲线](../../records/reports/stand-velocity-counts/handoff.png)左列找到箭头。第388步297号量化组的倾角重新超过15°。去[逐拍响应](../../records/reports/stand-velocity-counts/response.csv)搜索`297,velocity-counts,388,`。left和right分别约为0.57、0.45，head为0。此时两脚还在支撑。再找第401步，头部已经受力。
4. 在[交接步号](../../records/reports/stand-velocity-counts/separation.csv)里看439号的entry。甲乙是355，量化组是357。它在读到第一条取整反馈之前，接手时刻就已经不同了。下一次要把试验起点移到更靠近接手的地方，再看439号是否仍有改善。

**自己动手。** 在VS Code中打开XGO-Duck目录，新建或复用PowerShell终端，复制以下命令。前两行只读表，最后一行重新计算。

```powershell
$cases = Import-Csv -LiteralPath records/reports/stand-velocity-counts/cases.csv
$cases | Where-Object { $_.world -in '297','439' } | Format-Table role,world,entry,stable,first_checks
python scripts/validation/contrast_stand_velocity_counts.py
```

应看到6行评分和711个状态核对通过。继续读[脚下短暂变轻和持续减载的区别](../../records/reports/rise-after-hold/README.md)。打开[680ms截图](../../records/reports/rise-after-hold/after-680ms.png)，比较中、下两行右侧小鸭的头部载荷。这里换成了上次双膝试验，时间起点也换成首次保持膝角的那一拍。

### 为什么膝伸直了还没站稳

先打开[接手慢放](../../records/reports/rise-knee-balance/entry.mp4)。每行是同一只小鸭，左边和中间各跑一次原控制，右边是候选。每格右上方的时间从这只小鸭开始交给站立策略时算起。每拍实际20ms，视频用0.2秒播放一拍。

1. 暂停在[接手后340ms](../../records/reports/rise-knee-balance/entry-340ms.png)。看最后一行右列，677号第364步标着“右膝保持”。脚下的0.60和0.43表示左右脚各承担约六成和四成体重。
2. 打开[首次改动记录](../../records/reports/rise-knee-balance/effects.csv)，搜索677。首次保持在第363步，比截图早一拍。原本要发−0.13152rad，实际发−0.09152rad。右膝朝负方向弯，所以这次要求少弯0.04rad。
3. 打开[关节响应](../../records/reports/rise-knee-balance/response.csv)，找677号的三行。这里的时间从第363步重新算起。看angle20，候选约−0.400rad，原控制约−0.401rad。再看angle120，候选约−0.311rad，原控制约−0.353rad。经过6拍，膝才明显更直。
4. 打开[按同一步号播放的全景](../../records/reports/rise-knee-balance/rise.mp4)，继续盯最后一行右列。第397步头部重新承重。到[末段评分表](../../records/reports/rise-knee-balance/focus.csv)里核对stable_controls，677号三行都是0，346号候选是150。346号的fixed为0，所以它不计入预先选定的8例。

**动手验证。** 在VS Code打开XGO-Duck文件夹，从终端运行下面两条命令。第一条输出包含13350个求解步，第二条显示共同恢复名单为空。这里的False表示候选未达到采用要求，脚本正常结束。

```powershell
python scripts/validation/substeps_rise_knee_balance.py
python scripts/validation/recount_rise_knee_balance.py
```

**再试一个例子。** [223号的速度记录](../../records/reports/stand-feedback-period/ticks.csv)里，筛选selected-first、counts为1、age_ms为0，比较20ms原帧与10ms线性插值。第321步两种估计分别为0.089和0.107rad/s，哪一个已低于0.10rad/s？再看第322步，去[反馈周期复查](../../records/reports/stand-feedback-period/README.md)核对。10ms中间值来自插值，尚待实测。

### 接手后20ms看哪一帧

小鸭刚要站直时，起身程序和站立策略会同时给出角度。控制器用25拍逐渐增加站立策略的占比。两种方式都用500ms，只改变每一拍占多少。

**先看画面。** 打开[按接手时刻对齐的7.2秒慢放](../../records/reports/rise-blend-ramp/entry.mp4)。第一行是297号。暂停在[接手后20ms](../../records/reports/rise-blend-ramp/entry-20ms.png)，左、中、右三列写的是第353、351、349步。各自从接手时刻向后数一拍，才是在比较相同动作阶段。右上角小鸭的头部载荷为0.084，即约8.4%的体重。

**再算第一拍的右膝目标。** 在[首拍指令差](../../records/reports/rise-blend-ramp/effects.csv)搜索`297,348,`。起身目标约−0.58873rad，站立目标约0.41080rad。两者相差约0.99953rad。原控制第一拍的站立占比为1÷25=0.04，得到−0.58873+0.99953×0.04≈−0.54875rad。候选把占比改成0.04²×(3−2×0.04)=0.004672，得到约−0.58406rad。下发差为−0.03531rad。实测膝角变化在下一步读取。

**最后看头为什么触地。** 在[高度分解表](../../records/reports/rise-blend-ramp/head.csv)搜索`smooth-ramp,297,348,349,`。单位是毫米，正数向上。接手时离地0.00261，机身下沉0.08314，转动抬高0.08521，颈部降低0.01161，头部关节再抬高约0.00003。用表中未省略的小数相加，得到约−0.00691mm。负数表示仿真碰撞面已经压到地面。这个距离很难用肉眼看清，结合载荷读数更可靠。

打开[整段同步慢放](../../records/reports/rise-blend-ramp/rise.mp4)看第401步。站稳需要从这一拍到第550步连续150拍达标。第401步到第550步两端都要计入，所以是550−401+1=150。再看[计分表](../../records/reports/rise-blend-ramp/focus.csv)的`stable_controls`，297号甲、乙、候选分别为150、149、0。乙差一拍也没有通过。

在XGO-Duck目录运行`python scripts/validation/recount_rise_blend_ramp.py`，最后会显示`gains [] pass False`。这表示固定场景共同恢复名单为空，程序已完成复查。再运行`python scripts/validation/clearance_rise_blend_ramp.py`，可核对48帧高度和受力。完整条件见[混合曲线对照报告](../../records/reports/rise-blend-ramp/README.md)。

### 为什么同一个转速会让判断提前

小鸭准备结束等待时，14个关节里转得最快的一个也要慢到0.10rad/s以内，且每只脚至少承担0.10倍体重。这里转速越小越好，脚下受力越大越容易满足条件。你可以在电脑上用一个例子复查这两个数字。

1. 打开[223号速度图](../../records/reports/stand-servo-resolution/resolution.png)。左图第321步，蓝点在虚线上方，橙点在虚线下方。蓝色是仿真给出的连续转速，橙色把速度换成整数计数再读回来。
2. 在[逐拍读数](../../records/reports/stand-servo-resolution/frames.csv)搜索`selected-first,223,321,`。这一行的`loaded`是1，表示双脚受力条件满足。看`raw`列的0.1084112，它比转速门槛大。
3. 用计算器输入0.1084112÷0.076699，约等于1.41。假定舵机报告最接近的整数，1.41就记为1格，换回去只有0.076699rad/s。现在会提前结束等待。
4. 看下一行第322步，原始读数也降到门槛以内。两种判断相差一拍，即20ms。对照[首次时刻](../../records/reports/stand-servo-resolution/paths.csv)里的`selected-first,223,counts,`，可以读到322、321、20。
5. 打开[原厂包字段和单位](../../records/reports/board-support-audit/README.md)。原厂固件给出了换算常数，这里的取整与接收时刻属于模拟假设，真机还要单独记录。

在XGO-Duck目录运行以下命令。三项分别复查角度作差、状态包顺序和速度计数，只需要Python和NumPy。

```powershell
python scripts/validation/recount_stand_rate_estimate.py
python scripts/validation/recount_stand_state_packet.py
python scripts/validation/recount_stand_servo_resolution.py
```

预期依次核对1476个采样、5240个合成状态包和100次路径判断。

### 读懂一拍等待

小鸭准备从起身切换到站立时，会检查脚下是否有支撑、关节是否转得足够慢。有些动作可以提前结束等待。下面的例子分两次实验，先找影响决定的条件，再看改变决定有没有帮助。

**第一步，读346号的转速。** 打开[上一轮两遍原控制的逐拍表](../../records/reports/rise-second-wait/gates.csv)，搜索`346,317,`。甲的左膝为0.10349rad/s，乙的左髋俯仰为0.09916rad/s。这是各自14个关节中转得最快的一个。门槛是0.10rad/s，甲多等20ms。两遍的两脚载荷都超过0.10倍体重。比较[两条曲线](../../records/reports/rise-second-wait/wait.png)时，转速要向下看，载荷要向上看。

**第二步，换到这次对照。** 打开[同快照交接表](../../records/reports/rise-wait-confirm/handoff.csv)，找`wait-confirm,346,`。按顺序看下面三列，自己算出间隔。两次实验的仿真轨迹分别生成，步号可能有变化。

|列名|读法|
|---|---|
|`first_ready`|第一次所有条件都达标|
|`skip`|真正提前结束等待的步号。空白表示正常等到路径继续|
|`first_effect`|对同一个输入，实际收到的关节目标第一次与原控制差过0.00002rad|

346号这三列分别为318、319、319。每拍20ms，所以实际指令晚了(319−318)×20=20ms。打开[首次指令差分解](../../records/reports/rise-wait-confirm/effects.csv)，把346号的路径差0.00099909和积分补偿差0.00009991加起来，得到右膝目标差约0.001099rad。两条路径在第318步给出的目标一样，第319步才分开。

打开[三列慢放](../../records/reports/rise-wait-confirm/rise.mp4)。第一行是346号，第二行是465号。黄色提示表示候选正在多等一拍。要判断目标有没有改变，查[逐拍指令](../../records/reports/rise-wait-confirm/gate.csv)里的`delta`。最后到[持稳统计](../../records/reports/rise-wait-confirm/focus.csv)找`stable_controls`，150拍才够连续3秒。

**第三步，自己复算一个高度差。** 在[677号高度表](../../records/reports/stand-head-clearance/floor.csv)里搜索`selected-first,677,347,`。头部与最低脚底的高度差为−0.032−(−0.476)=+0.444mm。虽然头比脚高，头部自身仍低于地面零线。看[同一帧的两种参照](../../records/reports/stand-head-clearance/reference.png)，就能理解为什么直接拿脚底当地面会提前切到站立。

在XGO-Duck目录使用装有NumPy的Python执行下面的命令即可复查。它们只读归档文件，不启动仿真或连接机器人。

```powershell
python scripts/validation/recount_rise_second_wait.py
python scripts/validation/recount_rise_wait_confirm.py
python scripts/validation/recount_stand_observed_gates.py
python scripts/validation/recount_stand_head_clearance.py
```


### 关节目标算出来了，为什么还要限速

先打开[右髋交接曲线](../../records/reports/stand-package-blend/blend.png)。紫色线是站立策略希望达到的角度，橙色线是它与起身目标混合后的值，深蓝色线才是最终目标。先只看223号原控制甲。这里的角度单位是弧度，0.04rad约等于2.3°。

1. 在[交接逐拍表](../../records/reports/stand-package-rise/packets.csv)中搜索`selected-first,223,353,`。第353步的`standing_fraction`为0.28。第347步是第1拍，所以这是第7拍，站立占7/25。
2. 找到`right_hip_rise`和`right_hip_stand`，在计算器里输入0.08675×0.72+0.87990×0.28，结果约0.30883rad。用`right_hip_mix`核对。
3. 上一行第352步的`right_hip_final`约0.11187rad。每拍最多加0.04rad，这一拍右髋反馈为零，所以结果约0.15187rad。比较最后两列，它们分别是重算目标和仿真实际收到的目标。它们都表示指令，实际关节角需要另外读取。
4. 打开[两遍慢放](../../records/reports/rise-restore-steps/rise.mp4)，在[第200步](../../records/reports/rise-restore-steps/step-200.png)暂停。第一行两列都只显示头部接触。再看[载荷曲线](../../records/reports/rise-restore-steps/solver.png)，第200步对应(200−175)×20ms=500ms。右脚积分时仍受力，刷新后两遍都变成0。判断一张截图代表哪个时刻，要先读清接触数据来自哪一步。
5. 在XGO-Duck目录运行`python scripts/validation/rebuild_stand_package_rise.py`。看到2620个状态和16次交接后，按[完整复查说明](../../records/reports/stand-package-rise/README.md)核对误差。表中235、836号的−1表示这段轨迹没有交接。

### 同一道指令，脚部接触为什么会不同

打开[223号曲线](../../records/reports/rise-blend-window/timeline.png)。先看第二张图，第200步两组的目标差仍为0。再看第一张图，同一步躯干转速已有差异。只看发给舵机的指令，容易漏掉身体状态的变化。

1. 在[首次分歧表](../../records/reports/rise-blend-window/prefix.csv)中搜索`223,selected-first,pitch-sum`，分别找速度`v`、接触标志`feet`和指令`target`。读`any`列，应得到176、200、300。第176步的差异很小，不能凭它推断最后一定会倒。
2. 在[逐拍表](../../records/reports/rise-blend-window/ticks.csv)搜索`223,349,0,360,`。左脚接触标志`left`为1，左脚载荷`left_bw`为0。看下一行，第361步载荷回到约0.375倍体重。这里的0是实测值，空白代表这条轨迹没有载荷记录。
3. 自己核对两遍原控制。在首次分歧表搜索`223,selected-first,selected-repeat`，看看哪一列先不同。答案是速度第176步、接触标志第203步、目标第300步。[复算方法与曲线说明](../../records/reports/rise-blend-window/README.md)

### 目标越界了，控制器真的动手改了吗

打开[三列同步慢放](../../records/reports/rise-pitch-sum/rise.mp4)，只看第一行223号。左、中两列是同一套控制重复两遍，右列是双髋限制。先暂停在[第388步](../../records/reports/rise-pitch-sum/step-388.png)，再看[第418步](../../records/reports/rise-pitch-sum/step-418.png)。右列后来倒下了。要判断原因，先找出控制器第一次真正改了什么。

1. 打开[两髋指令表](../../records/reports/rise-pitch-sum/projection.csv)，找到以`223,373,`开头的一行。最后一列`effective`为0。看`before`和`after`，两者都是−0.5196rad。虽然绝对值大于0.45rad，原指令已用尽两侧各0.04rad的每拍调整额度，这一拍没法再改。
2. 往下找到223号第一行`effective`为1的记录。第388步，两个髋关节目标角相加从−0.4523rad变成−0.4500rad。这里读的是发给关节的目标角。实际角度看[逐拍表](../../records/reports/rise-pitch-sum/timing.csv)里的`pitch_measured`。
3. 往前退一拍，在逐拍表搜索`223,349,387,`。原控制甲`selected-first`和候选`pitch-sum`的`vertical`分别是+0.275和−0.256rad/s。这列表示从上方看机身绕竖直轴转得多快。正负相反说明两者已经朝不同方向转。第388步才下发的改动无法解释第387步的差异。
4. 自己试一次。在[首次事件表](../../records/reports/rise-pitch-sum/onsets.csv)查`677,pitch-sum`，用`first_effect`减去`first_yaw_gt1`再乘20ms。你应得到(390−357)×20ms=660ms。这个时间是两个事件的间隔，期间速度可能回落。

在XGO-Duck目录运行`python scripts/validation/onset_rise_pitch_sum.py`，看到`Verified 12 entry and intervention timelines`即完成复查。[完整对照结果](../../records/reports/rise-pitch-sum/README.md)列出了每组896例的成绩。判断同一项改动是否值得保留，要看整批结果，也要确认分歧出现在改动之后。

### 站稳了5步，为什么最后还是摔了

**先练习只看时间顺序。** 在[677号两遍原控制慢放](../../records/reports/rise-late-window/comparison.mp4)中，左窗为甲，右窗为乙。暂停在[第368步](../../records/reports/rise-late-window/step-368.png)，两边都约4.88°。再看[第450步](../../records/reports/rise-late-window/step-450.png)，乙已经倒下。找原因时，可以先检查在哪一步超速，再看哪只脚失去接触。

1. 在VS Code打开[两遍原控制逐拍读数](../../records/reports/rise-late-window/pair-677.csv)。按Ctrl+F输入`selected-repeat,401,`。这一行是乙的第401步。对着第一行列名看，`speed`为1.476rad/s，超过1rad/s。此时左右脚接触标志`left`和`right`都是1。
2. 往下读第403至407步，`all_conditions`连续5次为1。每步20ms，合计100ms。末段需要连续150步，也就是3秒。再看第408步，转速回到1.097rad/s，两只脚仍有接触。
3. 找乙的第418步，原评分里的`left`首次在评分段变成0。[重新计算的接触点和载荷](../../records/reports/rise-return-axes/README.md)显示，第415步左脚已短暂卸载，第416步又恢复。第408步超速比这次卸载早了(415−408)×20ms=140ms。第420步倾角才超过15°。用[三条曲线](../../records/reports/rise-late-window/pair-677.png)核对评分时刻。
4. 把搜索词换成`selected-first,408,`。甲的转速为0.494rad/s。两边交接时刻相同，后续转速差异值得继续查。数据来自两次原控制，不能把甲乙差异归功于改了参数。

在装有NumPy的Python环境中，从XGO-Duck目录运行`python scripts/validation/recount_rise_late_window.py`。找到`677 complete 2 of 12`。这里是同一场景重复12次，不能读作12台机器的表现。[完整分析](../../records/reports/rise-late-window/README.md)还列出其他7例。

想看单项改动，另读[右髋侧摆对照](../../records/reports/rise-right-roll/README.md)。它用单独等待路径重新保存的第388步快照。运行`python scripts/validation/recount_rise_right_roll.py`可看到实际修改的9拍以及`advance`为False。关节目标改了，评分段超速次数仍是2次。

### 慢放看着没抬脚，右脚一直在受力吗

先打开[六画面慢放](../../records/reports/rise-yaw-fork/comparison.mp4)。下排左、中是两次单独等待，右边只限制左髋偏航。先猜哪一组的右脚短暂离地，再打开[4ms接触曲线](../../records/reports/rise-yaw-impulse/contact.png)。曲线来自另一次同快照补录，以下读数都取这次补录。

1. **看大步。** 打开[控制步记录](../../records/reports/rise-yaw-impulse/motion.csv)，在VS Code里搜索`limit,394,`。看表头对应的`right_bw`，这是右脚承担的体重比例。第394步和395步开始时都有载荷。
2. **放大到小步。** 在[求解步记录](../../records/reports/rise-yaw-impulse/substeps.csv)中搜索`limit,394,`。一拍20ms包含5次求解，每次4ms。看`right_Fz`这一列，单位为牛顿。第124、128、132ms都是零，合计3×4ms。换成`wait-a,394,`和`wait-b,394,`，两次都只在128ms为零。表中时间从第388步开始算。
3. **检查有没有真正离地。** 看同一行的`right_gap_um`。正值表示脚底最低点高于地面。最大值20.57µm，约0.021mm。录像很难分辨这么小的间隙。
4. **看何时开始刹住旋转。** 在同一张表搜索`,396,2,`，对应168ms。这一段机身沿负方向转，`net_Nm`转正代表地面开始提供反向力矩。两次等待已转正，限速组要到172ms才转正。再看[角冲量表](../../records/reports/rise-yaw-impulse/impulses.csv)中396至397的三行，`net`依次为+0.245、+0.207和−0.182mN·m·s。它们表示整拍累积的作用。

**自己验算。** 在已安装NumPy的Python环境中，从XGO-Duck目录运行以下命令。只读取随仓库提供的轨迹，不训练也不连接设备。

```powershell
python scripts/validation/recount_rise_yaw_impulse.py
python scripts/validation/score_rise_yaw_impulse.py
```

第一条最后显示`[2, 2, 2]`，三组从第401步起各超速两次。第二条最后显示`Verified 750 solver samples and 12 angular impulses`。两次变化的时间次序已确认，单凭这些读数还无法认定第394步的卸载导致了第396步的延迟。[查看完整分析](../../records/reports/rise-yaw-impulse/README.md)

### 左转卡在起步还是转得慢

打开[325号同步慢放](../../records/reports/route-drive-tracking/turn325.mp4)，等左上角显示1.84秒。上排已经靠一只脚接地，下排仍双脚接地。在[第2秒的接触表](../../records/reports/route-drive-tracking/contact325.csv)中，both等于50表示这一秒采样50次，每次两只脚都碰到地面。它没有告诉你哪只脚承重更多。

在XGO-Duck目录运行`python scripts/validation/recount_route_drive_tracking.py`。最后四行接触计数依次为10、3、50、50。再看[速度图](../../records/reports/route-drive-tracking/README.md)右下角，橙色虚线到第13秒才持续升高，橙色实线到第20秒才升高。能转起来和能按时转起来是两个问题。

### 前进速度该先改哪一段

看同一张图的左上角，横向点线是0.15m/s目标。第2至4秒已经达到目标，后面才降到约0.12m/s。打开[分段结果](../../records/reports/route-drive-tracking/summary.csv)，看forward对应的first5和last15。后者更大，适合先查稳态。换成strafe-right，前5秒的误差更大。两侧平移还要分开看。

最后打开[8ms延迟组的294号慢放](../../records/reports/route-lag-full/comparison.mp4)。第401步下排仍未站直，不能拿这个场景的后退速度和原组求平均。

### 亲手量一次电机延迟

[690号左膝曲线](../../records/reports/route-drive-release/motor.png)左图中，灰点线是原控制发出的目标，彩色线表示各组接收到的目标。打开[逐间隔记录](../../records/reports/route-drive-release/trace.csv)找`lag,501`。从第501个间隔的指令发出到第503个间隔收到，相差两个4ms电机间隔。即使仿真器此时每2ms求解一次，电机仍等了8ms。

在XGO-Duck目录运行`python scripts/validation/recount_route_drive_release.py`，对照三组的延迟、落地姿态变化数和触及供电下限的场景数。[测试范围与结果](../../records/reports/route-drive-release/README.md)

## 自己算一次左膝目标

先打开[三栏同步慢放](../../records/reports/rise-early-integral/rise.mp4)。上排297号，下排677号。左、中两列用的是同一控制方式。右列只减小起身早期的关节角度补偿。观察第401步的颜色，再看能否把青色保持到第550步。

### 第一步，读懂三个角度

以[前一次对照的第一拍数据](../../records/reports/rise-feedback-start/onset.csv)为例，找`297,selected-first,304,335,left_knee`这一行。304是仿真控制步，335是规划走到的那一拍。当关节速度、路径和脚底载荷达到条件时，程序会跳过一段等待。

|要找的数|列名|第304步左膝|
|---|---|---:|
|规划希望关节到哪里|plan|0.60492694rad|
|实际测到哪里|actual|0.69761795rad|
|发给关节的目标|sent|0.5956578rad|

实测比规划大约0.09269rad。第一次补偿取差值的十分之一，向小的方向修正约0.00927rad。用0.60493减0.00927得到0.59566rad，和表里发出的目标一致。下一拍还会加上之前的补偿，直到达到±0.12rad。每拍能改变的目标角度还受0.04rad上限约束。

### 第二步，核对改动是否送到了关节

打开[新对照的逐拍记录](../../records/reports/rise-early-integral/early.csv)，找`early-integral,297,`的第一行。看`normal`、`command`和`received`。这里三列依次是同样的姿态按原系数会给出的目标、新系数给出的目标、仿真器实际收到的目标。`joint`指当拍目标变化最大的关节，左膝实测角单独看`knee_measured`。

### 第三步，核对结果

在XGO-Duck目录打开终端，依次运行以下命令。只需Python和仓库里的数据表。

```powershell
python scripts/validation/recount_rise_feedback_start.py
python scripts/validation/recount_rise_early_integral.py
```

第一条末行应显示`Matched 636 control packets`。第二条把两遍原控制和候选分别计数。本次应看到`fixed recoveries [677]`和`pass False`。再打开[297号速度图](../../records/reports/rise-early-integral/speed.png)，右图橙色区域就是第403至409步。找[逐拍表](../../records/reports/rise-early-integral/terminal.csv)里的`297,405`，倾角只有0.37°，转速却达到1.45rad/s，比1rad/s的上限高。这就是只看截图容易漏掉的7拍之一。

看[固定8例](../../records/reports/rise-early-integral/fixed.csv)时，先看两列`repeat`是否都为0，再核对`triggered`和`candidate`是否都为1。两列`reference`是此前标称摩擦完整路线的起身和滚翻准入，用于分辨别的起始状态下也会出现的问题。[查看完整对照](../../records/reports/rise-early-integral/README.md)

## 从规划通过到真正站起来

以316号为例。先在[第175步规划表](../../records/reports/rise-nominal-reserve/plans.csv)找到`316,original`和`316,candidate`。本次入口的原路径尾段共有116拍，通过0拍。候选通过116拍。这只是计算出来的姿态可以交给控制器。

再到[动态明细](../../records/reports/rise-nominal-resume/focus.csv)查找`sole-reserve,316,`。按下面顺序读。

|要确认的问题|看哪一列|如何判断|
|---|---|---|
|目标真的发出去了吗？|`delivered`|1表示已从控制日志核实下发|
|站立策略什么时候接手？|`entry`|数字是接手步号，空白表示本段没有接手记录|
|最后3秒站稳了吗？|`stable_controls`|第401至550步需要连续150拍都满足条件|
|头部还在接触地面吗？|`head_controls`|这里统计150拍中接触的拍数，载荷大小需要另看力传感器|
|具备滚翻资格了吗？|`roll`|1表示第600步获准进入滚翻|

看[三栏同步回放](../../records/reports/rise-nominal-resume/rise.mp4)时，先比较同一行三栏，再看左上角步号。关键区间逐拍显示，前后段加快。接着看[450号双脚载荷图](../../records/reports/roll-transfer-450/feet.png)。图中左脚先离开，右脚随后离开，左脚先接回。右下图的浅红色区间覆盖点线，第642步少计8.69°。

```powershell
python scripts/validation/recount_rise_nominal_resume.py
python scripts/validation/recount_roll_transfer_450.py
```

第一条命令把固定8例内外的恢复分开，`fixed recoveries`只计算固定8例中两遍原控制都没有通过且候选实际干预并通过的场景。第二条命令的4行中，只有最后一行第642步少计角度为8.691°。

## 为什么只差1ms，接地结果就会不同

1. 暂停在[85号第625步](../../records/reports/roll-nominal-hip/step-625.png)。上排是同一份存档恢复的两遍原控制。左边标着“头部”，右边标着“未接地”。此时右髋角显示相同，实际接触却要看头部。
2. 打开[85号载荷曲线](../../records/reports/roll-nominal-load/timing.png)。最上面一行的0表示头部没有承受地面支持力，1表示支持力等于整机重量。蓝线在500ms到0，橙线在501ms到0。
3. 第625步正好结束在500ms。标成500ms的力来自把姿态推进到500ms的那次求解。评分看的是推进后的姿态。下一次求解从同一姿态开始，因此应核对501ms这一列的接触点。这样就能读懂为什么上排左边仍有头部接触。
4. 看[四栏同步慢放](../../records/reports/roll-nominal-hip/comparison.mp4)下排，控制器只给右髋俯仰加了0.02rad。下排两例同一拍都接地，整组效果还要看下面的统计。

在XGO-Duck目录依次运行这两行，无需显卡或机器人。

```powershell
python scripts/validation/recount_roll_nominal_load.py
python scripts/validation/recount_roll_nominal_hip.py
```

第一条命令会输出1346、1362，两行的下一次求解差异都为0。第二条命令每组依次列出第622步右髋平均角度、头部平均弱载毫秒数、未接地拍数、准入总数和最少一组的准入数。先看前两列能否说明动作真的变了，再看其余列是否支持采用改动。可用[右髋对照报告](../../records/reports/roll-nominal-hip/README.md)核对。

## 如何复查脚底高度和滚翻转角

在VS Code打开XGO-Duck文件夹。从“终端”菜单打开终端，运行下面两行。脚本只读取仓库中的表格，不需要显卡或机器人。

```powershell
python scripts/validation/recount_rise_tail_balance.py
python scripts/validation/recount_roll_nominal_pair.py
```

**练习一。脚下有力，为什么规划还会中断？**

1. 打开[脚底高度图](../../records/reports/rise-tail-balance/sole.png)左上角的316号首遍。橙线是原路径，点线是检查下限。负值表示模型脚底低于地面。
2. 在[逐拍表](../../records/reports/rise-tail-balance/tail.csv)查找`selected-first,316,original,382,`。右脚最低点约−0.501mm，低于−0.5mm。此时`static_ok`为1，表示电机在静止时有能力支撑。几何检查`support_ok`为0，表示姿态不符合限制。
3. 搜索`selected-first,316,reserve,382,`。检查两列是否都为1。第一条命令的三行输出中，`plans`依次为1、1、7，每组共7份。这里的7表示7份规划可以通过检查。再看[595号首遍原仿真](../../records/reports/accepted-route-nominal/planning.csv)，它虽然有路径，起身列`rise`却为0。

**练习二。已经转过一圈，为什么滚翻没通过？**

1. 打开[滚翻接地图](../../records/reports/roll-nominal-pair/contacts.png)，找到140号黑框。第623步，首遍A为橙色，复遍B为蓝绿色。对应[逐拍表](../../records/reports/roll-nominal-pair/contacts.csv)中的`ground`从0变为1，接地的是头。
2. 查[左转组表格](../../records/reports/roll-nominal-pair/left-turn.csv)的`selected-first,140,`。几何转角365.79°，第624至646步未计入30.24°，窗口外还要扣去6.63°，侧倾损失为0°。手算365.79−30.24−6.63＝328.92°。
3. 第二条命令的140号一行应显示`140 623 328.924 350.341`。依次是场景、首次接地差异步号、首遍和复遍的有效转角峰值。330°是角度下限，完成滚翻还需检查落地和持稳。

## 为什么已经滚翻，起身还会被扣分

打开[起身三栏慢放](../../records/reports/accepted-route-nominal/rise.mp4)。左边316号没有站直，中间297号站起来后又失稳，右边439号持续站稳。先看第475步，再看表格。影片是首遍，下面第二步会切到复遍。

1. 打开[两遍逐拍记录](../../records/reports/accepted-route-nominal/holds.csv)。搜`selected-first,297,`，从第401步到550步看stable。1代表该拍合格。150拍里只有21个1，不能算连续站稳3秒。
2. 改搜`selected-repeat,297,`。第404至406步两脚都在地面，speed却大于1rad/s。这里只差3拍，仍然没有达到连续150拍的条件。
3. 再看复遍第576至600步的pre_roll。这25拍全部合格，所以能进入滚翻。到[每例得分表](../../records/reports/accepted-route-nominal/worlds.csv)里搜`1.0,selected-repeat,297,`。rise是0，roll_entry是1。滚翻能继续，起身这一项的得分仍是0。
4. 在XGO-Duck目录运行`python scripts/validation/recount_accepted_route_nominal.py`。首遍会看到`controls 1125`和`complete not run`。对照[七组指令](../../records/reports/accepted-route-nominal/commands.csv)中的turn-left，准入列是120，完成列留空。没有执行的最后20秒不能填成零分。

[已验收方案标称摩擦回归](../../records/reports/accepted-route-nominal/README.md)对照了同一方案在两种摩擦下的表现。

## 只看一拍能猜到439号会不会站稳吗

先看[三轴角速度图](../../records/reports/rise-trunk-axes/rates.png)右下角。第8拍红线有一个尖峰，说明这一拍在原来的三个场景里能区分两组。换到完整路线，试着自己猜两次。

1. 在VS Code打开[跨路线结果](../../records/reports/rise-trunk-axes/transfer.csv)，搜索`online-standing-transfer,selected-repeat,439,`。第344步接手，8拍后是第352步。假设sy小于−0.092rad/s就会失稳。这行约−0.537，所以flag为1。再看最后的complete为1，实际通过了。这是一次误报。
2. 搜索`walk-stance-route,selected-first,439,`。第358步sy约+0.009，flag为0，complete也是0。算法没提醒，实际未通过。这是一次漏报。对照[四画面慢放](../../records/reports/walk-stance-route/rise-439.mp4)的右上与左下两栏。
3. 在XGO-Duck目录运行`python scripts/validation/recount_rise_trunk_axes.py`。看输出中带all的行，missed是漏报，false alarms是误报。两个数字都要查。[完整解释](../../records/reports/rise-trunk-axes/README.md)

## 先看蓝柱还是红柱

打开[左膝策略输入图](../../records/reports/rise-knee-inputs/contributions.png)。左边是404号，右边是439号。每组柱子回答同一个问题，哪一项输入让策略想把左膝再调低一些？

1. 看右图第19至20拍。蓝色向下最多，灰色也很接近。再看第22至23拍，红色向下最多。这里红色代表上一拍策略输出的14个动作，包含双腿和头颈。
2. 打开[五项贡献表](../../records/reports/rise-knee-inputs/factors.csv)，搜索`knee-reversal,439,22,23,`。delta约−0.816rad，memory约−0.588rad。把omega到memory五列相加，就能算出delta。
3. 到[下发记录](../../records/reports/rise-knee-history/history.csv)查`knee-reversal,439,358,23,`。target减prior约−0.04rad。策略想改变多少、控制器发出多少、膝盖走了多少，要分开看。
4. 在XGO-Duck目录运行`python scripts/validation/recount_rise_knee_inputs.py`。末行应有`54 windows`和`1728 outputs`。想知道五项怎么分开算，见[左膝为什么在接手后突然回落](../../records/reports/rise-knee-inputs/README.md)。

## 策略改了主意，为什么发出去的角度一样

打开[左膝曲线](../../records/reports/rise-knee-history/commands.png)，看下图439号。蓝线是实际发出去的目标。短竖线表示控制器替换了两膝的记忆，橙圈表示这次替换改变了当拍左膝指令。试着找到第一根短竖线和第一个橙圈。

1. 打开[逐拍数据](../../records/reports/rise-knee-history/history.csv)，搜索`knee-reversal,439,358,32,`。第358步接手，32拍后是第390步。上一拍目标prior约−0.04939rad，每拍最多减少0.04rad。这一拍最低能发多少？相减得到−0.08939rad。
2. 看left_raw和left_raw_kept。用上次下发的目标替换记忆时，策略想发−0.416rad。保留原记忆时想发−1.094rad。两者都比允许值低，所以limited和limited_kept相同。图上这里只有短竖线。
3. 搜索`knee-reversal,439,358,52,`。这次limited为−0.03602rad，limited_kept为+0.04398rad，图上出现橙圈。后者是用同一帧另算的结果，只有前者实际用于仿真。
4. 从XGO-Duck目录运行`python scripts/validation/recount_rise_knee_history.py`。末行应有`333 paired knee commands`、`42 swaps`和`15 left changes`。看[完整解释](../../records/reports/rise-knee-history/README.md)再对照慢放。

## 指令相差0.08rad，膝盖也动了这么多吗

先看[三栏慢放](../../records/reports/rise-knee-reversal/handoff.mp4)里404号，再打开[左膝逐拍记录](../../records/reports/rise-knee-reversal/delivery.csv)。每行间隔20ms，角度单位是弧度。以站立控制器接手那一拍为第0拍。

1. 在VS Code按Ctrl+F搜索`knee-reversal,404,343,19,`。第343步接手，往后19拍是第362步。上一拍目标0.44279，原控制提议0.48279，实际下发0.40279。相对原提议少0.08，相对上一拍只减少0.04。
2. 发令前实测0.43391，下一行实测0.43344。相减只变化约−0.00047rad。这样读表能把指令变化和实际运动分开。
3. 搜索`knee-reversal,404,343,22,`。原提议和下发都等于0.28279。此时规则仍在检查，但没有额外改动。再看[对照报告](../../records/reports/rise-knee-reversal/README.md)中“四拍之后”，后面的17拍由原控制器继续下调。
4. 在XGO-Duck目录运行`python scripts/validation/recount_rise_knee_reversal.py`。找到`slew_after 404 knee-reversal 17 382`和末行`PASS`。前者说明连续17拍到第382步，后者说明记录核对一致。动作验收看`shared gains []`，本次共同恢复0例。

## 多通过两例，怎么查是不是修改起效

打开[第401步对比图](../../records/reports/rise-neck-first/step401.png)，看第一排404号。左、中两栏是原控制，右栏是候选。右栏站住了。先猜是不是新指令起了作用，再打开[逐场景表](../../records/reports/rise-neck-first/worlds.csv)。

1. 搜索`,404,supine,`，看changed和complete。三组changed都是0，只有候选complete为1。新指令没有发给404号。
2. 换成`,439,supine,`。候选changed为1，complete仍是0。再到[关节记录](../../records/reports/rise-neck-first/delivery.csv)搜`neck-first,439,357,0,`。original是控制器原提议，target是实际下发，measured是发令前读到的实测角。下一行才是20ms后的结果。
3. 在XGO-Duck目录运行`python scripts/validation/recount_rise_neck_first.py`。changed列出223、439、531号，shared gains为空。只有实际调整过、原来两次都失败、这次成功的固定场景才计入共同恢复。

[完整动作慢放](../../records/reports/rise-neck-first/handoff.mp4) · [为什么从颈部开始检查](../../records/reports/rise-tracking-pair/README.md)

## 同样的程序，为什么要跑两次

打开[两遍原控制慢放](../../records/reports/rise-route-replay/handoff.mp4)，先看最下排的531号。两边运行同一个程序。到[第401步](../../records/reports/rise-route-replay/step401.png)，左边倒下了，右边仍站着。

1. 在[头部接触表](../../records/reports/rise-route-replay/contact.csv)中搜索`,531,344,`。points代表头部接地点数，start等于1代表这一拍开始接手。首遍接地点数为0，复遍还有1个。
2. 搜索`,531,350,`。复遍这时才接手。相差6拍，每拍20ms，合计120ms。
3. 打开[逐场景判定](../../records/reports/rise-route-replay/worlds.csv)搜`,531,`。最后一列complete在首遍为0、复遍为1。同样的程序本身就可能差1例。评估新改动时，先看两遍原程序是否反复在同一例失误，再检查新方法是否解决了同一例。

在XGO-Duck目录运行`python scripts/validation/recount_rise_route_replay.py`。看到共同遗漏编号439后，可以对照[固定8例名单](../../records/reports/rise-route-replay/README.md)，检查为什么531号没有计入。

## 头部离地了，为什么还要等

打开[接手曲线](../../records/reports/rise-head-clearance/timing.png)，先看下排。左图红线是头部载荷，右图蓝线是机身倾角。每拍20ms。先猜第344、348、349步中哪一步能站起来，再去[逐拍记录](../../records/reports/rise-head-clearance/standing-support-clock.csv)搜`672,selected-first,344,`。

- 第344步，头部已离地。看earliest这一列，最早允许接手的是第345步。
- 第345到347步，points为2，表示头部又有两个接触点。左右脚一直在承重。
- 第348步，points回到0。倾角tilt_deg为19.48°，还超过19°。
- 第349步，倾角约16.96°。此时entry和当前步号相同，站立控制器开始接手。是否站稳还要继续检查后面的动作。

在XGO-Duck目录运行`python scripts/validation/recount_rise_head_clearance.py`。看到PASS后，打开[接手分析](../../records/reports/rise-head-clearance/README.md)，试着用两遍遗漏编号找出重复出现的场景。

## 查一拍数据的来源

一拍是机器人更新一次控制指令的时间，本例为20ms。先看[滚翻慢放](../../records/reports/roll-velocity-delay/delay.mp4)，下排是196号。再打开[关节速度输入表](../../records/reports/roll-velocity-delay/packets.csv)。

1. 搜索`selected-first,extra,601,`。v196_in是第601步收到的左髋俯仰速度，约−0.211rad/s。v196_sent是模型用到的速度，约−0.161rad/s。
2. 往上一行看第600步的v196_in，应该和第601步的v196_sent一样。原观测已经延迟20ms，这一次又多等了20ms。
3. 在[站立接手表](../../records/reports/rise-before-yaw/pairs.csv)中搜索`left-yaw,439,345,`。points等于2，表示头部还有两个接触点。读到第352步时才变成0。再找672号第348步，接触点已经为0，但tilt约19.48°，高于接手条件19°。同样是晚7拍接手，过程有区别。

在XGO-Duck目录运行以下命令。第一个输出首入口七组准入数，第二个输出每拍的头部接触点数。看到PASS即可与表格交叉核对。

```powershell
python scripts/validation/recount_roll_velocity_delay.py
python scripts/validation/recount_rise_before_yaw.py
```

[接手前逐拍复查](../../records/reports/rise-before-yaw/README.md) · [关节速度延迟](../../records/reports/roll-velocity-delay/README.md) · [同步慢放](../../records/reports/roll-velocity-delay/delay.mp4) · [时序曲线](../../records/reports/roll-velocity-delay/signals.png)

## 目标调小了，为什么关节角还在增大

1. 先看[左髋慢放](../../records/reports/standing-left-yaw/handoff.mp4)。最上面一排是439号，右列Hip yaw correction表示上一拍确实改动了左髋偏航目标。偏航可以想成从上方看机器人向左或向右扭转。
2. 打开[下发记录](../../records/reports/standing-left-yaw/delivery.csv)，搜索`439,377,`。prior_rad是上一拍目标0.1988rad，proposed_rad是本拍原提议0.2388rad。减去0.02rad后，actual_rad是实际下发的0.2188rad。相对上一拍，它仍增加了0.02rad。
3. measured_rad是当时的实测角0.1588rad，after_rad是20ms后的0.1643rad。新目标仍高于实测角。自己算一下，调小目标和让关节反向是两个不同的问题。
4. 查[逐拍记录](../../records/reports/standing-left-yaw/trace.csv)中的`left-yaw,439,366,`，feet已经为0。首次修正还要等11拍，因此不能用这次修正解释第366步的支撑中断。

## 站起来的截图够不够

打开[第815步截图](../../records/reports/roll-switch-support/step-815.png)，看中间一排196号。三个画面都像站住了。左、中两格的Best hold是55，右格是100。仿真每拍20ms，55拍是1.1秒，100拍是连续2秒。只有右格达到这项持稳要求。

看[同步慢放](../../records/reports/roll-switch-support/support.mp4)，再读[支撑表](../../records/reports/roll-switch-support/support.csv)。搜`event,196,690,`。left是拍末左脚接触标记，left_bw是这一整拍左脚平均承担了多少体重。这里left等于0，left_bw约为0.597，说明这20ms内左脚受过力，到拍末已经离地。

在XGO-Duck目录运行下面的命令。第一条应显示共同新增固定场景为空，第二条应显示三条新分支使用同一快照，和历史实验的快照不同。

```powershell
python scripts/validation/recount_standing_left_yaw.py
python scripts/validation/recount_roll_switch_support.py
```

[前进组逐例核对](../../records/reports/route-prefix-audit/README.md) · [站立接手曲线](../../records/reports/rise-pair-transfer/README.md) · [左髋偏航对照](../../records/reports/standing-left-yaw/README.md) · [左髋慢放](../../records/reports/standing-left-yaw/handoff.mp4) · [切换前后支撑](../../records/reports/roll-switch-support/README.md) · [落地慢放](../../records/reports/roll-switch-support/support.mp4)

## 速度改善了，怎么还少完成1例

假设你要决定下一轮继续提高前进速度，还是先改善起身和滚翻。先看每一关能走到哪一步，再读速度。

1. 在VS Code打开[七组统计](../../records/reports/route-prefix-audit/groups.csv)，搜索`forward`。首遍从123到125，多2例。复遍从127到124，少3例。合计从250到249。
2. 打开[差异场景](../../records/reports/route-prefix-audit/differences.csv)，搜索`selected-repeat,forward,439,`。原方案显示complete，候选显示before_roll，表示这次连滚翻都没有开始。再找725号，angle表示有效转角不足。两次都没机会执行前进指令。
3. 看[同编号速度图](../../records/reports/route-prefix-audit/comparison.svg)。首遍只有121个编号在两条路线都进入了前进段。蓝条是原方案，绿条是候选，越短表示越接近目标。前进的20秒平均误差从约25.0mm/s降到8.7mm/s。复遍共同进入123例，也能看到改善。比较速度和统计全程完成数要分别看各自的分母。

## 右脚离地是失稳的起点吗

打开[接手曲线](../../records/reports/rise-pair-transfer/handoff.png)，从上到下依次看404、439和672号。只看橙色和紫色两条候选曲线。横轴0代表站立控制器接手，右列的横虚线是20°，圆点标出右脚第一次失去接触的时刻。

- 在[事件表](../../records/reports/rise-pair-transfer/events.csv)搜索`candidate,selected-first,439,`。entry是350，tilt20是42，right_off是48。用350加42得到第392步，用350加48得到第398步。先倾斜，120ms后右脚才失去接触。
- 换成672号。相对第36拍右脚已经失去接触，第50拍倾角才超过20°，先后顺序反了。接触标记只能告诉你当时有没有碰到地面，承重还要看接触力。
- 打开[逐拍信号](../../records/reports/rise-pair-transfer/signals.csv)。按编号和绝对步号查找，用relative列核对相对步号。entry空白表示没有记录到这次接手，不能把它当成第0步。

在XGO-Duck目录运行以下命令，无需显卡。第一个脚本核对3584条完整路线记录，第二个脚本核对6412条观测。两个末行都应显示PASS。

```powershell
python scripts/validation/recount_route_prefix_audit.py
python scripts/validation/recount_rise_pair_transfer.py
```

## 怎样看懂两次相反的接地变化

用VS Code打开XGO-Duck文件夹。先看[第643步截图](../../records/reports/roll-hip-approach/step-643.png)，把每排当作一次小实验。左、中是同一个控制方法重复两次，右侧只改了20ms的双髋目标。Ground旁的ON表示有部位接地，OFF表示离地。

1. [慢放](../../records/reports/roll-hip-approach/support.mp4)从第639步开始。第643步上排右栏从OFF变为ON，下排右栏从ON变为OFF。动作相差很小，读画面下方的接触标记比目测脚底缝隙更可靠。
2. 在[逐拍表](../../records/reports/roll-hip-approach/cases.csv)里搜索`selected-first,approach,10,643,`，再搜`selected-repeat,approach,134,643,`。看ground列，应该分别读到1和0。把approach换成control-a或control-b，原控制的两行分别是0和1。
3. 打开[分组统计](../../records/reports/roll-hip-approach/summary.csv)，找group等于exposed的行。speed640是改动后一拍的左髋平均转速，contact643是三拍后接地的例数。两个入口的转速都下降，只有首入口接地增加。再看group等于all的done列，首入口候选875例，原控制较好的一遍876例。因此保留原控制。
4. 在终端执行下面两条命令。第一条告诉你哪些转角缺口在落地前就已出现。第二条从逐例结果重新计数。看到PASS表示表格复算一致，是否采用要看[预先写好的比较条件](../../records/experiments/roll-hip-approach/protocol.md)。

```powershell
python scripts/validation/recount_roll_landing_balance.py
python scripts/validation/recount_roll_hip_approach.py
```

[滚翻转角分解](../../records/reports/roll-landing-balance/README.md) · [双髋单拍对照](../../records/reports/roll-hip-approach/README.md) · [同步慢放](../../records/reports/roll-hip-approach/support.mp4) · [接地与转角曲线](../../records/reports/roll-hip-approach/lost.png)

## 一拍接住了，整圈就能转够吗

用VS Code打开XGO-Duck文件夹。在下面的练习中，一拍指20ms。机器人每拍收到一次关节目标，物理引擎在这一段时间里分20次计算运动。这里使用滚翻中段的1ms求解步长。

1. 先看[175号与236号同步慢放](../../records/reports/roll-neck-support-step/support.mp4)。上排175号，下排236号。左、中两栏都用原控制，右栏只在第624步给颈部俯仰目标加0.02rad。看[第625步](../../records/reports/roll-neck-support-step/step-625.png)，六格Ground都显示ON，表示此时有部位接地。
2. 打开[逐例表格](../../records/reports/roll-neck-support-step/cases.csv)，搜索`selected-first,pulse,236,628,`。这一行contact为0。对照`selected-first,control-a,236,628,`，这里为1。两组从同一个姿势开始，几拍以后接触状态就不同了。
3. 看[第660步](../../records/reports/roll-neck-support-step/step-660.png)。上排右栏的峰值超过330°，下排右栏只到328.30°。同一个改动让175号转够了，却让236号少转了。再看[全部场景](../../records/reports/roll-neck-support-step/summary.csv)，读每个入口的done列，候选都低于较好的那遍原控制。
4. 想知道为什么调整颈部，打开[电机表](../../records/reports/roll-contact-margin/actuators.csv)，找`selected-first,625,head_pitch,`和`selected-first,625,neck_pitch,`。看torque_plus列。一个是0，另一个是4445。它们是力矩发生变化的次数。头部俯仰已经达到电压上限，颈部俯仰还能响应。

下面两条命令在XGO-Duck目录执行。预期分别看到1777条滚翻记录和5331条同状态对照记录，末行均显示PASS。完整仿真大文件留在本机，下载工程后的读者可以直接用发布的表格核对这些结论。

```powershell
python scripts/validation/recount_roll_contact_margin.py
python scripts/validation/recount_roll_neck_support_step.py
```

[电机余量和受力](../../records/reports/roll-contact-margin/README.md) · [颈部单拍对照](../../records/reports/roll-neck-support-step/README.md) · [同步慢放](../../records/reports/roll-neck-support-step/support.mp4) · [分组统计](../../records/reports/roll-neck-support-step/summary.csv)

## 目标角和实测角，先看哪一个

在VS Code打开XGO-Duck目录。先看[三栏慢放](../../records/reports/roll-head-slew/switch.mp4)。左右是同一只仿真小鸭从同一姿势开始，前两栏都用原来的定时切换，右栏只限制头部左右转动的目标变化。

1. 在[92号逐拍记录](../../records/reports/roll-head-slew/signals.csv)找到`head-slew,92,686,`。上一拍目标是1.215rad，模型这一拍想去0.285rad。每秒最多改2rad，每拍0.02秒，所以先减0.04，实际下发约1.175rad。用`angle`列看关节真正转到了哪里。观察[100ms后的截图](../../records/reports/roll-head-slew/step-690.png)，对照图上的Target和angle。
2. 关节转慢了，身体会不会更稳？打开[曲线](../../records/reports/roll-head-slew/medians.png)。第二行看头部转速，第三行看躯干转速。再看[统计表](../../records/reports/roll-head-slew/README.md)，三组的持稳数量相同，但限速后躯干前10拍的峰值转速中位数更高。这个改法暂时保留为实验。
3. 打开[325号分屏慢放](../../records/reports/turn-left-launch/launch.mp4)。先按相同步号看，再按脚首次离地的时刻看。左边第1555拍右脚才离开地面，右边第1200拍已经做到。换脚发生的时间不同，只比同一秒的视频会漏掉后面的动作。
4. 回到起身，打开[677号逐拍数据](../../records/reports/standing-hip-tracking/observations.csv)，搜索`aligned,677,0,358,`。用`lp_prior`减去`lp_angle`，得到约−0.082rad。再看第372步，差值已变成正数。这个顺序解释了为什么只看最后几帧，容易错过最早的偏差。

以下命令只用Python标准库。每条命令最后一行都应出现`PASS`，表示对应记录能复算。是否采用候选看各自报告里的验收条件。

```powershell
python scripts/validation/recount_standing_hip_tracking.py
python scripts/validation/recount_turn_left_launch.py
python scripts/validation/recount_roll_timer_transfer.py
python scripts/validation/recount_roll_head_slew.py
```

[677号起身跟踪](../../records/reports/standing-hip-tracking/README.md) · [325号左转](../../records/reports/turn-left-launch/README.md) · [左转同步慢放](../../records/reports/turn-left-launch/launch.mp4) · [定时退出滚翻](../../records/reports/roll-timer-transfer/README.md) · [头部偏航限速](../../records/reports/roll-head-slew/README.md) · [切换慢放](../../records/reports/roll-head-slew/switch.mp4)

## 两个看起来站稳的画面，怎么判断

从这一节开始练习看结果。电脑只要有Python就能复算下面三组表格。先在VS Code打开XGO-Duck目录，按Ctrl+Shift+V预览这份手册。

1. 打开[第401步画面](../../records/reports/standing-load-alignment/step401.png)，第三排右边是677号，最下面右边是531号。两只都能站住这一拍。打开[逐步记录](../../records/reports/standing-load-alignment/trace.csv)，搜索`aligned,677,404,`，看`speed`。它是机身三轴角速度大小，约1.014rad/s，超过1rad/s的要求。即使两脚还着地，也要重新累计持稳时间。531号从第392步一直稳到第550步，覆盖了要求的第401至550步。
2. 打开[载荷表](../../records/reports/standing-support-clock/timing.csv)，搜`selected-first,672,375,`。左脚接触标志`left`为0，物理求解后载荷`left_pre`也是0。刷新后`left_post`变成约0.577倍体重。把同一时刻的读数放在一起，才知道哪个标志对应哪次受力。
3. 看[滚翻第625步](../../records/reports/roll-forward-shortfall/step-625.png)。四格姿态相近，左上角94号首遍的6.56°没有计入有效转角。对照[第654步](../../records/reports/roll-forward-shortfall/step-654.png)，329.956°仍低于330°。判断时用原始数值，显示时才四舍五入。

```powershell
python scripts/validation/recount_standing_support_clock.py
python scripts/validation/recount_standing_load_alignment.py
python scripts/validation/recount_roll_forward_shortfall.py
```

第一条核对179次单脚接触标志差异，第二条核对2688条起身记录和24项姿态计数，第三条核对10条详细轨迹和1777次滚翻起步。三条末行都应出现`PASS`。第二条的`Training gate: False`指候选仍不满足续训门槛。

[载荷读取时序](../../records/reports/standing-support-clock/README.md) · [起身单项对照](../../records/reports/standing-load-alignment/README.md) · [站立接手慢放](../../records/reports/standing-load-alignment/handoff.mp4) · [滚翻转角分析](../../records/reports/roll-forward-shortfall/README.md) · [94与461号同步慢放](../../records/reports/roll-forward-shortfall/matched.mp4)

## 为什么想改两只脚，最后只改到一只

打开[三栏慢放](../../records/reports/standing-pitch-brake/handoff.mp4)，观察第二排672号。看右边候选从第374步到第379步。黄色字表示状态，`Ankle correction`表示上一拍发生过修正。先猜一猜，两只脚的目标是否都改了。

1. 打开[逐拍下发记录](../../records/reports/standing-pitch-brake/delivery.csv)，查第一行。左踝的原目标`proposed_rad`是0.57659，实际下发`actual_rad`是0.58503，相差约0.00843rad。
2. 看同一行右踝。上一拍`right_prior`为−0.73878。每拍最多减0.04，所以最小只能到−0.77878。原目标`right_proposed`已经到了这个值，`right_actual`和它相同。改了公式，还得看发到执行器的数。
3. 打开[第401步画面](../../records/reports/standing-pitch-brake/step401.png)。中间的672号看起来站住了。查[汇总表](../../records/reports/standing-pitch-brake/summary.csv)，它最后连续持稳2300ms，要求3000ms。单帧看起来站直还不够。
4. 在VS Code终端进入XGO-Duck目录。用下面两条命令复查。第一条末行出现`False`表示这项修改尚未达标。第二条说明即使起点一样，后续轨迹也可能不同，所以要跑两遍原控制。

```powershell
python scripts/validation/recount_standing_pitch_brake.py
python scripts/validation/recount_standing_release_state.py
```

[439号接手分析](../../records/reports/rise-stance-handoff/README.md) · [双踝对照](../../records/reports/standing-pitch-brake/README.md) · [三栏慢放](../../records/reports/standing-pitch-brake/handoff.mp4) · [第100步存档与复读](../../records/reports/standing-release-state/README.md)


刚下载工程，从下面的“第一次打开工程”开始。已有训练环境，可以直接从第3课做短训练。想复核一项改动，在第8课后按问题选择实测案例。[当前阶段与验收条件](../current_goal.md)

## 从一段慢放读懂两遍复验

先在VS Code打开XGO-Duck文件夹。用5分钟完成下面的练习，电脑无需安装仿真器，也无需连接机器人。

1. 打开[第642步截图](../../records/reports/roll-boundary-77/step-642.png)。上排两只小鸭姿态很像。读图下方，左边写着“左脚”，右边写着“未接地”。一次控制步持续20ms，右边只说明这一拍结束时没有接触。[同步慢放](../../records/reports/roll-boundary-77/boundary.mp4)中关键画面停留得更久，时间以画面上的步号为准。
2. 打开[逐次求解记录](../../records/reports/roll-boundary-77/probe.csv)，搜`before_refresh20`和`after_refresh20`。它们都在第20ms，刷新后`changed_blocks`从0变为6，`constraint`从0变成极小的数。再搜`post21`，此时躯干转速差`omega`才大于0。先找变化次序，再推测原因。
3. 打开[双踝对照](../../records/reports/roll-ankle-support/contacts.csv)，只看`subset=all`的四行。把前两行和后两行各自的`lost642`相加，得到212和198。再看`lost642_646`，得到716和720。第642步离地少了，连续五拍累计却多了4拍。[双踝与头部对照慢放](../../records/reports/roll-head-load/examples.mp4)依次选取236号、649号，画面上下排是不同控制，左右列是同一控制跑两遍。
4. 在VS Code终端确认当前位置是XGO-Duck。运行下面的命令复算。它只读仓库里的表和视频摘要，使用Python标准库。

```powershell
python scripts/validation/recount_roll_boundary_77.py
```

看输出中的`both`和`different`。举例说，原控制两遍分别准入875和873例，859例两遍都准入。只通过一遍的场景有875+873−2×859=30例。程序最终打印`PASS`表示原始表与报告一致。一个新控制能否采用，还要看[两份快照的结果](../../records/reports/roll-head-load/README.md)和[全程条件](../current_goal.md)。

### 前进走得更准，为什么还差1例

这次只需要看两张表和一段录像。

1. 在[七组成绩](../../records/reports/walk-stance-route/commands.csv)筛选forward。首遍admitted和complete都是125，复遍都是124。说明进入这20秒前进测试的小鸭全部完成。再把baseline_complete两行相加，123加127等于250。候选125加124等于249。差距出现在前进开始之前。
2. 在[分段记录](../../records/reports/walk-stance-route/admission.csv)只看source为trial、command为forward的两行。before_ids两行都有439，表示它两遍都没进入滚翻。after_ids里的编号已经进入滚翻，但没进入前进。
3. 打开[439号慢放](../../records/reports/walk-stance-route/rise-439.mp4)。上排为原方案两遍，下排为新路线两遍。先看[第271步](../../records/reports/walk-stance-route/rise-271.png)，四格都是双脚接地。再看[第499步](../../records/reports/walk-stance-route/rise-499.png)，只有右上角仍站稳。一个时刻双脚接地无法证明它可以连续站稳。

用终端运行`python scripts/validation/recount_walk_stance_route.py`。如果同时看到Low friction False和PASS，说明复算与存档一致，而候选仍需改进。[九动作完整路线复验](../../records/reports/walk-stance-route/README.md)列出了所有验收条件和后续步骤。

### 动作成功了，怎么知道是不是改动起作用

[325号慢放](../../records/reports/turn-left-instant/turn.mp4)中，先只看上排。两次原控制有一次自行起步。再看下排，左边是合并调速，右边对过高的左转输入加了上限。要判断改动有没有送到，先查输入记录。

1. 打开[触发表](../../records/reports/turn-left-instant/changes.csv)，搜索325。turn-cap那一行changes为0。这次虽然转起来了，改动没有送到该场景。
2. instant-cap那行first为1185，changes为32。打开[逐拍表](../../records/reports/turn-left-instant/signals.csv)，比较同一步request和actual。前者是反馈算出的输入，后者是策略真正收到的输入。
3. 用[第1199步截图](../../records/reports/turn-left-instant/step-1199.png)核对脚底接触。再到[结果表](../../records/reports/turn-left-instant/scores.csv)查平均转速yaw_speed和误差yaw_error，判断20秒全段是否合格。

在终端运行`python scripts/validation/recount_turn_left_instant.py`，检查首入口882例、第二入口876例与[报告](../../records/reports/turn-left-instant/README.md)是否相符。

### 从一张图分清起步慢和后程慢

打开[20秒速度曲线](../../records/reports/walk-speed-retest/tracking.png)，左上角是首入口前进。虚线标出了目标速度0.15m/s。两条原控制曲线很接近，重叠处像一条线。

1. **看第1秒。** 打开[分项表](../../records/reports/walk-speed-retest/performance.csv)，只看selected-first和forward。原控制甲original-a与单项forward-0135的first都约为0.089m/s。调速从第5秒才开始，所以起步基本相同。
2. **看看第5秒之后。** 第4秒原控制甲约0.160m/s。第5秒降到0.132m/s，后15秒平均0.124m/s。单项调整只把前进平台输入从0.115改为0.135，后15秒平均升到0.145m/s。这说明这次主要补上了后程速度。
3. **自己算一行。** 在[逐例速度表](../../records/reports/walk-speed-retest/speeds.csv)中找首入口原控制甲、前进、4号场景。s01约为0.0871m/s，离目标差约0.0629m/s。将每例每秒的差取绝对值后再平均，就能算出整段平均绝对误差。
4. **最后看有没有摔倒。** [每组完成表](../../records/reports/walk-speed-retest/groups.csv)中，两遍原控制与前进单项的首入口前进组都完成128例。还要看同一行另外六组，以及第二入口的成绩。终端可运行下列命令复算。

```powershell
python scripts/validation/recount_walk_speed_retest.py
```

[速度对照报告](../../records/reports/walk-speed-retest/README.md)会解释准入、完成和通过的区别。

### 躯干转正，双脚就接稳了吗

打开[四个例子的逐拍表](../../records/reports/roll-contact-proxy/cases.csv)，找首入口甲625号。第650步倾角只有8.87°，但right为0，右脚还没接触。再往下找到第655步，左右两列都是1。这5拍会改变调整幅度。用[完整复算例子](../../records/reports/roll-contact-proxy/README.md)检查其他编号。

### 为什么把模型文件复制过去，动作也可能不同

在电脑上打开[滚翻切换表](../../records/reports/offline-slot-rehearsal/stand-switch.csv)，找到selected-first、candidate-a、782这一行。用这一行的两个数字做练习。

1. stable_start为97，表示最后一次连续持稳从滚翻开始后的第97拍算起。first_ready为196。把196减97再加1，得到100拍，正好是2秒。
2. 从滚翻开始算，196乘0.02等于3.92秒。原厂程序从首次提交动作起计时1.7秒。即使模型输出一模一样，退出动作的时刻也可能不同。
3. 打开[滤波对照表](../../records/reports/offline-slot-rehearsal/switch.csv)，找196号第615步。loaded和active都用原厂默认角，切换滤波后最大目标角差从44.60°变为33.10°。这些数是电脑算出的请求差值。实际舵机响应需要另行测量。

[查看四遍统计与信号清单](../../records/reports/offline-slot-rehearsal/README.md)。这一练习只读表格，不需要连接机器人。

### 两次都是883例，为什么还要检查编号

打开[628号同步慢放](../../records/reports/roll-stance-amplitude/landing.mp4)。如果视频打不开，先看[第658步](../../records/reports/roll-stance-amplitude/step-658.png)，再看[第709步](../../records/reports/roll-stance-amplitude/step-709.png)。上排统一使用0.30rad，右上角那只小鸭向后翻倒。下排给较晚接稳的小鸭用一半幅度，两次都站住了。

1. 在[首入口分组表](../../records/reports/roll-stance-amplitude/summary.csv)找candidate-a和candidate-b。ready都是883。这个数只表示可以开始下一段指令。
2. 到[逐例表](../../records/reports/roll-stance-amplitude/worlds.csv)筛选同一个world，比较这两行的ready。两次都是1的有875例，只有甲通过的有8例，只有乙通过的也有8例。两遍总数完全一样，实际有16例换了结果。
3. 在VS Code打开XGO-Duck目录，进入终端运行下面的命令。只读取已下载的表格和视频。核对首入口candidate的both为875、different为16。再找第二入口selected-repeat，对应为869和21。最后应显示PASS。

```powershell
python scripts/validation/recount_roll_stance_amplitude.py
```

自己试一次。在[第二入口分组表](../../records/reports/roll-stance-amplitude/selected-repeat/summary.csv)用879和880各减去869，再相加，检查能否得到21。想知道哪只脚先离开地面，打开[逐拍读数](../../records/reports/roll-stance-amplitude/response.csv)，筛选world为628，逐行看left与right，1表示该拍末接触。

### 为什么第650步不适合每只小鸭

打开[落地慢放](../../records/reports/roll-stance-event/landing.mp4)，先跳到最后一段196号。上排是原控制两遍。左下每个场景只在第650步检查一次。右下从第650步开始连续检查，符合条件才调整髋关节。

1. 看第650步左下角。196号还向后仰，只有左脚接地。查[固定时刻组的触发记录](../../records/reports/roll-angle-reserve/detail.csv)，搜`candidate-a,196,`。changed为0，说明它根本没收到调整。
2. 看第654步。右下角的196号已满足双脚接地和姿态条件。查[接地触发组](../../records/reports/roll-stance-event/detail.csv)，同一编号的onset是654，changed是1。把“改了参数”和“这只小鸭真的收到了修改”分开看。
3. 看第708步左下角。仿真保护已触发，这一遍没有最终成绩。[分组表](../../records/reports/roll-angle-reserve/summary.csv)中的空格表示未测。右下角是另一遍仿真，不能拿来填空。
4. 在XGO-Duck目录运行下方命令。预期看到原控制70例次未获准接续，其中67例次第650步已有双脚接触。再看新候选，两遍196号的ready都为1。最后的PASS表示记录和视频摘要相符，全组是否达标还要读[分组判定](../../records/reports/roll-stance-event/README.md)。

```powershell
python scripts/validation/recount_roll_stance_event.py
```

### 有目标角，为什么头没跟着转

[头部执行器响应图](../../records/reports/roll-pitch-response/response.png)的横轴有两种单位。上图按控制步读，下图按毫秒读。第600步结束计为0ms，第624步开始就是(624−601)×20=460ms。

打开[电机记录](../../records/reports/roll-pitch-response/examples.csv)，用Ctrl+F找`649,624,460`。先看`smooth`和`smooth_offset`，目标确实变了。再看`voltage`和`voltage_offset`，两列完全相同。最后看`torque`和`torque_offset`，力矩也相同。原因是原控制已经用到了当时的电压上限。再找`649,629,568`，这一次电压和力矩都变了。

现在回到[延后触发对照](../../records/reports/roll-pitch-window/README.md)。先看实际角速度，再看两遍准入。一次控制能改变电机输出，最终动作仍需分别验收。

### 电脑上换模型时先看哪两列

打开[模型加载与恢复记录](../../records/reports/offline-slot-rehearsal/comparison.csv)，找到`trained-solved-load-roll`。先看`rollback`确认临时副本恢复，再看`home_deg`了解两套默认角的最大偏差。到[滚翻请求对照](../../records/reports/offline-slot-rehearsal/roll.csv)找编号196、状态665，右踝目标约为−2.25°和−12.61°。二者相差10.36°。这是电脑程序发出的请求值。按[换模演练](../../records/reports/offline-slot-rehearsal/README.md)继续核对输入、滤波和限位。

## 77号练习：同样的指令，为什么转速不同

用时约5分钟。只读已有记录，无需启动训练或连接机器人。打开[四画面慢放](../../records/reports/roll-solver-77/solver.mp4)。上排是原控制甲、乙，下排是把接触行按固定次序排列后的两遍。先看上排。

![第627步接触](../../records/reports/roll-solver-77/step-627.png)

**第一步，找谁先变。** 在VS Code打开XGO-Duck文件夹，选“终端→新建终端”，使用PowerShell。如果已经有终端，直接复用。复制下面的命令。

~~~powershell
$dir = 'records/reports/roll-solver-77'
Import-Csv "$dir/differences.csv" |
    Where-Object { [int]$_.ms -in 1,9,20,21,29,41 } |
    Format-Table group,ms,target,ctrl,qfrc_constraint,max_omega
~~~

每一行都是同组两遍的绝对差，0表示相同。target是关节目标，ctrl是实际电机输入，qfrc_constraint是接触等约束产生的广义力差，max_omega是躯干三个方向中最大的角速度差。像3.73E-09这样的数字很小，仍然大于0。

- 看original。第1ms，前两项都是0，后两项已经不同。关节目标到第21ms才出现差异。
- 看candidate。前20ms四列都是0，第21ms后两项才出现差异。排序让77号多保持了一个控制步的一致性。还要再看其他场景。

**第二步，计算哪一段转角没有计分。** 在同一终端执行下面的命令。

~~~powershell
Import-Csv records/reports/roll-solver-77/controls.csv |
    Where-Object { $_.arm -like 'original-*' -and [int]$_.k -in 626,627,628 } |
    Format-Table arm,k,ground,head,angle,weighted
~~~

看original-a的第626、627步。angle从178.36°增加到184.94°，实际转了6.58°。ground为0说明第627步末机器人没有接地，所以weighted仍为172.27°。再看original-b，试着找出它在哪一步也出现了这种情况。答案是第628步。

**第三步，决定能不能采用。** 打开[分组表](../../records/reports/roll-solver-77/summary.csv)。candidate-a的forward只有120，要求至少122。candidate-b的准入列为空，因为196号触发了保护。空白表示没有测到，不能填0。运行下面的命令核对归档。

~~~powershell
python -I scripts/validation/recount_roll_solver_77.py
~~~

末行的PASS表示归档复算通过，gate False表示本轮改动没有达到采用条件。[完整分析与曲线](../../records/reports/roll-solver-77/README.md) · [196号保护前的关键帧](../../records/reports/roll-solver-77/guard-196.png)

## 196号练习：先找回转，再检查脚有没有卸力

打开[第650至700步同步慢放](../../records/reports/roll-landing-196/landing.mp4)，暂停在第667步。上排左、中是两遍原控制，右侧是同组成功的861号。下排左侧保留上次中断轨迹，中、右是本次右踝限幅。左下角在第671至699步留空，因为当时没有保存这些帧。

![第667步落地](../../records/reports/roll-landing-196/step-667.png)

**练习一。** 先读上次中断记录。在VS Code打开XGO-Duck目录，在PowerShell终端执行下面三行。

~~~powershell
$old = Import-Csv records/reports/roll-landing-196/archived.csv
$case = $old | Where-Object { $_.arm -eq 'candidate-b' -and [int]$_.k -ge 662 }
$case | Format-Table k,left,right,pitch_rate,omega,head_mm
~~~

- 从上往下看pitch_rate。俯仰角速度在第663步从正值变成负值，意味着开始往回转。omega是三轴合成角速度，始终为非负值。第667至670步连续超过原站稳要求的1rad/s。
- 同时看left和right。这两列的1只表示拍末接触。到第670步两列仍是1，头部高度head_mm还在升高。第700步右脚已经离地，头部触地。中间的空白无法精确定位卸载时刻。
- 再打开[本次补录](../../records/reports/roll-landing-196/series.csv)。用history筛选旧设置重放，candidate-b在这份表里指本次右踝限幅乙。两份表来自不同阶段。看196号第667步，history的left_bw约0.541，right_bw约0.424，分别表示前20ms内左、右脚平均法向力相当于整机重量的54.1%和42.4%。重放能补充观察，无法替代上次未保存的原始记录。

**练习二。** 检查77号两次结果不同的原因。试着先回答，改动从第660步才生效，第659步时两遍的有效转角是否已经达到330°？

~~~powershell
Import-Csv records/reports/roll-landing-196/before.csv |
    Where-Object { $_.group -eq 'candidate' -and $_.world -eq '77' } |
    Format-List world,changed,missing_a,missing_b,peak_a,peak_b
~~~

changed为0，表示两遍都没触发限幅。甲的有效转角峰值约343.79°，乙约328.53°。对照missing_a和missing_b可以看到未接地的步号不同。到第659步，差异已经存在。

打开[77号逐拍对照](../../records/reports/roll-landing-196/early-77.csv)，找到第646步。先用angle_a减去angle_b，两遍机身实际转过的角度只差约0.22°。再用weighted_a减去weighted_b，计入验收的角度却相差15.69°。回到第642步看ground_contact_b，这一格是0。对比上一行，乙的angle_b增加了，weighted_b却没变。这样就能看懂接地怎样影响计分。

运行`python scripts/validation/recount_roll_landing_196.py`即可批量复算，无需显卡或机器人。预期末行是`gate False PASS 510 force windows 213 frames`，表示候选没有达到重复性要求，复算文件与视频核对通过。[实验报告及结论](../../records/reports/roll-landing-196/README.md)

## 用第624步看懂接地和受力的区别

先看[滚翻同步慢放](../../records/reports/roll-contact-775/slow-motion.mp4)，暂停在第624步。上排两个775号使用原控制，下排左侧是相近的成功例62号，中间和右侧是775号的两遍候选。只有候选的头部俯仰目标降低了0.002rad，约0.11°。

![第624步接地对照](../../records/reports/roll-contact-775/frame-624.png)

**先猜一次。** 前20次力的采样都有载荷，是不是意味着第624步末一定接地？在VS Code中打开XGO-Duck目录，选择“终端→新建终端”，使用PowerShell粘贴下方命令。只读公开表格，无需机器人或仿真环境。

~~~powershell
$rows = Import-Csv records/reports/roll-contact-775/events.csv
$rows | Where-Object { $_.world -eq '775' -and $_.k -eq '624' } |
    Format-Table arm,ground,load_ms,before,next_load,delay,lost
~~~

1. 找到original-a。load_ms为20，表示这20个1ms求解区间都有明显载荷。ground却为0，表示这一拍结束时已经分开。before约为0.751，即前一段的法向力约为整机重量的75.1%。next_load为0，下一段求解开始时没有载荷，delay为1，表示1ms后恢复。
2. 看candidate-a。前20次受力计数为19，但在第624步末已重新接地。lost约为0°，而原控制甲这一拍少计约6.68°。关键是短暂卸载发生在什么时候。
3. 再看candidate-b，第624步仍少计约6.68°。把命令里的624改成636，观察四行delay是否都为3。一次改善还需要重复复核。

继续运行`python scripts/validation/recount_roll_contact_775.py`。看到`gate False`表示候选没有达到验收条件，末行`PASS 3584 world records 372 contact rows 215 frames`表示复算所用记录和视频通过核验。答案和下一步见[775号滚翻接地复验](../../records/reports/roll-contact-775/README.md)。196号触发保护后第二遍停止，因此[汇总表](../../records/reports/roll-contact-775/summary.csv)中该遍的准入数留空。

## 先看起步，再看持续速度

![三方向逐秒速度](../../records/reports/walk-speed-tracking/phases.png)

打开[速度分段表](../../records/reports/walk-speed-tracking/phases.csv)，找第一遍前进这一行，标记为`selected-first,forward`。先猜一猜，如果把第1秒就调到目标速度，20秒少走的距离能补回多少？

1. 目标0.15m/s。第1秒平均0.0887m/s，少走约6.1cm。
2. 第2至4秒均速约0.1605m/s，三秒反而多走约3.2cm。第5秒发生调速，单看这一秒容易误判。
3. 第6至20秒均速约0.1241m/s。每秒只差约2.6cm，乘15秒就少走约38.9cm。对照表中的s6_20_gap_m和gap_m，算出约89%的净缺口来自这15秒。
4. 自己换成右平移试一次。方向已转成正值。第一秒少走约5.5cm，最后15秒合计少走约12.2cm。比较每秒偏差时要先除以这段的秒数。

[检查原始数据和修改理由](../../records/reports/walk-speed-tracking/README.md)。这里分析的是机身前后和左右方向的速度。看曲线时，虚线是指令，蓝圈和橙叉来自两次开发试验。浅色区是第5秒，只有前进在这一秒调整了内部指令。

### 为什么前进速度对了，801号仍然失分

![801号直行与偏航](../../records/reports/walk-speed-tracking/yaw-801.png)

先看下图最右端。紫线代表0.135，绿线代表0.140。虚线为判据上限，图中的中间点只显示截至当时的累计均值。801号在0.135时的最终均值为0.18523rad/s，恢复通过。

在[801号分段读数](../../records/reports/walk-speed-tracking/yaw-801.csv)中查找`forward-014`。这是前进终值0.140的试验。找到from_s为0、to_s为20的行，mean_abs_yaw表示每一拍先取偏航角速度的绝对值，再对1000拍求平均。它衡量直行时机身左右转动的程度。

- 这次801号前进均速约0.1462m/s，接近0.15m/s。平均绝对偏航却为0.201286rad/s，高于0.20rad/s。保留小数再判断，先四舍五入会漏掉这次超限。
- 同行mean_signed_yaw只有约0.0486rad/s。向左和向右转动可以互相抵消，原判据逐拍取绝对值，两边的摆动都会计入。
- 在[逐拍表](../../records/reports/walk-speed-tracking/yaw-801-trace.csv)里筛选同一组，自己把yaw列取绝对值再求平均。也可在XGO-Duck目录的PowerShell执行下面三行。预期显示约0.201286。只有第0至20秒这一整段用来决定本项是否通过。

~~~powershell
$trace = Import-Csv records/reports/walk-speed-tracking/yaw-801-trace.csv
$trial = $trace | Where-Object arm -eq 'forward-014'
($trial | ForEach-Object { [math]::Abs([double]$_.yaw) } | Measure-Object -Average).Average
~~~

### 自己检验调速后有没有走得更准

先看[三方向同步回放](../../records/reports/walk-speed-tracking/comparison.mp4)。暂停在画面时钟的第4秒，上下排都在执行相同的外部指令。左列前进组从这一刻开始调整输入，中、右列平移组从起步就改了幅值。上下比较同一列，横着看是不同的场景。

1. 打开[逐组对照](../../records/reports/walk-speed-tracking/matched.csv)，搜索`selected-repeat,original-a,forward`和`selected-repeat,forward-0135,forward`。两行的entered和complete都是125，表示同一批进入前进的场景都通过了。
2. 找到steady_mae。它把最后15秒里每一秒的速度误差都取正再平均。原来约0.02584m/s，改后约0.00530m/s。用两者的差除以原值，误差减少约79.5%。把yaw_error一起读出来，你会发现机身左右偏转反而变大。
3. 换成`strafe-left`和`lateral-028`试一次。左平移目标是0.08m/s，稳态均速从0.06360升到0.07152m/s。再看右平移，第一秒仍然只到约0.027m/s。起步还有改善空间。

从XGO-Duck目录执行以下命令，只用Python标准库。

~~~powershell
python scripts/validation/recount_walk_speed_tracking.py
~~~

末行应为`PASS 84 groups 36 speed panels 287 frames`。其中`paired True`说明同一起点比较时误差减小、通过人数保持。这里的`full gates False`提醒你，入口一只有121例右平移能开始，原要求至少122例。再从跌倒释放开始验收，首遍通过870例。复遍在22.5秒停止，左转组仅121例获准进入末段。下面的例子演示如何找到调速前已经出现的差异。

### 右平移少了6例，先查哪一段

打开[完整路线分组表](../../records/reports/walk-speed-route/admission.csv)，找到`trial,selected-first,strafe-right`。首遍给右平移分了128例，128例都开始滚翻，只有122例获准右平移。少掉的6例在after_ids列。这时左、右平移的输入都还没有发出。

![775号滚翻对照](../../records/reports/walk-speed-route/landing-775.png)

以775号为例，分别打开[原路线](../../records/reports/walk-speed-route/775-original.csv)和[本轮路线](../../records/reports/walk-speed-route/775-trial.csv)。先读下图第624至646步的柱子，再看上图第657步的两个点。图中每一步为20ms。

1. 查第630步。ground表示这一拍是否检测到接地。值为0时，哪怕机身在向前翻，本拍增加的角度也不计入有效进度。后翻则会扣除角度。
2. 查第657步。两次实际都转了约365°。本轮有约35.42°发生在未接地的采样点上，原来约21.06°。这一例的侧倾折减为0。原路线累计计入344.327°，本轮只有329.911°。
3. 规定要先达到330°，之后还要连续站稳100拍。对照两份表的credited和hold列。本轮还没开始累计站稳拍数。按整数显示会把329.911°看成330°，判断时请保留原始精度。

自己用PowerShell查出本轮计入角度最大的那一行。

~~~powershell
$rows = Import-Csv records/reports/walk-speed-route/775-trial.csv
$rows | Sort-Object { [double]$_.weighted_deg } -Descending | Select-Object -First 1 control, angle_deg, weighted_deg, hold
~~~

预期显示第657步，weighted_deg约为329.911，hold为0。两次完整运行的场景编号相同，接触轨迹已经有差异。要判断调速造成的变化，回到上节的同一快照比较。[完整路线成绩和录像](../../records/reports/walk-speed-route/README.md)

## 先用5分钟看懂上次独立验收

打开[42.5秒录像](../../records/reports/standing-transfer-independent/route.mp4)，拖到22.5秒。画面里是左转组的0号场景。其他场景按各自指令行动。在[成绩表](../../records/reports/standing-transfer-independent/commands.csv)中横着读一行，assigned是分到这组的场景数，roll_entry是进入滚翻的数量，admitted是获准执行末段指令的数量，complete是完成整条路线的数量。

**动手算一次。** 找到forward这一行。128例都进入滚翻，124例获得末段准入，最后124例完成。少的4例在哪一段？再把七行相加，应依次得到896、888、869、869。整段完成率用869除以896，约为97%。再看前进的speed列，指令0.15m/s，实际均速约0.128m/s。能走完与走得准可以分别打分。

在VS Code里打开XGO-Duck文件夹，选择“终端→新建终端”，运行下方命令。只需Python标准库，既能检查逐组成绩，也能核对录像文件。末行看到`complete 869 passed True`即复查成功。[查看对照图、答案和模型检查](../../records/reports/standing-transfer-independent/README.md)

~~~powershell
python scripts/validation/recount_standing_transfer_independent.py
~~~

## 自己看懂一次起身对照

打开[三组同拍慢放](../../records/reports/getup-measured-path-integral/matched-feedback.mp4)。同一行是同一个训练场景，前两列重复原控制，右列启用腿部关节误差补偿。先看同一行的头部何时抬起，再查看画面下方的Head、L、R。它们分别表示头、左脚和右脚受到的地面支撑力，1.00代表整机体重。

在[逐拍数据](../../records/reports/getup-measured-path-integral/control-signals.csv)筛选seed等于1262，对比第369拍和第550拍。看看哪组的头部载荷最终降为零。拍内平均值适合画曲线；要复算连续站稳多久，请按[复查步骤](../../records/reports/getup-measured-path-integral/README.md)读取每4毫秒的记录。也可复查[单独减小第一拍指令跳变的效果](../../records/reports/getup-measured-entry-continuity/README.md)。

练习区分“信号看起来有差异”和“真的换了动作”：在[头部载荷交接](../../records/reports/getup-settled-head-load/README.md)里查428的第369拍与第372拍，确认关节指令是否改变。

用[一张逐场表和一张指令表](../../records/reports/getup-measured-fork-paths/README.md)判断404和428能否都算作新恢复。然后在[两个新场景](../../records/reports/getup-portable-unseen-entry/README.md)中自己用数组运算核对支撑时间。

### 自己判断223为什么不能直接归功于髋偏航修改

在VS Code中打开XGO-Duck目录，用PowerShell运行下面两行。同一个场景号会出现两行，分别对应两遍原控制。

    $timing = Import-Csv 'records/reports/getup-standing-yaw-hold/restore-and-yaw-timing.csv'
    $timing | Where-Object world -eq '223' | Format-Table original,first_head_flag_difference,first_candidate_change,first_original_entry,first_candidate_entry

两行的关键数字都是367、373、393、373。头部接触先在第367拍出现差异，修改的关节目标到第373拍才开始发送。两遍原控制直到第393拍才交给站立策略。由此可以同时记下两个结论：本轮候选确实多通过了223；它提前交接的原因还需单独对照。[223的逐拍记录和同步慢放](../../records/reports/getup-standing-yaw-hold/README.md)

### 从25条轨迹自己算站稳比例

打开[入口覆盖表与慢放](../../records/reports/getup-portable-entry-bank/README.md)。先看已复验的分母：两个种子分别是10和15。再筛选slow_support_ms大于等于500，共7例；改成大于等于3000，共3例。回到仰卧场景47与109，分别查longest_slow_ms和slow_support_ms，区分中途短暂站稳和一直站到结束。两列报告的数字都可以从发布的物理步数据独立重算。

## 前进组在滚翻后还差几例

开发种子1257第一遍在前进指令入口达到119/128，门槛为122/128。未进入滚翻4例，已进入滚翻但未获准前进5例，合计9例。第二遍因观察器心跳超时停在第200拍。固定8例的站立交接继续单独复验。打开[逐组数据和录像](../../records/reports/measured-rise-live-planning-route/README.md)，可复算该门槛的3例缺口。

## 起身首拍交接和滚翻首拍观测

起身候选在896例中通过893例，固定8例通过6例，共同新增0例。四姿态双口径保持，本轮保留原权重。[按场景复查](../../records/reports/getup-first-supported-handoff/README.md)

滚翻实例从场景94的第60毫秒开始读图：左脚接触点由2变为0，机身继续转动，支撑转角曲线出现平台。再看两遍历史释放同一拍的左脚接触点。基于重力观测的单项离线重放，下一组物理对照只修改首拍重力输入的取样方式。[图与复查步骤](../../records/reports/measured-rise-live-planning-route/README.md)

### 用两张表复算场景94

在VS Code打开下载的XGO-Duck目录，选择“终端→新建终端”。在当前目录执行下面一行即可复查，Python只读取工程内的两张CSV表。

```powershell
python scripts/validation/check_roll_case94_example.py
```

前3行分别对应本次和历史两遍；观察40到60毫秒的左脚接触点数以及这段时间增加的支撑转角。预期本次由2点变成0点，增加0.00°；历史两遍由3点变成2点，各增加约6.35°。末行应显示前进组119/128，差3例。[复算脚本](../../scripts/validation/check_roll_case94_example.py)·[逐拍数据](../../records/reports/measured-rise-live-planning-route/scene94-contact.csv)

## 同一滚翻入口的三组复验

首拍重力取三拍均值后，滚翻落地871/896，原控制两遍为866/896和868/896。站立和左平移各121/128，距离准入标准各差1例。录像中的场景94三组均成功。按场景编号对照，还可看到候选中有15例在原控制两遍均成功、本次未成功。[三组录像、逐场配对和指令结果](../../records/reports/roll-entry-gravity-comparison/README.md)

## 看懂请求指令与实测关节角

场景47的左髋目标改了−0.04弧度，20毫秒后实测角度相对原控制只差−0.000016弧度。场景174请求3次，但当拍可用的目标变化额度已经用完，实际新增指令为0。先看指令表，再看带时间的头脚载荷慢放，可以区分电机尚未跟上与命令尚未送达。[训练种子的四场景复查](../../records/reports/getup-front-edge-hip-training/README.md)

## 为什么提前触发仍可能在同一拍动作

场景47的候选在第398拍首次发出修正，原控制到406拍才发出；三组真正给左髋的额外目标却都出现在406拍。在逐拍表中比较请求和实际增量，再看同一拍膝关节是否仍有额度。[复查数据与同步慢放](../../records/reports/getup-front-edge-horizon-training/README.md)

## 从一帧看动作是否真正解决了问题

场景47中，髋限幅后由同侧膝关节接手。80毫秒时前缘缺口从6.5毫米减到5.0毫米；到160毫秒，两组又都超过25毫米。观察膝角后，还要跟到头部接手与终点持稳，才能判断是否恢复。[六个入口、原始指令和慢放](../../records/reports/getup-knee-capacity-training/README.md)

## 自己判断一次起身改动是否有效

先打开[颈部限速试验](../../records/reports/getup-supported-neck-slew-training/README.md)。从场景47入手，视频、指令表和终点评分分别回答三个问题。

1. **改动发出去了吗？** 看场景47的第385拍。候选确实改变了颈部下发目标。在它之前，两遍原控制和候选的425个物理步完全对齐。换到场景133，先检查改动前的读数是否一致，再比较动作后的差异。
2. **机器人动了吗？** 对齐改动时刻看40毫秒后，场景47的候选颈角比原控制少约0.0024弧度，质心前向速度也略低。可暂停三格慢放，对照同一毫秒的脚与头部载荷。
3. **动作解决问题了吗？** 查终点是否连续持稳至少500毫秒。47的三组均为0毫秒。再看406，虽然候选站稳，但没有任何一拍改变颈部指令，两遍原控制的结局也不同。按场景核实后才能给改动记一次恢复。

|想自己练习的读数|打开的例子|
|---|---|
|原始目标、混合目标、实际下发分别是多少|[站立接手第一拍的逐列说明](../../records/reports/getup-native-stand-transfer/README.md)|
|仅改变上一拍动作后，哪个部位先重新承重|[场景406的三路载荷和慢放](../../records/reports/getup-stand-history-training/README.md)|
|双脚多撑了112毫秒，最后能否站稳|[场景47延后交接的完整回合](../../records/reports/getup-stand-forward-speed-training/README.md)|
|脚向前挪了，怎样确认它真的接住身体|[场景133右脚的离地、落地与头部承重顺序](../../records/reports/getup-capture-step-training/README.md)|
|怎样分清两份官方权重，怎样看脚尖是否接住质心|[600帧权重对照和落地后28毫秒](../../records/reports/getup-official-capture-step/README.md)|

### 自己检查套机权重的第一步

在VS Code打开XGO-Duck文件夹，在PowerShell运行下面的命令。每行对应一只脚；空白表示在这段记录里没有观察到该事件。先读原控制A，再对照原控制B和套机候选。

```powershell
Import-Csv records/reports/getup-runtime-capture-step/foot-events.csv | Where-Object world -eq '133' | Format-Table role,foot,lift_ms,land_ms,head_ms
```

在候选的右脚行可以找到296、564、356。按时间排成“抬右脚→头部受力→右脚着地”，再对着慢放找这三个动作。最后看结尾持稳时间，判断这步是否救回了机器人。[慢放、曲线与六例结果](../../records/reports/getup-runtime-capture-step/README.md)

### 自己量出“落脚晚了多少”

打开133的[三列同步慢放](../../records/reports/getup-moving-edge-capture/first-standing-forks.mp4)。从第二行右侧找到左脚抬起，再找到头部载荷从零开始持续上升的时刻。在XGO-Duck目录的VS Code终端运行：

```powershell
Import-Csv records/reports/getup-moving-edge-capture/foot-events.csv |
    Where-Object { $_.world -eq '133' -and $_.role -eq 'moving-front-preview' -and $_.foot -eq 'left' } |
    Format-Table lift_ms,head_ms,land_ms,landing_forward_mm
```

这一行应读到336、380、564和约62.75。564减380得到184ms，说明左脚确实向前落下，头部却已先撑地。再看原控制列，三列横轴均从同一快照算起，可以直接比较。[六例结果与质心曲线](../../records/reports/getup-moving-edge-capture/README.md)

### 自己判断“把脚提前放下”能否接住身体

打开[零速对照的同步慢放](../../records/reports/getup-walk-zero-request/first-standing-forks.mp4)，找到第二行右列的左脚离地。用以下命令检查场景133当时的脚底位置。

```powershell
Import-Csv records/reports/getup-walk-zero-request/swing-touch-reach.csv |
    Where-Object { $_.world -eq '133' -and $_.role -eq 'zero-speed-walk' -and $_.foot -eq 'left' } |
    Sort-Object { [double]$_.vertical_touch_margin_mm } -Descending |
    Select-Object -First 1 ms,sole_gap_mm,vertical_touch_margin_mm
```

预期读到400ms、离地约2.34mm、余量约−1.47mm。最后一列比较的是假设竖直落脚时脚底最靠前的触地点与质心；负数表示触地点仍在质心后面。再读[六例结尾成绩和原轨迹复查](../../records/reports/getup-walk-zero-request/README.md)，区分脚在哪里、何时承重和最终是否站稳。

### 用脚底压力复查一次向前失稳

打开[双脚压力曲线](../../records/reports/getup-loaded-contact-motion/pressure-margin.png)，先看左上角133第一遍。横线0表示质心，黑线是双脚合成压力中心；黑线低于0表示重量压在质心后方。竖虚线表示质心持续越过脚底几何前缘的起点。

```powershell
Import-Csv records/reports/getup-loaded-contact-motion/crossing-summary.csv |
    Where-Object world -eq '133' |
    Format-Table role,first_mesh_cross_ms,pressure_at_cross_mm
```

第一遍应读到408ms和−8.26mm，第二遍是380ms和−8.02mm。两遍时刻不同，但越界时实际压力都在质心后约8mm。可以在[同步慢放与复查说明](../../records/reports/getup-loaded-contact-motion/README.md)对照相应帧。

### 看懂“前脚承担了61.3%”

在XGO-Duck文件夹的VS Code终端运行：

```powershell
Import-Csv records/reports/getup-pressure-share/front-impulse-windows.csv |
    Where-Object { $_.world -eq '133' -and $_.window_ms -eq '100' } |
    Format-Table role,foot,front_impulse_fraction
```

两遍原控制各约0.477，候选约0.613。这里把100ms里左脚每帧的竖向力累加，再除以同期两脚力的总和。打开[移载慢放和六例评分](../../records/reports/getup-pressure-share/README.md)，检查同一例的结尾持稳时间。练习读脚底几何时，用[176与677站立前的支撑图](../../records/reports/getup-first-supported-handoff/prestand-footprint.png)对比外接长方形、真实几何轮廓和预测位置。

### 比较两个方向的速度

打开[两轴移载对照](../../records/reports/getup-pressure-planar/README.md)的曲线，读第二行133。左图看前脚承重，中图看前向速度，右图看侧向速度。三列的时间零点相同。在PowerShell里可以直接定位同一时刻：

```powershell
Import-Csv records/reports/getup-pressure-planar/pressure-and-body.csv |
    Where-Object { $_.world -eq '133' -and $_.ms -eq '120' } |
    Format-Table role,forward_speed,lateral_speed
```

先比侧向速度的绝对值，再比前向速度。候选侧向约0.005m/s，接近零，前向却增到约0.026m/s。两个方向都读完，再查结尾连续持稳时间。

### 下载权重后先试一次推理

用CPU核对文件并让模型计算一帧，然后在VS Code里查看14个关节的输出形状和对应保存点的优化器状态。[操作示例及逐文件结果](../../records/reports/delivery-file-check/README.md)

### 双脚着地后的转速检查

有24个控制包通过执行器目标回读，固定8例共同新增0例。本阶段保留现有权重，继续分析首次失稳时刻。[逐例复查、曲线和慢放](../../records/reports/getup-pitch-hold-development/README.md)

第383拍，677两次原控制恰好落在15°交接门槛的两侧，交接相差180毫秒。176在首包修正前已出现俯仰方向差异。[自己核对时间、载荷和关节指令](../../records/reports/getup-pitch-hold-development/handoff-clock.md)

想知道导出后动作是否变了，可以把同一帧输入同时送给训练保存点和ONNX，逐关节比较。[用64条真实观测核对8对模型](../../records/reports/delivery-file-check/README.md#导出前后的动作相同吗)

同一快照下，俯仰修正令176的总转速略降、404的总转速略升。执行器回读确认24个修正包，固定8例共同新增1例。四姿态限时覆盖门槛达到，与原路线和两遍原控制相比，各姿态通过数均保持。[对照慢放与读数步骤](../../records/reports/getup-first-pitch-packet/README.md)

站立接管末端倾角复验完成。共延后0个控制包，0个场景的目标发生可回读的改变。固定8例共同新增0例。请求姿态与实际落地姿态的限时通过率均达到95%。各姿态限时通过数保持。[观察接管时刻与动作结果](../../records/reports/getup-blend-end-tilt/README.md)

零基础练习：只安装Python也可以从GitHub发布的3,584行评分独立复算一次续训判定。[下载后复查站立接管评分](../../records/reports/getup-blend-end-tilt/README.md#刚下载工程怎样验算)


### 前滚翻后回倒的同场景复查

|想弄清的问题|动手复查|
|---|---|
|画面转过一圈，为什么没有进入站立？|在[三栏录像和评分](../../records/reports/live-first-support-full-route/README.md)中，把几何转角与按支撑条件计入的角度放在一起看。|
|换一个电机指令能否让右脚多撑一会儿？|用[首拍偏航练习](../../records/reports/live-first-support-full-route/README.md#同一入口只换头部偏航右脚会多撑多久)数出右脚载荷最后超过体重1%的毫秒。|
|单场景仿真可以拿来判断修改效果吗？|在[成功入口重建练习](../../records/reports/live-first-support-full-route/README.md#怎样判断入口重建能否代表原来的成功动作)中核对第615步的脚底高度。|

### 从完整滚翻快照复查回倒

打开[完整快照复验](../../records/reports/recorded-entry-native-return/README.md)，对照第615步接触与第709步转角。分别写下历史录像里的现象，以及本次两遍原控制是否重现该现象。


磁盘恢复练习：两条轨迹在第615步都是右脚离地、头部接触，到第709步却分别为274.53°和358.04°。用四行筛选结果复核这个差别。[双画面录像和PowerShell复查](../../records/reports/online-route-with-entry-snapshots/README.md)


### 左转组为什么在指令发出前失分

两遍正式评估分别有120/128、121/128例获准左转。用第404号的一遍站稳和一遍失稳观察交接，再按阶段复算缺口。[三栏慢放、速度曲线与PowerShell练习](../../records/reports/online-route-with-entry-receipts/README.md)

复查双脚剪切力预测时，先筛选20ms，再比较同一行的两列误差。[用223号练习读取预测误差](../../records/reports/getup-standing-yaw-wrench/README.md#双脚相对速度能提前一拍预测剪切力吗)。

**怎样读提前量。**[用223号比较力矩和转速的符号](../../records/reports/getup-standing-yaw-wrench/README.md#力矩先出现能预测转向吗)。在两列步号旁写下各自方向，再用步号差乘以20ms。最后换成一个成功站稳的场景，用同样的方法检查一次。

[跟着223号读一次角动量收支](../../records/reports/getup-standing-yaw-wrench/README.md#第369步之后究竟是谁带着机身转)。先在表里加总两只脚的角冲量，再加总躯干、头颈和双腿的角动量变化。两次求和可用来核对地面怎样改变整机运动。

[用176号和404号练习判断双脚在推动还是制动](../../records/reports/getup-standing-yaw-wrench/README.md#换向后两只脚什么时候又一起推动机身)。下拉到第398步，先把速度方向对齐，再检查左右脚角冲量的符号。控制器最早能在下一步使用这一行数据。
