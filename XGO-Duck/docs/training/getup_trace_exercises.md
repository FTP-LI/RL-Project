# 起身轨迹进阶练习

## 先花五分钟看一次对照

1. 打开[释放首步的关键慢放](../../records/reports/getup-release-turn/support-at-release.mp4)。每行比较一对机器人，最右列是成功例。先只看下排：344在34ms时哪只脚踩地？暂停读画面下方的三个数。两脚均为零，头部承担了地面对它的一部分推力。
2. 跳到230ms附近。此时头部和左脚都有读数。机器人离直立还有多远看**倾角**，倾角越小，机身越直。要判断机器人是正在转正还是继续往外倒，需要比较连续两帧。
3. 打开[本次评分表](../../records/reports/getup-release-turn/README.md)。两遍“原控制”都按原样运行，“候选”只改一个目标。那次固定8例中有7例收到改动，最终新增站稳0例。指令送到了、关节动了、机器人站稳了，是三件需要分别验证的事。

## 用一分钟读懂力矩

把尺子的一端轻轻按在桌面，用手指从近处和远处推它。力的方向和大小相同，推的位置不同，尺子转动的效果也不同。对机器人，计算时选它的**整机质心**为参照。每个接触点相对质心的位置叫力臂，力臂与接触力的叉积给出该力对整机的力矩。多个接触点的贡献要逐点相加。

读本阶段的图只需记住三点：载荷告诉你哪里在受力；力矩的正负告诉你接触对转正方向的作用；躯干速度由连续两帧的倾角算出。机器人内部关节也会动，所以地面对整机的力矩与躯干速度需要分开看。[MuJoCo接触力说明](https://mujoco.readthedocs.io/en/stable/APIreference/APIfunctions.html#mj-contactforce)

## 跟着一帧查证据

打开[头部和左脚的接触慢放](../../records/reports/getup-support-moment/support-moment.mp4)。黄点是质心，橙点和青点是头部、左脚的受力中心。先看上排297与798，再看下排677与344。播放到140ms时问自己：两边的头都在推地，那么左脚产生的力矩是帮助转正，还是使机身继续外倒？屏幕对转正方向记为正，对向外方向记为负。

如果想核对数字，在XGO-Duck目录打开PowerShell，粘贴下面三行。它读取的是**补录第一遍原控制**，与正式对照视频可能有少量运行差异。数组中的第一个数属于297，第二个属于798。

```powershell
$t = Get-Content 'records/reports/getup-support-moment/probe-timeline.json' -Raw | ConvertFrom-Json
$frame = $t.'original-first'.'297' | Where-Object ms -eq 140
$frame | Select-Object ms, head_Nm, left_Nm, speed
```

核对答案：两只机器人的左脚力矩都为负，约为−0.385和−0.299N·m。要解释之前整段时间的差异，请看[阶段报告的累计角冲量表](../../records/reports/getup-support-moment/README.md)。单帧可以看方向；将每帧的力矩乘2ms再累加，才能看一段时间的作用。

**把读数和结果连起来。** 本轮将头俯仰目标调低后，297与677在指定时刻向外倒得更快。固定8例有7例收到修改，新增站稳0例。打开[逐姿态通过数](../../records/reports/getup-support-moment/README.md)，你会看到整组通过数提高与这8例仍未恢复可以同时发生。

## 自己复查释放时的支撑

在[关键动作慢放](../../records/reports/getup-release-turn/support-at-release.mp4)中，最右列是同姿态成功例，上排看297与798，下排看677与344。先停在34ms和40ms，读出头、左脚和右脚的载荷，再跳到230ms和240ms，看哪只脚开始共同承重。单位为倍体重。短片将两个时间窗分段并排播放，底部显示各帧的实际时刻。

在XGO-Duck目录打开VS Code终端，运行以下PowerShell命令。第一次读数来自改动前的配对轨迹，第二次比较来自第100步快照的两个原控制与候选。

```powershell
$d = 'records/reports/getup-release-turn'
$a = Get-Content "$d/alignment.json" -Raw | ConvertFrom-Json
$a.roles.'original-first'.'297'.events.early_10
$a.roles.'original-first'.'677'.events.sustained_10
$v = Get-Content "$d/verification.json" -Raw | ConvertFrom-Json
$v.series.'original-first'.'297'
$v.series.'original-repeat'.'297'
$v.series.'release-head-roll'.'297'
$v.rates.requested
$v.rates.actual
```

用20ms实测关节角检查指令是否转化为动作，用第122步倾角检查动作是否改善了转正，再看固定8例和双口径通过数。对照表和复查结论见[阶段报告](../../records/reports/getup-release-turn/README.md)。

以297和677为贯穿案例。以下练习依次完成；前四项使用已有文件，Windows和VS Code即可。学习产出可以是一页自己的实验笔记。


按[连续对照记录](../../records/training-current.md)查每次改动对应的评分和视频。看本轮慢放时，可先预测297右脚会不会多撑一帧，再打开核验文件，检查三路的`right_loss_ms`是否都等于94。最后比较第122步的倾角和之后的连续站稳时间，判断下一次应从哪个控制步保存快照。

## 分清“最先不同”和“为什么切换”

先播放[297与677的表面点慢放](../../records/reports/getup-head-edge/archive-transfer.mp4)，观察高差的正负号。A、B是固定在头部表面上的两个位置。用B的高度减A的高度，高差由正变负表示B降到A下面。对297，在88、90ms分别停一帧。对677，还要查这两个点是否靠近当时真正的最低点。

在VS Code中以XGO-Duck为当前文件夹，打开PowerShell。下面的命令连续回答三个问题：先变的是哪项读数、躯干和头颈各自能解释多少高差、改动以后机器人有没有真正站起来。

```powershell
$dir = 'records/reports/getup-head-edge'
$a = Get-Content "$dir/archive-edge.json" -Raw -Encoding utf8 | ConvertFrom-Json
$a.onset_ms.'297' | ConvertTo-Json -Depth 4
$a.roles.'contact-knee'.'297' | Where-Object { $_.ms -in 60,88,90 } |
    Format-Table ms,margin_mm,margin_only_root_mm,margin_only_joints_mm,rotation_mm_s
$v = Get-Content "$dir/verification.json" -Raw -Encoding utf8 | ConvertFrom-Json
$v.cases.'contact-knee'.'297'
$h = Get-Content "$dir/recovery-window.json" -Raw -Encoding utf8 | ConvertFrom-Json
$h.current.'contact-knee'.'297'
```

高差单位是mm，速度单位是mm/s。90ms时，“只回放躯干”的高差约+0.009mm，“只回放关节”约+1.864mm，完整姿态约−0.020mm。数据键`contact-knee`沿用工程原名；历史表里它指+0.16rad右膝组，本轮正式表里它指保持该右膝控制、额外改变一次头部俯仰的候选。最后用`longest_inside_tilt_s`对照起身要求的连续3s，避免把局部接触变化误认为整段恢复。[本轮三路慢放](../../records/reports/getup-head-edge/contact-trigger-slow.mp4) · [阶段报告](../../records/reports/getup-head-edge/README.md)

## 自己复查72–94ms的载荷转移

先看[上一轮两种幅度的关键慢放](../../records/reports/getup-late-knee/archive-transfer.mp4)。上排是297，下排是677，三列使用同一快照时钟。慢放在62–122ms间逐2ms取帧。暂停在88、90、92、94ms，依次读头、左脚、右脚的载荷，再读倾角和机身绕自身y轴的角速度（rad/s）。

在XGO-Duck根目录打开PowerShell，比较以下两份记录。第一份的候选为+0.16rad单脉冲，第二份的候选为先施加相同脉冲、80ms后再补一次。右脚载荷小于0.10倍体重时记为卸载。用同一判据读三列；再把编号改为677，注意它的首次卸载发生在这个晚段窗口之前。

```powershell
$dir = 'records/reports/getup-late-knee'
foreach ($file in 'archive-transfer.json','formal-transfer.json') {
    $data = Get-Content "$dir/$file" -Raw -Encoding utf8 | ConvertFrom-Json
    foreach ($group in 'original-first','original-repeat','contact-knee') {
        $data.roles.$group.'297'.rows |
            Where-Object { $_.ms -in 72,88,90,92,94 } |
            Select-Object @{n='file';e={$file}},@{n='group';e={$group}},ms,head,left,right,tilt,rotation_vz
    }
}
```

`rotation_vz`是机身转动对头部最近点竖直速度的贡献，单位mm/s，向上为正。上轮+0.16rad在88和90ms应分别读到约+16.7和−10.1。最后打开[同状态三路慢放](../../records/reports/getup-late-knee/contact-trigger-slow.mp4)及[本阶段报告](../../records/reports/getup-late-knee/README.md)，核对右载的数值变化是否真的推迟了越线，以及完整起身是否成功。

## 复查右膝指令为什么只产生很小的角度差

1. 在XGO-Duck工程根目录打开PowerShell。第一段读取上一轮297的十个2ms样本。`target`是策略目标角（rad），`torque`是该区间的执行器力矩（N·m），`velocity_end`是区间末的实测角速度（rad/s）。逐行看力矩何时改变符号、角速度何时改变符号。
2. 用十个角速度分别乘0.002再求和。候选相对第一遍原控制的积分差应约为+0.002841rad。把场景编号改为677，同样算一次，应约为+0.000097rad。
3. 切换到[本轮三路慢放](../../records/reports/getup-knee-amplitude/contact-trigger-slow.mp4)。每排同一场景，前两列+0.08rad，第三列+0.16rad。把视频停在0、4、20、94ms附近，分别核对目标、力矩响应、膝角和载荷阈值。再读第二段命令的结果，核对真实触发与整段起身。[阶段报告](../../records/reports/getup-knee-amplitude/README.md)

```powershell
$dir = 'records/reports/getup-knee-amplitude'
$old = Get-Content "$dir/previous-chain.json" -Raw -Encoding utf8 | ConvertFrom-Json
$c = $old.roles.'contact-knee'.'297'.rows | Select-Object -First 10
$b = $old.roles.'original-first'.'297'.rows | Select-Object -First 10
$c | Format-Table ms,target,torque,velocity_end,angle_end
0.002 * (($c | Measure-Object velocity_end -Sum).Sum - ($b | Measure-Object velocity_end -Sum).Sum)
```

```powershell
$new = Get-Content "$dir/analysis.json" -Raw -Encoding utf8 | ConvertFrom-Json
$new.case_doses.'297' | Format-List
$new.cases.'contact-knee'.'677' | Format-List
$new | Select-Object exposed,recovered,eligible
```

本轮自查值为297在+0.16rad下的20ms末角速度−0.193rad/s，头部首次承重72ms，右脚首次低于0.10BW为94ms；677的对应读数为+0.212rad/s、12ms、18ms。慢放中角度和角速度取画面时刻；力矩和载荷取随后2ms区间。20ms处已切换到下一条目标指令。力矩单位为N·m，角速度单位为rad/s。

## 练习：从头部接力前的快照复查右膝

1. 打开[三路接触触发慢放](../../records/reports/getup-contact-knee/contact-trigger-slow.mp4)。每排跟踪一个场景。暂停在0ms，读右膝指令前的头、左脚、右脚载荷，再看随后的20ms。若该排没有触发，字幕会给出共同快照时钟。
2. 在XGO-Duck目录内打开PowerShell，执行下面的命令。`lead_ms`是侦察轨迹中从快照到头部接力的间隔。`case_doses`记录控制器真正施加的偏移和此前三个2ms样本的载荷；数组内依次是头、左脚、右脚，数值1表示一倍体重。
3. 三路的`angle`分别给出对齐点和20ms后实际膝角。`right_loss_ms`是从对齐点开始，右脚首次低于0.10倍体重的时间。`entered`表示整段起身、站稳并进入后续动作。核对短时承重和整段起身两项结果，再查固定8例和各姿态分数。

```powershell
$dir = 'records/reports/getup-contact-knee'
$a = Get-Content "$dir/analysis.json" -Raw -Encoding utf8 | ConvertFrom-Json
$a.fork | Select-Object control,head_at_ms,lead_ms
$a.case_doses.'297' | Format-List
foreach ($r in 'original-first','original-repeat','contact-knee') {
    $a.cases.$r.'297' | Select-Object @{n='group';e={$r}},command,angle,right20,right_loss_ms,entered
}
$a.cases.'contact-knee'.'677'
$a | Select-Object exposed,recovered,eligible
```

自查时，297的两遍原控制应都在96ms首次失去右支撑，候选在94ms。再比较头部接力时刻24、24、36ms，就能看出推迟头部触地受力与延长右脚连续承重是两项不同的结果。

从[阶段报告](../../records/reports/getup-contact-knee/README.md)可找到冻结协议和快照位置。重新读取、评分和播放已有轨迹无需更新权重。

## 练习：左脚已经落地，究竟在等哪只脚

1. 打开[297与798左脚重新受力慢放](../../records/reports/getup-right-return/archive-right-return.mp4)，暂停在0ms。先读297，再读798。297左脚受力超过一倍体重，但右脚为零；798两只脚同时受力。视频每列的释放后时间可以不同，因为比较的是同一个动作事件。344没有该事件，读它时按屏幕上的释放后时间。
2. 在VS Code用“文件→打开文件夹”打开XGO-Duck，在该目录的PowerShell执行下面第一段。找到297右脚从0.88降至0.53、再降到0的三帧，检查头部和左脚分别何时开始分担。`height`是右足最低点间隙（mm），`vz`是其向上速度（mm/s），`baser`是其中由机身转动产生的分量。先看承重，再看足底是否离地。
3. 播放[第138步右膝指令慢放](../../records/reports/getup-right-return/formal-right-return.mp4)。这次各列按同一控制指令对齐。用第二段命令核对297的右膝目标改了多少、20ms内关节实际上走了多少，以及最终是否起身站稳。`before_target`由同一分支的实际输出减去记录的偏移求得；另外两列有各自的原始目标。
4. 在[本次评分与解释](../../records/reports/getup-right-return/README.md)核对固定8例和两套四姿态分母。可以用一句话记下“收到了指令”“改变了接触”“完成了起身”三者各有哪项证据。

```powershell
$dir = 'records/reports/getup-right-return'
$a = Get-Content "$dir/archive.json" -Raw -Encoding utf8 | ConvertFrom-Json
$a.rows.'hip-candidate'.'297'.samples |
    Where-Object { $_.rel -in -10,-8,-2,0,14,58,100,102 } |
    Format-Table rel,head,left,right,height,vz,baser,tilt
```

```powershell
$b = Get-Content "$dir/audit.json" -Raw -Encoding utf8 | ConvertFrom-Json
$b.exposed -contains 297
$b.branches.'right-knee-pulse'.'297' | Format-List
$b.poses.requested.supine
$b.poses.actual.supine
```

## 整体学习路线

| 顺序 | 动手做什么 | 怎样检查自己学会了 |
| --- | --- | --- |
| 1．认清文件 | 从[工程首页](../../README.md)找到协议、执行脚本、阶段报告和模型清单。打开[第112步右髋对照报告](../../records/reports/getup-right-preload/README.md)。 | 能指出“准备怎样改”“程序实际怎样改”“改完有什么效果”分别在哪里查。 |
| 2．学会看动作 | 在阶段报告打开慢放。每行跟踪同一个场景，先比较两列原控制，再看候选。暂停记下接近右脚着地和头部再次触地的时刻。 | 能区分时钟上的20ms与慢放播放时间。用接触力核对肉眼最难分辨的一帧。 |
| 3．读懂控制量 | 目标角是控制器要求的角度，实际角度来自仿真关节，力矩是执行器输出，脚下的法向载荷来自接触求解。打开下面的命令，查出297和677各自对应的成功例。 | 能用自己的话说明第112步的躯干姿态及第113、114、116、123步分别测了什么。右脚持续承重是在一段时间内满足阈值。 |
| 4．理解对照 | 画出“共同快照→原控制第一遍／原控制第二遍／右髋提前”三条线。对照报告中的两遍原控制、候选实际改动，以及四姿态的分项结果。 | 能分别回答哪一例脚更早接手、哪一例最终成功，以及为什么局部受力改善未必算整段恢复。 |
| 5．认识训练 | 按[电脑复现手册](../runbooks/essential_pc_workflow.md)核对WSL、Python、CUDA，阅读官方小规模实验配方，再从[权重与迭代](../../artifacts/delivery/key_model_iterations.md)追踪一个模型的父权重与恢复点。 | 能说明固定权重评估、PPO更新和ONNX导出各改变什么。自行复现实验前，从[当前目标](../current_goal.md)查正式续训条件。 |
| 6．连接到实机 | 读[换模与回退手册](../runbooks/xgo_duck_self_trained_policy_replacement.md)，从一次观测追到关节目标。对照[实机现场验收](../runbooks/hardware_acceptance_checklist.md)，在纸上列出IMU、机械中位和原厂站姿三项需要保存的证据。 | 能说明仿真里的正方向要怎样通过舵机映射确认，以及如何定位与恢复原厂权重。 |

## 一次只读练习

在VS Code打开XGO-Duck根目录，使用PowerShell执行：

~~~powershell
$study = Get-Content -Raw -Encoding utf8 records/reports/getup-right-preload/diagnosis.json | ConvertFrom-Json
$study.pairs | Select-Object role,scene,matched,@{n='起身卡滞例右脚接手步';e={$_.focus.right}},@{n='成功例右脚接手步';e={$_.success.right}}
~~~

预期看到四行。297对应798，677对应344；原控制两遍的成功例均为第123步。把第131步与第123步相减，乘每步20ms，就得到297的延迟160ms。最后在笔记里写下“我观察到的顺序”“我想改变的量”“什么结果能支持我的解释”，再回到阶段报告核对候选实测。

## 结果自测

尝试先遮住答案：本轮为什么从885/896提高到886/896仍然暂停？核对三个数：固定8例共同恢复0例；实际右侧卧从152/153降到151/153；297和677的右脚接手步均与各自两遍原控制相同。总数、分姿态成绩和目标场景回答三个不同问题。
## 继续往前查：首条起身指令

这一练习使用[起身首条指令与转正时序](../../records/reports/getup-early-rotation/README.md)。目标是学会区分三个问题：程序先发出了什么，机器人随后怎样运动，单独改这一项能否成功起身。

1. **先认准时钟。** 仿真每个控制步为20ms。第100步末的身体状态已经测得，控制器随后发出指令100；这条指令产生的运动会出现在之后的状态。阶段报告里的“指令100”和“状态100”在同一时刻前后，含义不同。
2. **查到最早的量。** 在VS Code打开工程根目录的PowerShell，运行下面三行。第一行读入归档诊断，第二行打印首条指令中唯一超过共同差值阈值的关节，第三行打印实际运动的事件。每个事件的两个数分别为首次控制步和成功例减卡滞例的方向。两遍、两对共四个数不能当作四组独立试验。
3. **先猜，再看慢放。** 用阶段报告的四列慢放比较颈部、右膝和躯干。先记下自己的判断，再按下面的读数核对。约3.4°的单步调整在视频中可能很难看清，实际施加量以命令读回为准。
4. **独立判分。** 先读固定8例的共同恢复集合，再读实际与请求四姿态的通过数，最后读整组进入滚翻的数量。填一行结论：“哪一项动作变了，哪一项目标达到了，是否满足续训条件”。

~~~powershell
$early = Get-Content -Raw -Encoding utf8 records/reports/getup-early-rotation/diagnosis.json | ConvertFrom-Json
$early.release_target_common.neck_pitch
$early.since_release | Select-Object speed_right_knee,omega_z,tilt
~~~

你应读到颈部首条目标差约−0.063和−0.066rad，右膝实际角速度为第104步、机身z轴角速度为第105步、躯干倾角为第112步。连续两步的最早指令差则在第103步出现于右髋和右膝。比较时先决定自己问的是“一次指令脉冲”还是“持续变化”，再读相应的表。力的比较另见阶段报告中的求解载荷序列。

**补做一道接触力练习。** 打开正式对照的[求解载荷记录](../../records/reports/getup-early-rotation/contact-series.json)，按下面两行查找最早差异。第10个指令区间内，头部载荷已有持续4ms的同方向差异；在检查到状态120的窗口中，三处载荷均未达到连续20ms的同向差异。回答“哪个先变”时，注明你指瞬时触地、主动指令还是持续运动，这三个答案可以同时成立。

~~~powershell
$forces = Get-Content -Raw -Encoding utf8 records/reports/getup-early-rotation/contact-series.json | ConvertFrom-Json
$forces.solver_events.head | Select-Object single,first_overlap_ms
~~~

复查效果时，先把慢放停在状态105，再停在状态112。候选的机身z轴角速度在两例都变大；到状态112，297约109.70°，比两遍原控制更偏离直立，677约107.19°，比两遍原控制略接近直立。再查固定8例共同恢复0例。三个读数依次回答“是否改变了运动”“是否转得更正”“是否最终站稳并完成切换”。[正式同状态对照的逐例结果](../../records/reports/getup-early-rotation/README.md)

## 把关节动作和脚下的力对应起来

从[第103步右髋膝指令与右脚持续承重](../../records/reports/getup-right-knee-catch/README.md)打开带受力标注的慢放。上行跟踪297，下行跟踪677。前三列是两遍原控制和候选，最后一列分别是同姿态参照798和344。画面上BW是法向载荷除以体重，显示刚结束20ms的均值；“连续”显示到该画面时最近一段载荷始终达到0.10倍体重的毫秒数。

1. 暂停在指令103，先查右膝目标角；往后一个控制步，读取状态104的右膝角速度。一个是期望位置，另一个是实际运动，两者量纲不同。再比较状态105与103的膝角差，确认两步内实际转了多少。
2. 从区间108开始找满足20ms的第一段右脚载荷。先记下起始步，再记首段、最长段、累计承重各有多少毫秒。尝试用归档297和798解释：先接手的场景，为什么首段仍然可以更短？
3. 打开正式评分，分别查固定8例中谁被调整、谁最终恢复，再查四种姿态的分项结果。先预测是否达到续训条件，再与报告核对。复查命令可直接从阶段报告复制到工程根目录的PowerShell。

**自测答案。** 297在状态104的右膝角速度从两遍约4.073增至4.388rad/s；右脚接手却从第131步推迟到133步，累计承重由512／506ms变为440ms。677的膝速也增加，右脚接手仍为131步。读实验时，把“关节动了”“右脚接住了”“机器人最终站稳了”分别填写，再看是否同时满足续训条件。

## 复查297晚接手的40ms

先看[右脚接近地面与持续承重对照](../../records/reports/getup-foot-approach/README.md)中的两段慢放。第一段回答上一轮加快右膝后发生了什么；第二段检验本轮右髋侧摆是否改变了结果。画面底部三个数是足底间隙、右脚载荷和连续承重时间。

**先统一时钟。** 一个控制步为20ms，保存的接触求解读数间隔为2ms。旧表记录“开始承重位于哪一步”；现在还可以查“在这一步的第几毫秒”。首次微弱受力使用0.001倍体重门槛，合格承重要求至少0.10倍体重连续20ms。两者相隔的时间可以揭示中途卸载。

在VS Code打开工程根目录，用PowerShell运行：

~~~powershell
$dir = 'records/reports/getup-foot-approach'
$old = Get-Content -Raw -Encoding utf8 "$dir/archive.json" | ConvertFrom-Json
$old.roles.'original-first'.'297' | Select-Object first_load_ms,catch_ms,touch_to_catch_ms
$old.roles.'right-knee-offset'.'297' | Select-Object first_load_ms,catch_ms,touch_to_catch_ms
$old.roles.'right-knee-offset'.'297'.states.'122' | Select-Object gap_mm,vz_m_s,site_body_mm
~~~

你会读到470→470ms和476→502ms。先算首次受力晚几毫秒，再算初次受力后等了多久：6+26=32ms。再用第122步的脚底间隙和下降速度检查自己的解释。如果只写“膝盖加速后脚抬得更高”，41.1mm与原控制46.5mm的读数就足以发现问题。

**检验新改动。** 换读正式对照的结果，同一口径分别查297和677，再查两遍原控制作为参照。

~~~powershell
$new = Get-Content -Raw -Encoding utf8 "$dir/formal.json" | ConvertFrom-Json
$new.roles.'approach-hip-roll'.'297' | Select-Object first_load_ms,catch_ms,touch_to_catch_ms,load
$score = Get-Content -Raw -Encoding utf8 "$dir/analysis.json" | ConvertFrom-Json
$score | Select-Object exposed,recovered,maintained,eligible
~~~

三维位置是机身坐标，足底离地间隙是世界竖直方向，两者的z值不能直接相减。先判断动作有没有改变落脚，再查固定8例是否共同恢复至少2例、四姿态是否保持。两个层次分别记录。

**新对照自测。** 677在两遍原控制中都是454ms接手，候选为448ms；累计承重却由506／520ms变为502ms。297候选为462ms，等于较快原控制。第600步原评分中两例都没有进入滚翻。应把“提前触地”“承重更久”“成功起身”分三行作答。

## 自己复查297的8ms卸载

在工程根目录用VS Code打开[历史右脚卸载慢放](../../records/reports/getup-postcontact-lift/historical-gap.mp4)。四个小窗按各自第一次测到右脚受力对齐。看297的18–26ms，再看798的左脚和右脚。数值单位BW表示自身体重的倍数。历史姿态每20ms更新一次，因此同一姿态可能配上多组变化的力。第二段[本轮逐2ms慢放](../../records/reports/getup-postcontact-lift/postcontact-comparison.mp4)给出了每个求解区间末端的实际姿态。视频播放约10秒对应122ms仿真时间。

**第一步，找到真正测得的关节状态。** 在工程根目录的PowerShell执行以下只读命令。载荷数组第0项是0–2ms，第9至12项覆盖18–26ms。

~~~powershell
$dir = 'records/reports/getup-postcontact-lift'
$a = Get-Content -Raw -Encoding utf8 "$dir/archive.json" | ConvertFrom-Json
$r = $a.rows.'right-knee-offset'.'297'
$r.loads_bw[9..12] | ForEach-Object { $_ -join ' / ' }
$s = $r.state_at_ms.'24'
for ($i=0; $i -lt $a.joints.Count; $i++) {
    [pscustomobject]@{ Joint=$a.joints[$i]; Vertical_mm_s=$s.mm_s[$i] }
}
$s | Select-Object root_xyz_mm_s,root_rot_mm_s,total_mm_s,tilt_deg,omega_body_rad_s
~~~

四行载荷依次对应头、左脚、右脚三个通道。右膝贡献约+127.1mm/s。把各关节贡献和基座平移、转动加起来，得到约−23.5mm/s。前者说明膝关节运动怎样带动最低点，后者才是这个点实际向上或向下的速度。接触力要单独读取。

**第二步，核对新回放和正式候选。** 新回放的关节速度每2ms保存一次。`solve_end_at_ms.'24'`对应22–24ms求解结束；`loads_bw[11]`是这个区间的力。比较候选前先读两遍原控制。

~~~powershell
$f = Get-Content -Raw -Encoding utf8 "$dir/formal.json" | ConvertFrom-Json
foreach ($name in 'original-first','original-repeat','postcontact-knee','historical-knee-replay') {
    $r = $f.rows.$name.'297'
    $s = $r.solve_end_at_ms.'24'
    [pscustomobject]@{ Run=$name; Force_BW=($r.loads_bw[11] -join '/'); Knee_mm_s=$s.mm_s[[array]::IndexOf($f.joints,'right_knee')]; Sole_mm_s=$s.total_mm_s; Tilt_deg=$s.tilt_deg }
}
$g = Get-Content -Raw -Encoding utf8 "$dir/analysis.json" | ConvertFrom-Json
$g | Select-Object exposed,recovered,maintained,eligible
~~~

把上面场景号依次换为798、677和344。分别写下右脚何时受力、20ms之后左脚是否分担、躯干是否转正。最后在[右脚首次承重后的载荷与关节运动](../../records/reports/getup-postcontact-lift/README.md)核对逐例结局与四姿态分子、分母。`exposed`是实际收到改动的固定场景，`recovered`是候选通过且两遍原控制都未通过的固定场景。只把后者计入2/8门槛。

**本轮核对答案。** 独立复测的卸载持续6ms，三帧向上贡献最大的关节均为右膝。按原控制第一遍、第二遍、候选的顺序，场景297在+24ms的右膝向上贡献依次为+27.3／+37.5／+25.0mm/s，指令108至159的右脚累计承重为504／518／504ms。场景677在+24ms的右膝向上贡献依次为+4.0／+6.8／+6.2mm/s，指令108至159的右脚累计承重为502／520／532ms。固定8例共同恢复0例，四姿态逐项未保持。

## 从2ms轨迹判断左脚和谁一起承重

打开[左脚分担与躯干转正阶段报告](../../records/reports/getup-left-share/README.md)，先看历史慢放。上排比较297与798，下排比较677与344。时间零点是起身释放，画面每10ms抽取一个实际姿态。标签在事后确认连续达标20ms后标回区间起点。计算事件用的是完整2ms原始数据。

1. 先看第104步左右。观察左脚有力时，头与右脚哪一项也在持续受力。瞬时有力和连续20ms达标要分别记录。
2. 再看第111至112步。倾角开始持续减小意味着躯干正在转正，稍后进入30°才是另一个姿态里程碑。
3. 最后看第127步以后。两只脚各自连续20ms都达到0.10倍体重，才登记双足持续承重。核对成功参照和候选时，始终使用同一个释放时钟。

在工程根目录的PowerShell中执行以下只读命令。将`original-first`替换成`original-repeat`可查另一遍，将场景798换成344、297或677即可逐一比较。

~~~powershell
$dir = 'records/reports/getup-left-share'
$a = Get-Content -Raw -Encoding utf8 "$dir/archive.json" | ConvertFrom-Json
$c = Get-Content -Raw -Encoding utf8 "$dir/archive-checks.json" | ConvertFrom-Json
$a.rows.'original-first'.'798'
$c.'original-first'.rows.'798'
$a.command_differences.'original-first'.'103'
~~~

**核对答案。** 798在第一遍中，左脚于84ms开始持续受力，左脚与头从88ms开始共同分担；机身从238ms开始持续转正，双足从602ms开始共同分担。把毫秒换算为指令编号，用100加上毫秒数除以20后向下取整。602ms落在指令130，离该指令起点2ms。

**自己从原始载荷重算。** 工程根目录下用已安装NumPy的Python运行下面代码。对布尔数组取长度10的滑窗，窗口内每个2ms区间都达标，才找到了持续20ms的起点。

~~~python
import json
from pathlib import Path
import numpy as np

protocol = json.loads(Path("configs/experiments/getup_postcontact_lift.json").read_text(encoding="utf-8"))
source = Path(protocol["record"]) / "original-first/native-load-torque.npz"
with np.load(source) as data:
    ids = data["worlds"].tolist()
    selected = (data["control"] >= 100) & (data["control"] < 160)
    head, left, right = data["load_bw"][selected, ids.index(798), 1:].T
for label, mask in {"左脚与头": (left >= .1) & (head >= .1),
                    "双足": (left >= .1) & (right >= .1)}.items():
    good = np.flatnonzero(np.convolve(mask.astype(int), np.ones(10), "valid") == 10)
    print(label, int(good[0])*2 if len(good) else None, "ms")
~~~

**复核候选。** 下面依次显示左髋单步偏移后局部事件的变化、固定8例的共同恢复编号，以及请求姿态和实际落地姿态中每项的分子、分母。某一例转正更快时，继续检查它是否站稳，以及其余姿态的通过率是否保持。

~~~powershell
$f = Get-Content -Raw -Encoding utf8 "$dir/formal.json" | ConvertFrom-Json
$g = Get-Content -Raw -Encoding utf8 "$dir/analysis.json" | ConvertFrom-Json
foreach ($run in 'original-first','original-repeat','left-hip-pitch') {
    $f.rows.$run.'297' | Select-Object turn_interval_start,bilateral,within_30
    $g.roles.$run.poses.requested.supine | Select-Object timely_holds,episodes,rate
    $g.roles.$run.poses.actual.supine | Select-Object timely_holds,episodes,rate
}
$g | Select-Object exposed,recovered,maintained,eligible
~~~

**正式对照的核对答案。** 第103步只把左髋俯仰目标减去0.10rad；按两遍原控制、候选排序，场景297双足持续承重的起点为744／660／754ms，场景677双足持续承重的起点为822／804／846ms。固定8例触发7例，共同恢复0/8例。请求姿态分组下降项为仰卧（216/224、216/224、215/224）、左侧卧（224/224、224/224、223/224）；实际落地姿态分组下降项为仰卧（526/534、525/533、524/534）。PPO更新0次。

## 左髋目标变了，为什么腿只动了一点

在VS Code打开[第103步左髋目标、力矩与实际角度](../../records/reports/getup-left-hip-drive/README.md)。先看[旧单步执行链慢放](../../records/reports/getup-left-hip-drive/probe-chain.mp4)中297的一行，再看677的一行。每帧是2ms实际求解，视频放慢到每秒8帧。60ms开始写入第103步目标，64ms结束后的第一帧（66ms）才看到执行器使用它。

**先核对信号。** 在XGO-Duck工程根目录运行以下只读PowerShell命令。输出按同一场景、同一求解区间排列。目标、滤后角、实测角用rad，电压用V，力矩用N·m。将297换成798、677、344可以重复练习。

~~~powershell
$dir = 'records/reports/getup-left-hip-drive'
$p = Get-Content -Raw -Encoding utf8 "$dir/probe-chain.json" | ConvertFrom-Json
foreach ($run in 'original-first','old-pulse') {
    $r = $p.rows.$run.'297'
    foreach ($ms in 64,66,80,84,86,100) {
        $i = [int]($ms / 2 - 1)
        [pscustomobject]@{ Run=$run; End_ms=$ms; Target=$r.target[$i]; Delayed=$r.delayed[$i]; Filtered=$r.filtered[$i]; Voltage=$r.volts[$i]; Torque=$r.joint_torque[$i]; Angle=$r.q[$i] }
    }
}
~~~

**再复算角度。** 两条轨迹的初始角度可能有微小差异，先取64ms的实测角差作为起点。对66至100ms的18个求解末端角速度差求和，乘0.002秒，加回起点，便可和100ms实测角差比较。

~~~powershell
$a = $p.rows.'original-first'.'297'
$b = $p.rows.'old-pulse'.'297'
$delta = $b.q[31] - $a.q[31]
foreach ($i in 32..49) { $delta += 0.002 * ($b.dq[$i] - $a.dq[$i]) }
[pscustomobject]@{ Integrated_rad=($delta.ToString("F7")); Recorded_rad=(($b.q[49]-$a.q[49]).ToString("F7")) }
~~~

**怎样解释读数。** 297旧单步补录中，64–84ms的平均输出从约4.39V降到3.59V，平均左髋力矩从+0.525降到+0.434N·m。此时两个目标都高于编码器角，左髋仍在同方向受驱动。与原控制的角速度差只积累了很小的角度。约束力矩还包含摩擦和接触等多项；这一列用于看合计的方向和大小。

**最后看正式候选。** 打开[两步候选慢放](../../records/reports/getup-left-hip-drive/formal-chain.mp4)，重点对照84–104ms的电压、力矩和120ms关节角。运行下面命令读取同一批次两遍原控制与候选的结果，核对局部改善是否传递到双足承重和整段起身。

~~~powershell
$f = Get-Content -Raw -Encoding utf8 "$dir/formal-metrics.json" | ConvertFrom-Json
foreach ($run in 'original-first','original-repeat','hip-candidate') {
    $f.$run.'297' | Select-Object torque_84_104,at120,bilateral_ms,first_bout_ms
}
$g = Get-Content -Raw -Encoding utf8 "$dir/analysis.json" | ConvertFrom-Json
$g | Select-Object exposed,recovered,maintained,eligible
~~~

**正式对照核对答案。** 新候选仅将原先第103步的−0.10rad偏移延长至第104步。按正式原控制第一遍、第二遍、候选排列，297在120ms的左髋实测角为-0.3092／-0.3075／-0.3123rad，双足持续承重起点为756／758／652ms；677在120ms的左髋实测角为-0.3143／-0.3143／-0.3175rad，双足持续承重起点为678／852／680ms。固定8例中触发7例，共同恢复0/8例。请求姿态下降项为仰卧（216/224、217/224、215/224）、右侧卧（333/336、331/336、332/336）。实际落地姿态下降项为仰卧（528/536、528/536、525/534）、右侧卧（148/151、147/151、148/152）。PPO更新0次。

**对照画面。** 打开[双足接手与中断慢放](../../records/reports/getup-left-hip-drive/support-chain.mp4)，用297这一行核对候选的首个合格区间652–674ms。两遍原控制首次合格区间分别从756和758ms开始，持续76和106ms。677候选的首次接手时间介于两遍原控制之间。

## 怎样找出双足承重中断的第一帧

打开[按接手时刻对齐的历史慢放](../../records/reports/getup-handoff-exit/archive-handoff.mp4)。同一列上下分别为297和677，最后一列为同策略的成功参照798和344。每列独立对齐，屏幕上的“+22ms”意味着各自接手后的22ms，各列的释放后绝对时刻可能不同。

**先认脚，再看头。** 双脚同时达到0.10BW并连续保持20ms才记为一次合格接手。第一次低于门槛的2ms区间属于接手结束后的第一帧。载荷单位BW是机器人自身体重的倍数。找297历史候选的+20和+22ms，并对照右脚与头的数值。

~~~powershell
$dir = 'records/reports/getup-handoff-exit'
$a = Get-Content -Raw -Encoding utf8 "$dir/archive.json" | ConvertFrom-Json
$r = $a.rows.'hip-candidate'.'297'
$r | Select-Object on,duration,exit_foot,censored
$r.samples | Where-Object { $_.rel -in 0,2,4,6,8,20,22,24,120 } | Select-Object rel,head,left,right
$r.events | Format-List
~~~

**再核对动作顺序。** 找到左踝在关节数组中的位置，将其速度与接手时的速度相减。躯干用三个角速度分量之差的欧氏长度，故只看绕一个轴可能漏掉变化。每项要连续两个2ms样本达标才登记。以下命令会同时给出单关节与机身转动的变化幅度。

~~~powershell
$j = [array]::IndexOf($a.joints,'left_ankle')
$zero = $r.samples | Where-Object rel -eq 0
$r.samples | Where-Object { $_.rel -in 0,4,6,8,10,22 } | ForEach-Object {
    $s = $_
    $squared = (0..2 | ForEach-Object { [math]::Pow(($s.omega[$_] - $zero.omega[$_]),2) } | Measure-Object -Sum).Sum
    [pscustomobject]@{ ms=$s.rel; AnkleChange=($s.velocity[$j]-$zero.velocity[$j]); TrunkChange=[math]::Sqrt($squared) }
}
~~~

**自测答案。** 297在652ms开始双足承重，674ms左脚归零。阈值取0.5rad/s时，左踝和躯干分别在+6、+8ms达标。阈值取0.25rad/s时两者均为+4ms，因而不要把2ms的领先直接解释为因果。将297换成677，它先卸右脚，头部到+76ms才再次达到0.10BW。换成344，若`censored`为真，表示观察结束时仍在承重，不能把最后一帧算成卸载。

**查正式对照。** 在[正式对齐慢放](../../records/reports/getup-handoff-exit/formal-handoff.mp4)看原控制两遍与左踝候选，再用下列命令核对同批次结果。`dose-effect.json`按候选触发的同一绝对控制指令对齐，`formal.json`按每条轨迹各自的接手时刻对齐。两种时钟回答的问题不同。

~~~powershell
$f = Get-Content -Raw -Encoding utf8 "$dir/formal.json" | ConvertFrom-Json
foreach ($run in 'original-first','original-repeat','left-ankle') {
    $f.rows.$run.'297' | Select-Object on,duration,exit_foot,censored
}
$d = Get-Content -Raw -Encoding utf8 "$dir/dose-effect.json" | ConvertFrom-Json
$d.'297' | ConvertTo-Json -Depth 5
$g = Get-Content -Raw -Encoding utf8 "$dir/analysis.json" | ConvertFrom-Json
$g | Select-Object exposed,recovered,maintained,eligible
~~~

**本轮核对答案。** 正式左踝候选在右脚单支撑且左踝正向转动较快时，对左踝目标施加一次−0.08rad偏移。按原控制第一遍、第二遍、候选排列，首次双足承重的“起点／持续时间”，场景297为748ms／102ms、720ms／40ms、764ms／108ms；场景677为824ms／≥376ms、882ms／≥318ms、780ms／≥420ms。固定8例中触发7例，共同恢复0/8例。请求姿态下降项为右侧卧（333/336、335/336、332/336）。实际落地姿态下降项为仰卧（528/536、526/534、526/534）、右侧卧（147/150、152/153、149/153）。PPO更新0次。

## 把“208ms才接回来”拆成两次等待

在[历史左脚回落慢放](../../records/reports/getup-left-recatch/archive-recatch.mp4)暂停在+6ms，再暂停在+106ms。四个画面的时间以各自左脚卸载对齐；344没有同类事件，借用677的释放后绝对时刻展示。先记左脚何时重新受力，再看同一帧的右脚。最后去[左脚卸载后的阶段报告](../../records/reports/getup-left-recatch/README.md)核对双足是否又连续承重20ms。

**第一遍只读四个数。** 从工程根目录的PowerShell执行以下命令。`zero`是卸载发生的绝对时刻，其他三个时间均从这次卸载算起。`touch_ms`是左脚首次达到0.001BW，`both_ms`是两脚首次同时达到0.10BW，`wait_ms`还要求此后连续保持20ms。

~~~powershell
$dir = 'records/reports/getup-left-recatch'
$a = Get-Content -Raw -Encoding utf8 "$dir/archive.json" | ConvertFrom-Json
foreach ($w in '297','798','677','344') {
    $r = $a.rows.'hip-candidate'.$w
    [pscustomobject]@{ Scene=$w; Unload_ms=$r.zero; LeftTouch_ms=$r.touch_ms; Both_ms=$r.both_ms; Held_ms=$r.wait_ms }
}
~~~

**第二遍查回落。** 高度取左足碰撞网格最低点，单位mm；竖直速度单位mm/s，负值为下落。接触模型允许小幅压入，判定承重请读载荷。下面从2ms数据手动寻找峰值和下落起点。

~~~powershell
$r = $a.rows.'hip-candidate'.'297'
$flight = $r.samples | Where-Object { $_.rel -ge 0 -and $_.rel -le $r.touch_ms }
$flight | Sort-Object height -Descending | Select-Object -First 1 rel,height,vz
$flight | Where-Object vz -lt 0 | Select-Object -First 1 rel,height,vz
$r.samples | Where-Object { $_.rel -in 0,6,106,208 } | Select-Object rel,height,vz,left,right
~~~

297在+60ms达到约4.96mm，+62ms开始下落。+106ms左脚已经承受1.219倍体重，右脚为零，+208ms才重新双足持续承重。798在+4ms已经下落，+6ms左右两脚分别承受0.295和0.679倍体重。677从714ms另取左脚零点；它先卸的是右脚。344的空值表示1.2秒观察窗里没有这次左脚卸载，不能读成零毫秒。

**第三遍核对“谁先不同”。** 看的是两条轨迹同一相对时刻的差值，机身角速度按三轴差的欧氏长度。以下命令分别读取主判据、减半与加倍后的次序。窗口从−22ms开始，等于−22的条目表示第一帧就有差异，无法推断更早的物理起点。

~~~powershell
$review = Get-Content -Raw -Encoding utf8 "$dir/archive-review.json" | ConvertFrom-Json
$review.ordering.'hip-candidate'.'297'.first | ConvertTo-Json -Depth 4
~~~

**最后看候选实测。** [正式三路慢放](../../records/reports/getup-left-recatch/formal-recatch.mp4)中的两遍原控制都保留了历史左髋动作。检查左膝是否真的触发后，再比较回落与整段评分。

~~~powershell
$f = Get-Content -Raw -Encoding utf8 "$dir/formal.json" | ConvertFrom-Json
foreach ($run in 'original-first','original-repeat','recatch-knee') {
    $f.rows.$run.'297' | Select-Object primary,zero,touch_ms,wait_ms
}
$d = Get-Content -Raw -Encoding utf8 "$dir/dose-effect.json" | ConvertFrom-Json
$d.'297' | ConvertTo-Json -Depth 5
$g = Get-Content -Raw -Encoding utf8 "$dir/analysis.json" | ConvertFrom-Json
$g | Select-Object exposed,recovered,maintained,eligible
~~~

**本轮核对答案。** 正式三路均保留历史两步左髋控制。候选只在左脚卸载且右脚承重、机身倾角超过20°时将左膝目标减0.08rad，持续一条20ms指令。297未触发；按两遍原控制、候选排列，左脚卸载至双足持续回接为无左卸载零点、后续64ms、后续28ms。677未触发；按两遍原控制、候选排列，左脚卸载至双足持续回接为无左卸载零点、后续106ms、无左卸载零点。固定8例触发3例，共同恢复0/8例。请求姿态下降项为仰卧（212/224、215/224、214/224）。实际落地姿态下降项为右侧卧（149/152、151/153、148/151）。PPO更新0次。

**为什么297的用量记录为空？** 打开[候选触发核对](../../records/reports/getup-left-recatch/trigger-audit.json)。历史297在680ms的右脚仍承重，正式候选在920ms的右脚载荷为零。两次触发条件不同。用上面的命令将297换成152、404、439，可读到本轮实际施加偏移的固定场景关节记录。
