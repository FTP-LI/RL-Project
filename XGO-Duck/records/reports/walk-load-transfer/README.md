# 左脚抬起之前，右脚什么时候接过重量？

先打开[四组同步慢放](synchronized-loads.mp4)，看种子1001的初态0。画面中的L是左脚、R是右脚，单位N（牛顿）。在第15步按暂停。官方参考的左脚读数降到0，右脚读数为7.71N。切到左膝对照，同一时刻左脚仍承担4.31N。两组膝盖已经弯到了相近的角度，脚底承受的重量却明显不同。

![种子1001初态0双足载荷](foot-loads.png)

图中实线是左脚，虚线是右脚。四幅图的竖线对应同一个仿真时刻，即官方左脚第一次离地。横坐标每20ms是一个控制步。录像以四倍慢放展示完整2s，角标显示当前步、相对离地时间和实际相机帧时间。相机和传感器的采样频率不同，两次读数可能配同一张画面。

## 先读懂“接过重量”

本次在同一条0.20m/s前进指令下比较三个种子，每个种子用两个初态。每组先执行相同的停止评估，再重置并执行前进。核对了每对回合的起始位置、关节角，以及换算到相同关节原点后的首帧观测。基线用同一份短训权重，官方用已发布权重，左膝对照只在前21步重放同初态官方的左膝目标。

“开始接手”取右脚占双脚总载荷超过50%，并且一直保持到官方左脚离地的第一步。“首次离地”取左脚无接触、右脚仍接触。四个有离地事件的初态都能找到一段连续的接手过程。表内均为从1开始的控制步。

|种子/初态|右脚持续过半|右脚持续超过60%|官方左脚首次离地|从过半到离地|
|---|---:|---:|---:|---:|
|1001/0|6|12|15|180ms|
|1002/1|5|43|63|1160ms|
|1003/0|5|19|19|280ms|
|1003/1|5|5|22|340ms|

如果问“什么时候开始与左膝对照不同”，答案会更早。要求连续两步同时满足官方右脚多承担至少0.39N、左脚少承担至少0.39N（各为体重的5%），按表中顺序，差异分别从第2、2、1、5步出现。这项比较衡量两组开始分开。上表衡量同一个回合里哪只脚持续承担较多重量。

官方在1001/1和1002/0的2s内没有抬脚。这两个初态也参与复核，逐步表保留原始步号，相对步号留空。接手的具体步号取决于采用的载荷比例，可在[接手事件表](events.csv)同时查看50%、55%和60%的结果。

## 为什么左膝角接近，左脚仍卸不了力？

看1001/0的第6步，官方左、右脚分别为2.82N和4.91N，右脚已经承担大半重量。左膝对照分别为5.23N和2.43N，主要重量还在左侧。到第15步，官方、基线和左膝对照的实测左膝角分别为0.177、0.040和0.162rad。替换目标把左膝角误差从0.138rad缩小到0.016rad，可左脚位点相对第1步仅升高0.39mm，官方升高2.16mm。

再看1003/0的第19步。左膝对照的实测角为0.110rad，官方为0.136rad。对照左脚仍承受4.63N，官方为0N。这两例的左膝替换都仍然有效。载荷记录能说明左膝动作已经发生、双脚却仍分担重量。要确定是哪一个支撑侧动作足以改变这个结果，还需要干预对照。

## 只加一个右膝目标

我们把左膝对照作为直接比较对象。先取官方确实抬脚的四例，从第1步到各自离地前一步，分别计算右腿五个关节相对官方的实测角均方根差，再取四例的中位数。只考虑目标角均方根差的中位数至少为0.03rad的关节。其中右膝实测角差最大（0.050rad），其次是右髋偏航（0.038rad）。因此在查看候选结果前选定右膝。完整排序和目标序列见[候选设置](candidate-plan.json)。

候选沿用左膝对照的前21步设置，额外把前进2s内的右膝目标替换为同初态官方的右膝目标。其余关节继续由当前基线策略根据自身状态输出。停止阶段照常运行。这个干预需要事先知道参考轨迹，作用是检验右膝这一个通道。

## 六个初态的复核结果

|策略或对照|左脚离地|确认双侧交替|完成2s|六例平均前向速度|
|---|---:|---:|---:|---:|
|短训基线|0/6|0/6|6/6|0.0033m/s|
|官方行走参考|4/6|4/6|6/6|0.0642m/s|
|只替换左膝|0/6|0/6|6/6|0.0055m/s|
|保留左膝对照并加入右膝目标|2/6|1/6|6/6|0.0097m/s|

四个参考离地时刻，加入右膝目标都让右脚载荷增加，左脚载荷降低。例如1001/0第15步，右脚从3.45N升至4.67N，左脚从4.31N降至3.08N。这时右脚已经承担过半重量，左脚在整个回合仍贴地。计算速度时先取每个回合的平均值，再对六个初态等权平均。

再打开[种子1003初态0的四组同步慢放](synchronized-loads-1003.mp4)。先停在官方离地的第19步，再跳到第57步（视频约4.5s），观察右下角候选的左脚读数。这一例候选首次抬起左脚，但未达到双侧交替判据。同种子的初态1在第38步抬起左脚，第55步确认交替。录像展示初态0，初态1可以通过逐步表复查。[种子1003初态0的载荷曲线](foot-loads-1003.png)

**续训决定。** 保留现有权重，暂缓PPO续训。右膝干预能改变两脚分担的重量，可六例中只有一例确认交替，六例平均速度仍为0.0097m/s，且这个干预依赖每个初态对应的官方目标序列。下一项有区分力的仿真检查是对齐候选1003/0和1003/1第一次左脚离地后的着地过程，查看只有初态1做到的下一次支撑切换发生在哪一步，以此决定是否值得训练可由当前观测触发的换脚动作。

## 用自己的电脑复查

只需下载工程，在VS Code打开XGO-Duck目录，打开PowerShell终端。先看下面六行，核对官方、基线、左膝对照在第6和15步的脚底受力。

```powershell
$d = 'records/reports/walk-load-transfer'
Import-Csv "$d/loads.csv" |
    Where-Object { $_.seed -eq '1001' -and $_.env -eq '0' -and $_.step -in '6','15' } |
    Format-Table model,step,left_N,right_N,left_knee_rad,left_contact
```

预期在第15步看到官方的左脚接触为0、另外两组为1。想自己计算右脚承担了多少，可以把左膝对照的3.44545除以两脚合计7.75213，得到约44%。把种子改成1003，初态保留0，把步号改为19，再与第二个例子对照。

接着查看[四组同一时刻的读数](at-reference-lift.csv)和[六初态结果](outcomes.csv)。在下面的表里，first_left_off是第一次由右脚支撑、左脚离地的步号。confirmed_alternation要求两侧先后离地，每侧持续至少两步。空格表示本回合未观察到该事件。mean_vx是这次有效前进轨迹中机身前向速度的均值，单位m/s。

```powershell
Import-Csv "$d/outcomes.csv" | Where-Object model -eq candidate |
    Format-Table seed,env,first_left_off,confirmed_alternation,outcome,mean_vx
```

## 数据怎么来的

仿真物理步长5ms，每个20ms控制步末记录一次脚与地面间的世界坐标净接触力。传感器按左脚、右脚排列，向上的支撑力取原始Fz的相反数。按仿真质量和重力算得整机重量7.83N。程序检查了无接触时读数为零，也用停止回合两脚载荷之和的中位数核对整机重量。原三组九次停止评估中的这个比值为0.995至1.003。动态瞬间可以超过整机重量。CSV中的首次事件精度为一个控制步，不能用来区分这20ms内部的先后。[原三组逐步数据](loads.csv) · [候选逐步数据](candidate-loads.csv) · [原三组复核记录](checks.json)

本机原始NPZ轨迹、相机录像和控制台日志保存在`records/experiments/walk-load-transfer/`。已有上一课权重及环境时，可在WSL的XGO-Duck根目录复跑。分析脚本会同时读取上两课的原始回放来交叉验证离地步号。[上一课的权重和环境](../reference-step-020/README.md)

```bash
source scripts/setup/project_environment.sh
py="$HOME/XGO-Duck/workspace/xgoduck_rl/.venv/bin/python"
run="records/experiments/recheck-loads-$(date +%Y%m%dT%H%M%S)"
out="$run/tables"
tool=scripts/validation
knee=records/reports/reference-step-020/probe-plan.json
"$py" "$tool/replay_first_walk_comparison.py" --record-foot-loads --official-forward-020 "$run/official"
"$py" "$tool/replay_first_walk_comparison.py" --record-foot-loads --baseline-forward-020 "$run/baseline"
"$py" "$tool/replay_first_walk_comparison.py" --record-foot-loads --baseline-forward-020 --first-step-probe "$knee" "$run/knee"
"$py" "$tool/analyze_walk_load_transfer.py" "$run" "$out"
"$py" "$tool/replay_first_walk_comparison.py" --record-foot-loads --baseline-forward-020 --first-step-probe "$knee" --stance-load-plan "$out/candidate-plan.json" "$run/candidate"
"$py" "$tool/check_walk_load_candidate.py" "$run" "$out"
"$py" "$tool/render_walk_load_transfer.py" "$run" "$out"
"$py" "$tool/render_walk_load_transfer.py" "$run" "$out" --seed 1003
```
