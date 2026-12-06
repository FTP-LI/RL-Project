# 左脚落地以后，为什么只有一个初态完成换脚？

先打开[双画面慢放](switch-slow.mp4)。左边是种子1003的初态0，右边是初态1。两边都从各自第一次左脚离地前160ms开始播放。顶部的毫秒数相同，原始步号不同。在+320ms暂停，看两边的右脚是否还在空中。再前进一个控制步，观察左脚。

![左右脚载荷与右膝响应](loads-and-knee.png)

上排是脚底竖直载荷，单位是牛顿（N）。下排是右膝目标角和实测角，单位是弧度（rad）。实竖线是左脚首次离地，点竖线是它再次落地。每个控制步20ms，双脚接触力取该步末的读数。相机每40ms拍一帧，画面下方分别标出了相机和传感器时刻。慢放为原速度的八分之一。左画面来自原始录像，右画面来自同策略同初态的补录。已逐步核对展示区间的接触开关，42个采样点全部一致。补录与原轨迹的竖直力最大差为0.105N，实测关节角最大差为0.000038rad。画面下方的数值取自原轨迹。[相机核验记录](camera-check.json)

## 第55步发生了什么

本课的原候选是[上一课的双膝对照](../walk-load-transfer/README.md)。指令为0.20m/s，观察窗2s。这里“确认交替”沿用上一课的判据：一次单脚支撑至少连续两步，之后另一侧也至少连续两步。表中记录的是第二段的起始步，需再看到下一步才能确认。

|相对首次左脚离地时间|初态0|初态1|
|---|---|---|
|0ms|第57步，左脚离地|第38步，左脚离地|
|+20ms|左脚落地并承受8.27N，右脚1.67N|左脚落地并承受6.15N，右脚2.64N|
|+240ms|右脚仍承受0.94N|第50步右脚离地，持续5步|
|+260ms|第70步右脚离地，持续3步|左脚仍单独支撑|
|+320ms|第73步右脚重新承受8.20N，左脚仍有1.03N|第54步右脚仍为0N，左脚6.81N|
|+340ms|第74步两脚分别承受1.07N、6.70N|第55步右脚接住9.87N，左脚离地并持续6步|

所以初态0也能接住左脚，也能抬起右脚。差异在右脚再次着地时最容易辨认：初态1的左脚完全卸载并连续摆动，初态0仍保留双脚接触。首次左脚离地在两例都只维持一步，因此单凭这个事件，两个初态都还没有达到确认交替的标准。

## 沿指令追到实测角

在左脚落地的第一个采样点，两例的载荷就相差约2N。首次左脚离地时，初态1的实测右膝角也已经比初态0大0.031rad。两例从不同初态出发，不能把这些早期差异直接归因于后来的某条指令。

为了从14个关节里挑一个可检验的改动，我们从落地步起向后找，要求同一关节目标角差至少0.05rad、同方向连续出现两步。最早符合的是右膝，在+60和+80ms，初态1比初态0分别大0.072和0.061rad。在+60ms，两例实测角只相差0.023rad；到+240ms，实测角差扩大至0.059rad。将目标角阈值分别设为0.03、0.04或0.06rad，最早连续两步符合条件的仍是+60ms的右膝。实测角呈现不同顺序：若用0.03rad筛选，落地时头部俯仰、右髋偏航和右髋侧摆都已有持续差异。右膝是最早可单独替换的持续目标角差异，其他部位的早期姿态差也可能影响落地。[逐步载荷及全部关节目标、实测角](aligned.csv)

**只改一项。** 保留原候选权重及左膝设置，把初态1从+60ms到+340ms的15个右膝目标复制到原候选对应阶段。时间窗由上次轨迹的左脚落地确定，在重跑前固定。初态0对应第60至74步，初态1对应第41至55步。初态1本身提供示范，因此目标序列相同；其余四例原本没有左脚离地，沿用原序列。六例都重新仿真。这个设计能检验右膝序列对初态0的作用，独立接受目标变化的只有一例。[干预时间窗](windows.csv) · [完整右膝目标](probe-plan.json)

## 改动起作用了吗？

初态0第60步收到新的右膝目标。到第74步，右膝实测角从原候选的−0.292rad变为−0.255rad，左脚载荷从1.07N降到0.67N，右脚从6.70N升到7.18N。右膝动作和载荷分配都发生了变化，但这个时刻左脚仍触地，此后也未形成持续的另一侧摆动。初态1在复跑中仍于第55步开始交替。[逐步核对干预效果](intervention.csv)

![初态0干预前后载荷和膝角](probe-effect.png)

|六初态指标|原候选|右膝时间窗对照|
|---|---:|---:|
|2s内首次左脚离地|2/6|2/6|
|确认双侧交替|1/6|1/6|
|完整走完100个仿真步且未跌倒|6/6|6/6|

**暂缓续训，保留原权重。** 本次更换右膝序列，减轻了初态0左脚在关键时刻的载荷，却没有新增能换脚的初态。它也未改善该例的平均前向速度（从0.0132降至0.0098m/s）。现有证据把问题定位到右脚重新承重时左脚残余受力，单独重放这段右膝目标不足以解释两例的全部差异。若继续定位，可在右脚着地前对齐两例的左脚垂直速度及机身侧向运动，分辨左脚当时是否已开始上抬。[六初态配对结果](outcomes.csv)

## 在VS Code自己复查

从GitHub下载工程，在VS Code打开XGO-Duck目录，打开PowerShell终端。复制下面三行，再把慢放停在+320ms。

```powershell
$d = 'records/reports/walk-second-switch'
$t = Import-Csv "$d/aligned.csv"
$t | Where-Object { $_.rel_step -in '16','17' } | Format-Table env,step,rel_step,left_N,right_N,left_contact,right_contact
```

你会看到四行。初态0在第73、74步的两列接触值都是1；初态1在第54步为1、0，第55步为0、1。把筛选条件改成3和4，查看下列字段，就能复算右膝目标与实测角的差值。

```powershell
$t | Where-Object { $_.rel_step -in '3','4' } | Format-Table env,step,right_knee_target,right_knee_actual
Import-Csv "$d/outcomes.csv" | Format-Table seed,env,group,left_lift,touchdown,confirmed_switch,mean_vx
```

parent是上次的原候选，probe是本次右膝对照。空白表示2s内没有出现该事件。初态编号只在同一种子下有意义。

## 本机复跑

完成[上一课的仿真与载荷补录](../walk-load-transfer/README.md)并保留原始轨迹后，在WSL的XGO-Duck根目录运行。下列命令使用当前训练副本的Python，输出放入新目录。只做前面的CSV练习无需安装仿真器。

```bash
source scripts/setup/project_environment.sh
py="$HOME/XGO-Duck/workspace/xgoduck_rl/.venv/bin/python"
run="records/experiments/recheck-switch-$(date +%Y%m%dT%H%M%S)"
out="$run/report"
tool=scripts/validation
"$py" "$tool/check_second_switch.py" "$out"
"$py" "$tool/replay_first_walk_comparison.py" --baseline-forward-020 --record-foot-loads --first-step-probe records/reports/reference-step-020/probe-plan.json --stance-load-plan "$out/probe-plan.json" "$run/probe"
"$py" "$tool/check_second_switch.py" "$out" --replay "$run/probe"
"$py" "$tool/capture_switch_camera.py" "$run/camera"
"$py" "$tool/render_second_switch.py" "$run/camera" "$out"
```
