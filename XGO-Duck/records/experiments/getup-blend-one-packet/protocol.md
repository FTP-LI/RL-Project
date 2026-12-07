# 站立混合暂缓一拍的试验记录

固定开发种子1257、896个仿真场景和既有权重。进入站立混合后，连续两次传感器倾角超过15°、两脚各承重至少10%体重且头部离地时，只在当前控制包沿用前一拍的混合比例。每个场景最多一次。用同一原生快照执行现用路线、两遍原控制和一个候选。连续路线与独立种子的门槛沿用全局计划。

在上一轮保存的两遍原控制中，176号在接管后140ms满足条件，按已有执行器限幅复算，目标最大改变约0.00736rad。677号分别在+420ms和+400ms满足条件，最大改变约0.00041和0.00328rad。223号的倾角超限每次只持续一拍。这些是开跑前的离线预计，正式成绩另从本次实际目标回读。[离线逐例复算](../../reports/getup-outward-rate/next-blend-screen.csv)

在VS Code中打开本目录的run.log即可查看各组的控制步。评估目录state.json中的frame和latest_clip指向最新画面；相对路径从该评估目录起算。可在XGO-Duck目录的PowerShell逐次输入以下命令。

~~~powershell
$run = 'records/evaluations/getup-blend-one-packet'
$state = Get-Content "$run/state.json" -Raw | ConvertFrom-Json
$state | Select-Object phase,sequence_control,controls,maximum_controls,updated_at
if ($state.frame) { code --reuse-window (Join-Path $run $state.frame) }
~~~

通过标准是固定8例至少共同新增2例，两个姿态口径的四姿态限时通过率均达到95%且通过数保持。最终判定还要求新增场景确实收到改变后的关节目标。
