# 第一只脚离地以前，哪项先变了？

把前进指令固定在0.20m/s。短训基线的6个回合都没有单脚离地；同一批初态换上官方行走权重，4例先抬左脚、随后换右脚，另2例站满两秒仍未迈步。下表保留全部初态。每步20ms，测的是仿真足底接触信号。

| 种子/场景 | 持续目标差起始步 | 持续实测角差起始步 | 参考首次单脚离地 | 参考首次换脚 |
| --- | ---: | ---: | ---: | ---: |
| 1001/0 | 1 | 6 | 15 | 19 |
| 1001/1 | 1 | 3 | — | — |
| 1002/0 | 1 | 6 | — | — |
| 1002/1 | 1 | 9 | 63 | 68 |
| 1003/0 | 1 | 6 | 19 | 23 |
| 1003/1 | 1 | 7 | 22 | 25 |

**四个起步回合的顺序一致：先有目标角差，再有实际关节角差，最后才出现左右脚支撑差。** 目标和实测分别比较十个髋、膝、踝通道；同一关节连续两步同方向相差至少0.03rad（约1.7°），记这两步中的第一步。一个目标在该步开始时发出，实测角和接触在该步结束后记录。把门槛改为0.015或0.06rad，也能在原表复查。没有起步的两例同样出现了早期目标和实测差，所以这些早期信号本身不足以预测一定能迈步。[六例事件与门槛敏感性](events.csv)

## 用慢放查一例

播放种子1001、场景0的慢放。从左到右是原短训基线、官方参考、单关节对照。把参考左脚首次不接触地面的第15步定为零时刻；第14步是−20ms，第19步是+80ms。下方L/R是当步左、右脚接触（1为有接触）；左右脚分别缺少接触并发生轮换，才记作交替。画面原始采样间隔40ms；奇数步通常仍使用最近的上一帧图像，读精确时刻请看下方20ms的轨迹标记。各列顶端标明实际画面步数。[同步慢放](first-lift-slow.mp4)

![参考左脚离地前后](first-lift-keyframes.jpg)

在VS Code打开XGO-Duck文件夹，用PowerShell运行下列练习。先看第1步，参考左膝目标比基线多约0.0366rad，此时实测左膝角差在表内为0。再看第14步，目标差约0.2398rad，实测角差约0.1180rad，两脚仍接触。到第15步，参考变为0/1，基线仍是1/1。表中第6步的“实测差”按全部腿关节判断，左膝单独在该步只有约0.0115rad。

```powershell
$d = 'records/reports/reference-step-020'
$rows = Import-Csv "$d/joint-differences.csv"
$rows | Where-Object { $_.seed -eq '1001' -and $_.env -eq '0' -and $_.step -in '1','6','14','15','19' } |
    Format-Table step,rel_step,target_delta_left_knee,angle_delta_left_knee,base_left,base_right,ref_left,ref_right
```

想查另一个初态时，保留`rel_step`为−1和0的行。它们分别是该案例抬脚前一步和抬脚当步。没有抬脚的回合该列留空。[按各自抬脚时刻对齐的逐步表](joint-differences.csv)

## 单项修改怎样选

对四个参考成功回合各取首次离地前一步。先筛出在四例中都已出现持续目标差的关节，再按当步实测角差绝对值的中位数排序。左膝为0.09345rad，排在首位。于是保持基线权重、指令和物理参数，只在前21步把左膝目标替换为该初态参考轨迹的同一步目标。21取自四个首次离地步数15、19、22、63的中位数向上取整。模型继续闭环推理；其他目标来自当时的基线网络，状态受到干预后这些目标可以跟着变化。第22步起所有目标恢复原控制。这是使用已知参考轨迹的仿真诊断。[冻结的通道、排名和目标序列](probe-plan.json)

## 修改结果和训练决定

| 0.20m/s下的6个回合 | 单脚离地 | 双脚交替 | 站满2秒 | 平均实际前向速度（m/s） |
| --- | ---: | ---: | ---: | ---: |
| 短训基线 | 0/6 | 0/6 | 6/6 | 0.00327 |
| 官方参考 | 4/6 | 4/6 | 6/6 | 0.06421 |
| 只替换左膝目标 | 0/6 | 0/6 | 6/6 | 0.00552 |

**决定暂不续训。** 左膝替换在六例都实际执行，另外13路目标逐帧等于当步基线网络自己的输出，第22步起左膝也恢复。速度有小幅变化，仍未出现单脚离地。四个参考起步回合的首次左脚接触消失时，左脚位点比本回合第1步高约1.16至2.16mm，随后都出现换脚。这个位置和接触证据支持参考确实迈步。21步干预覆盖第15和19步的参考首次离地，但早于第63步案例的真正起步；这个实验只能判断当前通道与时间窗是否足够。[逐回合评分](outcomes.csv) · [复位与轨迹核验](pair-checks.json)

在上面的PowerShell继续输入，把数据按组和场景列出来。先核对1001/0的参考在第15、19步发生两个事件，再看同一场景的单关节对照是否也有这些数字。

```powershell
Import-Csv "$d/outcomes.csv" | Where-Object { $_.seed -eq '1001' -and $_.env -eq '0' } |
    Format-Table model,lift,alternation,mean_vx,max_tilt_deg,outcome
```

## 左膝动到了，脚起来了吗？

把问题拆成两次读数。先看**同一步的实测左膝角**离参考还差多少，再看**左脚位点比第1步升高了多少**以及是否还接触地面。这里的毫米数是仿真足端位点的高度变化，脚是否离地仍以接触标志核对。[六个配对的原始读数](knee-delivery.csv)

| 参考首次抬脚时刻 | 左膝目标替换仍在执行 | 原基线与参考的膝角差（rad） | 对照与参考的膝角差（rad） | 左脚位点升高，参考/对照（mm） |
| --- | --- | ---: | ---: | ---: |
| 1001/0，第15步 | 是 | 0.138 | 0.016 | 2.16 / 0.39 |
| 1003/0，第19步 | 是 | 0.121 | 0.026 | 1.58 / 0.04 |
| 1003/1，第22步 | 已在第21步结束 | 0.083 | 0.016 | 1.16 / 0.67 |
| 1002/1，第63步 | 已在第21步结束 | 0.099 | 0.094 | 1.46 / −0.13 |

前两例能直接回答这个问题。参考抬脚当步，对照确实收到了相同的左膝目标，实测膝角也明显接近参考；但左脚位点上升较少，两例对照都还触地。就这两个早起步初态而言，单独拉近左膝角不足以产生支撑切换。1002/1到了第63步才起步，这个回合无法检验“当步仍替换左膝目标”会怎样。参考也未迈步的另两例按第21步登记，可在表中按`anchor=end_of_override`找到。

在PowerShell沿用前面设置的`$d`，自己找出最能检验左膝作用的两行。

```powershell
Import-Csv "$d/knee-delivery.csv" |
    Where-Object { $_.anchor -eq 'lift' -and $_.override_active -eq '1' } |
    Format-Table seed,env,step,base_knee_error_rad,probe_knee_error_rad,ref_left_contact,probe_left_contact
```

预期是第15步和第19步，两行的参考接触都是0，对照接触都是1。本轮据此结束左膝单项检验，保留原权重。若将来重新研究起步，更有区分力的问题是支撑侧如何卸载摆动脚；当前数据只给出接触开关，要判断两脚的载荷转移还需要接触力记录。

本机完整原片和轨迹在工程的`records/experiments/reference-step-020/`。已具备上一课的精确权重、环境及0.20基线数据时，可以从工程根目录的WSL终端复现，下列路径沿用上一课的训练副本设置。只下载GitHub工程也可以用前面的CSV练习。[前一课的运行环境](../baseline-forward-020/README.md)

```bash
source scripts/setup/project_environment.sh
py="$HOME/XGO-Duck/workspace/xgoduck_rl/.venv/bin/python"
run="records/experiments/first-lift-$(date +%Y%m%dT%H%M%S)"
"$py" scripts/validation/replay_first_walk_comparison.py --official-forward-020 "$run/reference"
"$py" scripts/validation/analyze_first_reference_step.py "$run/reference" "$run/analysis"
"$py" scripts/validation/replay_first_walk_comparison.py --baseline-forward-020 --first-step-probe "$run/analysis/probe-plan.json" "$run/probe"
"$py" scripts/validation/check_first_step_probe.py "$run/reference" "$run/probe" "$run/analysis"
```
