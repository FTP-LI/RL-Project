# 把前进指令从0.15调到0.20，小鸭迈步了吗？

**六个初态都站满2秒，两档指令下都没有采到一次单脚离地。** 提高指令后，实际前向速度的六例均值从0.00272变为0.00327m/s，配对平均差为+0.00055m/s。0.20组只达到目标速度的1.6%。这次保留权重和记录，暂停续训。

## 先看脚，再看数字

打开慢放。左列是0.15m/s，右列是0.20m/s。三行依次对应种子1001、1002、1003的场景0，另外三个场景可查逐步数据。两列用同一仿真时钟，从复位开始以4倍慢速播放。画面下方的数字是实际前向速度，L/R表示左右脚是否接触地面。你可以先遮住速度，只找有没有一只脚抬起、落下，随后另一只抬起。[三种子同步慢放](paired-forward-slow.mp4)

![两档指令的末帧](paired-end.jpg)

录像每40ms有一帧，数据每20ms有一步。这里把“首次单脚离地”记为第一次出现0/1或1/0；之后首次换成相反一侧，才记为“首次交替”。两脚同时离开地面单独处理。另算了要求每侧至少连续两步的交替结果。12个回合的全部1200步都是1/1，因此两种判法都没有起始步。接触标志记录采样时刻的接触情况，无法还原两次采样之间的瞬时变化或两腿各承担多少载荷。

## 六个初态逐个对照

每格速度先对本回合100步的机身前向速度取算术平均；最后一列是相同初态的高速指令组减低速指令组。相同初态由种子和场景编号共同标识。

| 种子 | 场景 | 0.15组实际速度（m/s） | 0.20组实际速度（m/s） | 配对差（m/s） |
| --- | ---: | ---: | ---: | ---: |
| 1001 | 0 | 0.003151 | 0.003244 | +0.000093 |
| 1001 | 1 | 0.003219 | 0.004647 | +0.001428 |
| 1002 | 0 | 0.001914 | 0.002092 | +0.000177 |
| 1002 | 1 | 0.003201 | 0.004043 | +0.000842 |
| 1003 | 0 | 0.002870 | 0.003302 | +0.000432 |
| 1003 | 1 | 0.001978 | 0.002309 | +0.000331 |

六个配对中有6个实际速度提高。在这两秒里，两组都是6/6存活，六例中最大的机身倾角分别为3.40°和5.28°。两档指令各自的平均水平净位移为5.76和6.56mm；这个距离也包含侧向移动。[逐回合数据](episodes.csv)

## 在自己的电脑上查一例

在VS Code打开含有`project.json`的XGO-Duck目录，选择“终端→新建终端”，使用PowerShell。第一段只看种子1001、场景0。注意区分`command`（要求走多快）和`mean_vx`（实际走多快）。

```powershell
$d = 'records/reports/baseline-forward-020'
Import-Csv "$d/episodes.csv" |
    Where-Object { $_.seed -eq '1001' -and $_.env -eq '0' } |
    Format-Table command,mean_vx,steps,double_steps,first_swing_step,first_alternation_step,outcome
```

预期看到两行，实际速度约0.00315和0.00324m/s。两行的`double_steps`都是100，`outcome`都是`horizon_complete`，表示站到了规定时长。离地和交替步数留空表示事件未发生。

再打开[逐步数据](steps.csv)，用同一场景的0.20组自己数一遍接触状态。

```powershell
$case = Import-Csv "$d/steps.csv" | Where-Object { $_.seed -eq '1001' -and $_.env -eq '0' -and $_.command -eq '0.2' }
$case | Group-Object left_contact,right_contact | Select-Object Count,Name
$case | Select-Object -Last 1 step,time_s,vx_m_s,tilt_deg
```

预期只有一类接触组合，`1, 1`共100次；末行是第100步、2秒。把场景编号改为1，就能检查没有出现在录像里的第二个场景。

## 这次怎样保证只改指令

沿用上一课的三份0.15轨迹，固定同一份短训基线ONNX，SHA-256为`6fa5fa4a1edef473152f1982708b26a58aa2a5a4445a2f46e123a1d38aec7818`。0.20组沿用相同模拟器、脚本、模型接口、控制周期、种子和前置停止回合。逐帧读回前进指令。两组前进初始水平位置、关节角完全一致，首帧61项观测中除前进指令外的60项逐值一致。相同停止指令也做了重复性检查，其六个配对的平均前向速度差最大绝对值为0.00022m/s。这个数给出了本机重复仿真的波动量级。前进速度的细微配对差按实测值报告，未做显著性推断。每份新轨迹都独立重算了评分并解码录像。[配对核验与原始文件指纹](pair-checks.json)

**续训决定。** 保留两档速度作为下一次评估的起步测试。当前短训基线能维持站姿，加大指令仍未出现支撑脚轮换，单凭这点速度差不足以继续训练。下一项值得验证的是在0.20m/s下，将短训基线与已有能起步的参考策略从同一初态对齐，比较第一段抬脚前的腿部目标、实测关节角和支撑变化，再针对可观测差异选择一项训练改动。结论覆盖本轮六个初态的两秒窗口。

本机完整0.20轨迹与日志位于`records/experiments/baseline-forward-020/`。若已具备上一课的精确权重、轨迹和Linux环境，可在工程根目录执行以下命令。解释器和`HOME`按上一课的训练副本设置，输出选新目录。[上一课的环境说明](../first-walk-comparison/README.md)

```bash
source scripts/setup/project_environment.sh
py="$HOME/XGO-Duck/workspace/xgoduck_rl/.venv/bin/python"
run="records/experiments/forward-amplitude-$(date +%Y%m%dT%H%M%S)"
"$py" scripts/validation/replay_first_walk_comparison.py --baseline-forward-020 "$run"
"$py" scripts/validation/analyze_baseline_forward_amplitude.py "$run" "$run/analysis"
```
