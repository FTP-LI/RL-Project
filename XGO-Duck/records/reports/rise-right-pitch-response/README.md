# 297号右髋减小一拍能减速多久

**在较早触发的4个起点，60ms时全部减速，200ms时只有2个仍减速。** 这里比较的是机身绕竖直轴的转速绝对值。起身评分看的是总转速与其余条件。控制方案保持原样。

[20秒同步慢放](response.mp4) · [60ms的画面](restore-1.png) · [试验条件](../../experiments/rise-right-pitch-response/protocol.md) · [进度记录](../../experiments/rise-right-pitch-response/progress.log)

![转身速度对照](response.png)

## 怎么比较

从同一个第349步快照恢复4次，都保留[左髋单拍调整](../rise-pitch-repeat/README.md)。开发种子1257，摩擦系数1.0。896例同批仿真，10例闭环，886例回放。4次恢复反映297号在同一组条件下的重复波动。固定8例起身验收另行统计。

每次在没有右髋额外调整的轨迹上保存两个起点。先观测到正转速大于1rad/s，待双脚各承担至少10%体重且头部无接触，按估计转速分别低于−0.6和−1.6rad/s取早、晚两个时刻。第1至4次的[起点](starts.csv)依次为第395和399步、第399和400步、第393和405步、第395和404步。晚触发从自己的快照重放。

每个快照恢复两遍对照和一遍调整。只把297号首拍右髋俯仰目标减小0.02rad，之后由同一控制器跟随实际状态输出。原关节范围和每拍0.04rad的限速共同约束调整方向。此次8个起点仅减小方向有足够余量。[事前估计](preview.csv)与本次实际起点分开记录。

## 从第1次早触发读起

慢放每5秒对应一次恢复。上排早触发，下排晚触发，每排由左到右为对照A、对照B和调整组。每个控制步20ms，60ms处多停留片刻。首拍前一次下发角为−0.118816rad，对照目标为−0.078816rad，调整后约−0.098816rad。这里的减小以当拍对照为参照。

|首次录制的起点|20ms减速|60ms减速|100ms减速|200ms减速|
|---|---:|---:|---:|---:|
|早触发|4/4|4/4|3/4|2/4|
|晚触发|4/4|3/4|2/4|2/4|

[逐点对照](paired.csv)要求比两遍对照都慢，且与较慢对照的差超过两遍对照之差。第1次早触发60ms时为1.4669、1.4670和1.3677rad/s。200ms时调整组比对照均值快0.0697rad/s。[4ms补录](../rise-right-pitch-impulse/README.md)再次观察到均值方向改变，但此处200ms的差落入重复波动范围。第3次早触发60ms时，绕竖直轴慢约0.0032rad/s，总转速却高约0.0012rad/s。

## 如何复算

[逐拍角度和载荷](motion.csv) · [各时刻汇总](summary.csv) · [转动分解及超限](../rise-right-pitch-momentum/README.md)。在XGO-Duck目录使用安装了NumPy的Python运行以下命令。读入归档数据即可，不启动仿真。

```powershell
python scripts/validation/preview_rise_right_pitch_response.py
python scripts/validation/recount_rise_right_pitch_response.py
python scripts/validation/verify_video_rise_right_pitch_response.py
```
