# 落地时按双脚接稳时间调整髋关节

**两份第600步快照都通过滚翻重复性检查。** 开发种子1257，每份快照包含相同分组的896个场景。每份快照各复用两遍摘要核对过的原控制，候选各运行两遍。下表统计第1125步允许开始末段指令的场景，完整路线还需考察起身资格和随后20秒的执行情况。

|入口与方案|甲遍准入|乙遍准入|两遍合计|两遍都准入|仅一遍准入|最少组准入|
|---|---:|---:|---:|---:|---:|---:|
|首入口原控制|870|874|1744|852|40|122|
|首入口按接稳时间调整|883|883|1766|875|16|124|
|第二入口原控制|878|876|1754|866|22|124|
|第二入口按接稳时间调整|879|880|1759|869|21|123|

保留有效支撑转角≥330°、连续持稳2秒、头部保护5mm和每遍落地≥812/896的要求。七组每组至少122/128准入。每个入口两遍合计至少1755且保持原控制水平，仅一遍准入最多25例且不多于原控制。第二入口只比原控制少1例不一致，仍要在完整路线复验。

## 为什么分两档

[逐毫秒接触分析](../roll-angle-reserve/README.md)发现不少场景接近转角要求。[固定时刻调整](../roll-stance-event/README.md)会错过较晚接稳的196号。[统一使用0.30rad](../roll-hip-amplitude/README.md)时，较晚接稳的628号有一遍在第709步触发头部保护。

本次只改变晚接稳时的幅度。在第650至659步，每次发指令前读取上拍末状态。仍在滚翻、双脚同时接地、躯干距竖直方向不超过15°且俯仰角速度为正，首次同时满足才触发。第650步触发时，左髋俯仰目标减0.30rad、右髋加0.30rad。之后才触发则幅度为0.15rad。持续5拍即100ms，每次滚翻最多一次。控制器只读传感器状态与动作阶段，场景编号只用于复查。

[628号同步慢放](landing.mp4) · [第658步](step-658.png) · [第709步](step-709.png) · [双髋、躯干与头高曲线](response.png)

196号四遍均在第654步触发。628号四遍分别在第652、651、651、651步触发。两例四遍都能接续。首入口晚触发组第655至670步平均失去双脚同时接触的拍数由统一幅度的2.17、2.32变为1.79、2.24。触发组成员随运行变化，单例慢放用来解释动作，最终结论以全组配对结果为准。

## 复核入口

- [首入口逐组结果](summary.csv) · [逐例准入](worlds.csv) · [分组动作](by-onset.csv) · [逐拍信号](response.csv) · [判定](decision.json)
- [第二入口逐组结果](selected-repeat/summary.csv) · [逐例准入](selected-repeat/worlds.csv) · [分组动作](selected-repeat/by-onset.csv) · [逐拍信号](selected-repeat/response.csv) · [判定](selected-repeat/decision.json)
- [运行条件](../../experiments/roll-stance-amplitude/protocol.md) · [计算进度](../../experiments/roll-stance-amplitude/progress.log) · [触发代码](../../../scripts/validation/candidate_roll_stance_amplitude.py)

从XGO-Duck目录执行。只需Python标准库。第一条检查固定时刻与接地触发，第二条检查两个入口、保护中断、准入表和视频摘要。

```powershell
python scripts/validation/recount_roll_stance_event.py
python scripts/validation/recount_roll_stance_amplitude.py
```
