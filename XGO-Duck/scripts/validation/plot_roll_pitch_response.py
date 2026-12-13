"""Plot the measured motor probe. No simulation or controller changes."""
from plot_walk_speed_tracking import apply_figure_style,plt,mpl,FONT,FontProperties,np
from pathlib import Path
import csv
out=Path(__file__).resolve().parents[2]/"records/reports/roll-pitch-response"
def rows(name):
    with (out/name).open(encoding='utf8') as f:return list(csv.DictReader(f))
apply_figure_style(sizes=(11,10,9))
mpl.font_manager.fontManager.addfont(str(FONT))
mpl.rcParams.update({"font.family":FontProperties(fname=FONT).get_name(),"axes.unicode_minus":False})
fig,axs=plt.subplots(3,1,figsize=(10,8.7),layout="constrained")
for role,color,title in [('selected-first','#195f94','首入口'),('selected-repeat','#d56b31','第二入口')]:
    v=[r for r in rows('response.csv') if r['role']==role]
    axs[0].plot([int(r['k']) for r in v],[100*int(r["torque_changed"])/int(r["n"]) for r in v],color=color,marker='o' if title=='首入口' else 'x',ls='-' if title=='首入口' else '--',label=title)
axs[0].set(title='增加0.02rad后力矩改变的比例',ylabel='电机更新占比（%）',xlabel='控制步',xticks=range(621,633))
axs[0].axvspan(623.5,627.5,color='#e2e7eb',alpha=.5)
for i,(world,color) in enumerate([(649,'#195f94'),(850,'#d56b31')],1):
    v=[r for r in rows('examples.csv') if int(r['world'])==world]
    k=[int(r['begin_ms']) for r in v]
    axs[i].plot(k,[float(r["torque"]) for r in v],color="#394344",label='原始力矩')
    axs[i].plot(k,[float(r["torque_offset"]) for r in v],color=color,ls='--',label='同状态增加0.02rad')
    axs[i].axvspan(460,540,color='#e2e7eb',alpha=.5)
    axs[i].set(title=f"{world}号头部俯仰电机",ylabel="力矩（N·m）",xlabel="第600步后时间（ms）")
for ax in axs:ax.legend(loc="upper left");ax.grid(alpha=.2)
fig.savefig(out/"response.png",dpi=140)
