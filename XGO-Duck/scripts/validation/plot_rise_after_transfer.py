"""Show the timing of differences after handoff."""
from pathlib import Path
import csv,numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt,font_manager as fm
font=Path('/mnt/c/Windows/Fonts/msyh.ttc')
if font.exists():fm.fontManager.addfont(str(font))
matplotlib.rcParams['font.family']=next(x for x in ['Microsoft YaHei','Noto Sans CJK SC','SimHei'] if x in {f.name for f in fm.fontManager.ttflist})
matplotlib.rcParams['axes.unicode_minus']=False
out=Path(__file__).resolve().parents[2]/'records/reports/rise-after-transfer'
def read(name):
    with (out/name).open() as f:return list(csv.DictReader(f))

r=read('frames.csv')
ab=[x for x in r if x['passed']=='6' and x['missed']=='15']
def v(k):return np.array([float(x[k]) for x in ab])
fig,ax=plt.subplots(3,1,figsize=(10.4,7.4),sharex=True)
t=v('good_k')
for a,series,limit,title in [
    (ax[0],[('left','左脚'),('right','右脚')],.1,'足底载荷差（体重倍数）'),
    (ax[1],[('knee_target','膝目标'),('knee_angle','膝实测'),('neck_target','颈俯仰目标')],.04,'两膝较大角差及颈部角差（rad）'),
    (ax[2],[('speed','躯干转速')],.5,'躯干转速大小之差（rad/s）')]:
    for (field,label),color in zip(series,['#2267a1','#cb5429','#278063']):
        a.plot(t,np.abs(v(field)),label=label,lw=1.8,color=color)
    a.axhline(limit,color='#303030',linestyle=':',lw=1)
    for p in (363,384,392,395):a.axvline(p,c='#85928c',lw=.8,ls='--')
    a.set_title(title,loc='left',fontsize=11)
    a.legend(loc='upper left',bbox_to_anchor=(1,.95),frameon=False)
    a.grid(axis='y',alpha=.12)
    a.spines[['top','right']].set_visible(False)
    a.set_ylim(bottom=0)
ax[-1].set(xticks=[353,358,363,368,373,378,384,388,392,395,401],xlabel='控制步号',xlim=(353,401))
fig.subplots_adjust(top=.91,bottom=.15,left=.085,right=.81,hspace=.42)
fig.text(.085,.963,'677号两条候选轨迹在第353步交接，图中均为绝对差值。',fontsize=12)
fig.text(.085,.02,'竖线标记第363、384、392、395步。横虚线表示比较差异所用的阈值。',fontsize=10)
fig.savefig(out/'transfer.png',dpi=115)
