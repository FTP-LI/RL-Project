"""Show the transfer time, speed trajectory and final hold without joining different branches."""
from pathlib import Path
import csv,numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt,font_manager as fm
font=Path('/mnt/c/Windows/Fonts/msyh.ttc')
if font.exists():fm.fontManager.addfont(str(font))
matplotlib.rcParams['font.family']=next(x for x in ['Microsoft YaHei','Noto Sans CJK SC','SimHei'] if x in {f.name for f in fm.fontManager.ttflist})
matplotlib.rcParams['axes.unicode_minus']=False

out=Path(__file__).resolve().parents[2]/'records/reports/rise-contact-clock'
def get(name):return list(csv.DictReader((out/name).open()))
data=get('steps.csv')
def series(key):return np.asarray([float(v[key]) for v in data])
k=series('k')
fig,ax=plt.subplots(3,1,figsize=(11.2,6.7),sharex=True,gridspec_kw={'height_ratios':[2,2,1]})
fig.patch.set_facecolor('#fafafa')
fig.subplots_adjust(left=.11,right=.962,top=.856,bottom=.142,hspace=.17)
fig.suptitle('297号左髋单拍对照',fontsize=17,y=.975)
fig.text(.5,.899,'第405至408步、417至418步转速超限。第409步两次左脚接触读数不同。',ha='center',fontsize=11)
a,b,c=ax
for t in ax:
    t.set_xlim(400.6,420.4)
    t.spines[['top','right','left']].set_visible(False)
    t.grid(axis='y',alpha=.18)
    for lo,hi in [(405,408),(417,418)]:
        t.axvspan(lo-.44,hi+.44,color='#fce4d3',lw=0)
    t.axvspan(408.56,409.44,color='#d9e9ff',lw=0)
a.plot(k,series('speed'),'-o',color='#97402d',ms=4)
a.axhline(1,color='#565552',ls='--',lw=1)
a.text(411,1.08,'上限1rad/s',fontsize=10)
a.set(ylim=(0,1.9),ylabel='躯干转速\nrad/s')
for name,key,color in [('左脚','left_bw','#135c85'),('右脚','right_bw','#007a5c')]:
    b.plot(k,series(key)*100,'-o',color=color,ms=4,label=name)
b.legend(frameon=False,ncol=2,loc='upper left')
b.set(ylim=(0,105),ylabel='垂直载荷\n体重百分比')
b.annotate('15.7%',(409,15.731),(407,3.5),arrowprops={'arrowstyle':'->'},fontsize=10)
for y,key in enumerate(['left_fresh','left']):
    c.scatter(k,[y]*len(k),c=np.where(series(key)==1,'#17755a','#bf4318'),s=63)
c.set_yticks([0,1],['刷新后','原评分'])
c.set_xticks(k)
c.set(ylim=(-.55,1.58),xlabel='控制步号')
fig.text(.5,.025,'下图只看左脚。绿色表示检测到接触，橙色表示未检测到。每拍20ms。',ha='center',fontsize=10)
fig.savefig(out/'clock.png',dpi=136)
