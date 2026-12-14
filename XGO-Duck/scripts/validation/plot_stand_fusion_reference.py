"""Separate missed contacts from false contacts at handoff."""
from pathlib import Path
import csv,numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt,font_manager as fm
font=Path('/mnt/c/Windows/Fonts/msyh.ttc')
if font.exists():fm.fontManager.addfont(str(font))
matplotlib.rcParams['font.family']=next(x for x in ['Microsoft YaHei','Noto Sans CJK SC','SimHei'] if x in {f.name for f in fm.fontManager.ttflist})
matplotlib.rcParams['axes.unicode_minus']=False
out=Path(__file__).resolve().parents[2]/'records/reports/stand-fusion-reference'
with (out/'frames.csv').open() as f:data=list(csv.DictReader(f))
with (out/'summary.csv').open() as f:stats=[r for r in csv.DictReader(f) if r['scope']=='through_entry']
fig,(ax,b)=plt.subplots(1,2,figsize=(10.5,4.4),dpi=115,gridspec_kw={'width_ratios':[1.28,1]})
for key,color,name in [('direct','#444b59','真值方向'),('dt10','#b04b2f','10ms'),('dt20','#147669','20ms')]:
    r=[x for x in data if x['case']==key and x['role']=='selected-first' and x['world']=='297' and 346<=int(x['k'])<=353]
    ax.plot([int(x['k']) for x in r],[float(x['gap_um']) for x in r],marker='o',ms=4,color=color,label=name)
ax.axhline(0,lw=1,color='black',ls='--')
ax.axvline(351,color='#7e8b9b',lw=.9,ls=':')
ax.set_title('297号原控制甲的头部间隙',pad=12);ax.set_xlabel('控制步号')
ax.set_ylabel('间隙（μm）');ax.legend(ncol=3,loc='upper center',fontsize=9,frameon=False)
ax.set_xticks([346,348,350,351,353]);ax.set_ylim(-145,178)
ys=np.arange(5)
for i,(key,n,color) in enumerate([('missed','漏报','#b04b2f'),('false_contact','误报','#256da0')]):
    y=ys+(i-.5)*.33
    values=[int(z[key]) for z in stats]
    b.barh(y,values,height=.29,label=n,color=color)
    for pos,v in zip(y,values):b.text(v+.35,pos,str(v),va='center',fontsize=10)
b.set(xlim=(0,25),ylim=(4.6,-1),yticks=ys,yticklabels=['真值方向','4ms','10ms','20ms','隔次重复'])
b.set_xlabel('控制拍数');b.set_title('交接窗口内的误判',pad=12)
b.legend(loc='upper right',ncol=2,frameon=False,fontsize=9)
for pane in (ax,b):pane.spines[['top','right']].set_visible(False)
fig.subplots_adjust(left=.09,right=.975,bottom=.23,top=.87,wspace=.36)
fig.text(.5,.04,'各组均使用刻度化关节角。右图有39拍接触、23拍离地。隔次重复组每10ms回包，每20ms才有新惯性读数。',ha='center',fontsize=10)
fig.savefig(out/'fusion.png')
