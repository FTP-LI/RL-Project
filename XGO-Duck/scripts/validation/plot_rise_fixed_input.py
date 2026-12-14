"""Compare right-foot loads under identical recorded inputs."""
from pathlib import Path
import csv,numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt,font_manager as fm
font=Path('/mnt/c/Windows/Fonts/msyh.ttc')
if font.exists():fm.fontManager.addfont(str(font))
matplotlib.rcParams['font.family']=next(x for x in ['Microsoft YaHei','Noto Sans CJK SC','SimHei'] if x in {f.name for f in fm.fontManager.ttflist})
matplotlib.rcParams['axes.unicode_minus']=False
out=Path(__file__).resolve().parents[2]/'records/reports/rise-fixed-input'
def read(name):
    with (out/name).open() as f:return list(csv.DictReader(f))

r=read('samples.csv')
fig,ax=plt.subplots(3,2,figsize=(11.6,6.8))
for i,w in enumerate([297,439,677]):
    batch=[a for a in r if int(a['world'])==w]
    def v(key):return np.array([float(a[key]) for a in batch])
    left,right=ax[i]
    left.semilogy(v('end_ms'),np.maximum(1e-10,v('angular_delta')),color='#225084',lw=1.6)
    left.axhline(.01,c='#7b3e37',ls=':',lw=1)
    left.set(xlim=(0,620),xticks=[0,100,200,300,400,500,600],ylim=(1e-10,2),yticks=[1e-9,1e-6,1e-3,1])
    left.set_ylabel(str(w)+'号',rotation=0,labelpad=19,va='center')
    for key,c,mark,label in [('right_a','#17755a','o','原控制甲输入重放一'),('right_b','#b04622','x','原控制甲输入重放二')]:
        right.plot(v('start_ms'),v(key),c=c,ls='-' if mark=='o' else '--',marker=mark,ms=4,markerfacecolor='none',lw=1.3,label=label)
    right.axhline(.1,c='#65686a',ls=':',lw=1)
    right.axvspan(560,580,color='#eee6cc',alpha=.55)
    right.set(xlim=(400,620),ylim=(0,v('right_a')[100:].max()*1.1+.12))
    right.set_ylim(0,max(.25,max(v(k)[100:].max() for k in ['right_a','right_b'])*1.12))
for a in ax.flat:
    a.spines[['right','top']].set_visible(False)
    a.grid(alpha=.12)
ax[0,0].set_title('躯干角速度逐轴最大差（rad/s）')
ax[0,1].set_title('右脚法向载荷占体重比例')
ax[-1,0].set_xlabel('本次求解结束时刻（ms）')
ax[-1,1].set_xlabel('本次求解起始时刻（ms）')
fig.legend(*ax[0,1].get_legend_handles_labels(),loc='upper center',ncol=2,frameon=False)
fig.subplots_adjust(left=.11,right=.98,bottom=.16,top=.86,wspace=.21,hspace=.35)
fig.text(.5,.015,'从第175步开始计时。左图采用对数刻度，虚线为0.01rad/s。右图虚线为体重的10%，阴影为第204步的5次求解。',ha='center')
fig.savefig(out/'loads.png',dpi=115)
