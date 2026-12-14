"""Read only archived groups. Plot the original wait and the geometry failure separately."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt,font_manager as fm
font=Path('/mnt/c/Windows/Fonts/msyh.ttc')
if font.exists():fm.fontManager.addfont(str(font))
matplotlib.rcParams['font.family']=next(x for x in ['Microsoft YaHei','Noto Sans CJK SC','SimHei'] if x in {f.name for f in fm.fontManager.ttflist})
base=Path(__file__).resolve().parents[2]/'records/reports'
def table(f):
    with f.open() as src:return list(csv.DictReader(src))
A='#006d7a';B='#b04b0a'
def style(ax):
    ax.spines[['top','right']].set_visible(False)
    ax.grid(alpha=.13)
dest=base/'rise-after-hold'
series=table(dest/'ticks.csv');spin=table(dest/'axes.csv');events=table(dest/'events.csv')
with np.load(base/'rise-knee-balance/solver.npz') as z: loads=z['solved']
with np.load(base/'rise-knee-balance/handoff-traces.npz') as z: worlds=z['worlds'].tolist()
colors=['#26629b','#b96a27','#008263']
fig,axes=plt.subplots(4,3,layout='constrained',figsize=(12.4,9),sharex=True,sharey='row')
for j,w in enumerate([346,439,677]):
    axes[0,j].set_title(f'{w}号  ·  '+('候选站稳' if j==0 else '候选失稳'),fontsize=12)
    for i,(role,label) in enumerate(zip(['selected-first','selected-repeat','knee-balance'],['原控制甲','原控制乙','双膝对照'])):
        def grab(items):return [r for r in items if r['role']==role and int(r['world'])==w and int(r.get('ms',0))<=1000]
        data=grab(series);rot=grab(spin);e=grab(events)[0]
        ms=[int(r['ms']) for r in data]
        assert ms==list(range(0,1001,20))
        for p,key in enumerate(['vertical','left','right','head']):
            ys=[float(r[key]) for r in (rot if p==0 else data)]
            times=ms
            if p:
                t0=(int(e['k'])-341)*5-1
                ys=loads[i,t0:t0+251,worlds.index(w),[0,1,2,0][p]];times=np.arange(251)*4
            axes[p,j].plot(times,ys,['-','--','-'][i],lw=1.85 if i==2 else 1.25,color=colors[i],label=label,alpha=1 if i==2 else .8)
            if p and i==2 and e[key+'_20'] and int(e[key+'_20'])<=1000:
                t=int(e[key+'_20'])
                axes[p,j].axvline(t,color='#9e2a32',lw=1,ls=':')
                axes[p,j].text(t-12,.94,f'{t}ms',fontsize=9,color='#9e2a32',va='top',ha='right',transform=axes[p,j].get_xaxis_transform())
    for p,ax in enumerate(axes[:,j]):
        style(ax);ax.set_xlim(0,1000)
        if p<3:ax.axhline(-1 if p==0 else .10,color='grey',lw=.8,ls='--')
        if j==0:ax.set_ylabel(['竖直轴转速 (rad/s)','左脚载荷 / 体重','右脚载荷 / 体重','头部载荷 / 体重'][p])
    axes[-1,j].set_xlabel('距首次暂缓屈膝 (ms)')
axes[3,0].legend(loc='upper left',frameon=False)
fig.suptitle('暂缓屈膝后的转动与支撑',fontsize=14)
fig.savefig(dest/'support.png',dpi=135)
