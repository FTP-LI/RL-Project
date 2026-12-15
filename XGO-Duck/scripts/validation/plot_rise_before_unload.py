"""Render a comparison from the independently checked tables."""
from pathlib import Path
import csv
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager,FontProperties
font='/mnt/c/Windows/Fonts/msyh.ttc';fontManager.addfont(font)
mpl.rcParams.update({'font.family':FontProperties(fname=font).get_name(),'axes.unicode_minus':False,'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
out=Path(__file__).resolve().parents[2]/'records/reports/rise-before-unload'
def read(file):
    with (out/file).open() as f:return list(csv.DictReader(f))
blue,orange,teal,purple='#175da0','#bd431c','#12785d','#7253a5'

table=read('aligned.csv')
fig,axes=plt.subplots(2,2,figsize=(12.8,7.6),layout='constrained')
for ax,field,title,unit in zip(axes.flat,['left_ankle_target','left_hip_pitch_target','left_hip_pitch_angle','left'],
        ['左踝目标先达到峰值','左髋俯仰目标转向','左髋俯仰实测角','左脚载荷'],['目标角（rad）','目标角（rad）','实测角（rad）','占体重比例（%）']):
    for path,label,c in zip(['reference','A','B'],['历史通过例','右踝对照甲','右踝对照乙'],[blue,orange,teal]):
        rows=[r for r in table if r['path']==path and 0<=int(r['age'])<=44]
        assert len(rows)==45
        y=np.array([float(r[field]) for r in rows])*(100 if field=='left' else 1)
        ax.plot(range(45),y,lw=2,color=c,label=label)
        ix=np.argmax(y[:21]) if field=='left_ankle_target' else 21 if field!='left' else (43 if path=='A' else 42)
        if path!='reference' or field!='left':ax.scatter([ix],[y[ix]],s=36,color=c,zorder=4)
    ax.axvline(21,ls='--',c='#96a3b2',lw=1.3)
    ax.grid(axis='y',alpha=.22);ax.set_xlim(0,44)
    ax.set(xlabel='距站立交接的拍数（每拍20ms）',ylabel=unit)
    ax.set_title(title,loc='left',weight='bold')
axes[0,0].legend(frameon=False,ncol=3,fontsize=10,loc='lower left')
fig.suptitle('677号  /  按各自站立交接时刻对齐',weight='bold',fontsize=16)
fig.savefig(out/'comparison.png',dpi=125);plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(12.8,4.9),layout='constrained',width_ratios=[1.55,1])
ax=axes[0]
a=[t for t in read('turns.csv') if t['rank']=='1' and t['source']!='rise-sagittal-return']
assert len(a)==236
for passed,c in [(False,orange),(True,blue)]:
    x=[int(t['age']) for t in a if (t['stable']=='150')==passed]
    n=np.arange(12,34)
    ax.bar(n+(.18 if passed else -.18),[x.count(i) for i in n],width=.36,color=c,label=('站满' if passed else '未站满')+str(len(x))+'条')
ax.legend(frameon=False);ax.set_xticks(range(12,34,2));ax.set(xlabel='首次转向距交接的拍数',ylabel='轨迹数');ax.grid(axis='y',alpha=.16)
ax.set_title('左髋俯仰目标从增加变为减小',loc='left',weight='bold')
ax=axes[1]
t=read('late.csv');pairs=read('late-pairs.csv')
for n,p in enumerate(['-180','5','10']):
    pts=[r for r in t if r['min_pitch']==p and r['source']!='rise-sagittal-return' and int(r['known'])]
    confirmed=sum(int(r['known_count'])>=2 for r in pairs if r['min_pitch']==p and r['source']!='rise-sagittal-return')
    hits=sum(r['stable']=='150' for r in pts)
    ax.barh(n,len(pts),height=.45,color=teal)
    ax.text(1,n,str(len(pts))+'条',va='center',color='white',weight='bold')
    ax.text(len(pts)+.5,n,f'含{hits}条站满  /  {confirmed}组',va='center',fontsize=10)
ax.set_yticks(range(3),['仅时刻','前倾≥5°','前倾≥10°']);ax.invert_yaxis();ax.set_xlim(0,55)
ax.set_xlabel('确认可改令的轨迹数  /  两遍均覆盖至少2例的组数',fontsize=10)
ax.set_title('第30至33拍首次转向',loc='left',weight='bold')
fig.suptitle('15组历史原控制  /  交接后第12至33拍',weight='bold',fontsize=16)
fig.savefig(out/'selection.png',dpi=125);plt.close(fig)
