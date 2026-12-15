"""Compare per-scene envelopes, without pooling the two controllers."""
from pathlib import Path
import csv
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager,FontProperties
font='/mnt/c/Windows/Fonts/msyh.ttc';fontManager.addfont(font)
mpl.rcParams.update({'font.family':FontProperties(fname=font).get_name(),'axes.unicode_minus':False,'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
out=Path(__file__).resolve().parents[2]/'records/reports/rise-spin-reversal'
def read(name):
    with (out/(name+'.csv')).open() as f:return list(csv.DictReader(f))
turn=read('turn');feet=read('feet');joints=read('joints');terms=read('terms')
x=np.arange(-5,11)
fig,axes=plt.subplots(3,2,figsize=(12,9.3),layout='constrained')
for ax in axes.flat:
    ax.axvline(0,color='#47575b',ls=':',lw=1.1)
    ax.axvspan(5,6,color='#cddce1',alpha=.44)
    ax.axhline(0,color='#8eaba4',lw=.85)
    ax.grid(axis='y',color='#e4ebea')
    ax.set_xticks([-5,-3,0,2,5,6,8,10])
    ax.set_xlim(-5,10)
for j,(tag,col) in enumerate([('439','#b34819'),('677','#185789')]):
    for i,(data,field,title) in enumerate([(turn,'wz','躯干绕世界竖直轴转速（rad/s）'),(turn,'total','合力矩（mN·m）'),
            (feet,'forward_N','右脚前向水平力（N）'),(feet,'moment','右脚力矩（mN·m）'),
            (joints,'command','右膝目标角（rad）'),(joints,'rate','右膝实测角速度（rad/s）')]):
        ax=axes.flat[i]
        low=[];high=[]
        for rel in x:
            rows=[r for r in data if int(r['rel'])==rel]
            if data is joints:
                a,=[r for r in rows if r['field']==field and r['joint']=='right_knee']
                lo,hi=float(a['low'+tag]),float(a['high'+tag])
            else:
                v=[float(r[field]) for r in rows if r['tag']==tag and r.get('foot','right')=='right']
                assert len(v)==4
                lo,hi=min(v),max(v)
            low.append(lo);high.append(hi)
        ax.fill_between(x,low,high,color=col,alpha=.20)
        ax.plot(x,low,color=col,lw=1.9,label=tag+'号')
        ax.plot(x,high,color=col,lw=1.25)
        ax.set_title(title,fontsize=12)
axes[0,0].legend(frameon=False,loc='lower left')
for ax in axes[2]:ax.set_xlabel('相对反转拍数（每拍20ms）')
fig.suptitle('躯干反转前后 · 各场景四遍的取值范围',fontsize=16)
fig.savefig(out/'reversal.png',dpi=120,facecolor='white')
