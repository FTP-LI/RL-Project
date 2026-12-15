"""Draw the earlier spin separately from late left-knee memory changes."""
from pathlib import Path
import csv
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager,FontProperties
font='/mnt/c/Windows/Fonts/msyh.ttc';fontManager.addfont(font)
mpl.rcParams.update({'font.family':FontProperties(fname=font).get_name(),'axes.unicode_minus':False,'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
out=Path(__file__).resolve().parents[2]/'records/reports/rise-left-knee-blend'
def read(file):
    with (out/file).open() as f:return list(csv.DictReader(f))
meta=__import__('json').loads((out/'receipt.json').read_bytes())
stand=np.array(meta['stand'])
tags=['439','677','297','465']
scores=read('summary.csv')
fig,axes=plt.subplots(4,3,figsize=(13,10.2),sharex='col',gridspec_kw={'width_ratios':[1,1.1,1.1]})
fig.patch.set_facecolor('#f9fbfd')
for i,tag in enumerate(tags):
    a,b,c=axes[i]
    snap=meta['snapshots'][tag];k=snap['clock']
    with np.load(out/(tag+'.npz')) as z:
        for j,color,ls,name in [(0,'#157366','-','原甲'),(3,'#25766b','--','原乙'),(1,'#c4511a','-','中点甲'),(2,'#d66e30','--','中点乙')]:
            score=next(v for v in scores if v['tag']==tag and v['arm']==meta['order'][j])
            def full(key):return np.concatenate((z['pre_'+key],z[key][j]))
            q=full('q');vel=full('v');w,x,y,u=q[:,3:7].astype(float).T
            spin=(vel[:,3:6]*np.stack([2*(x*u-w*y),2*(y*u+w*x),1-2*(x*x+y*y)],-1)).sum(-1)
            dp=full('received')[:,0]-full('prev')[:-1,0]
            idx=k-175
            a.plot(range(-3,9),dp[idx-3:idx+9],ls=ls,color=color,lw=1.6,marker='.',ms=4,label=name)
            b.plot(np.arange(snap['first'],402)-snap['first'],spin[snap['first']-175:227],ls=ls,color=color,lw=1.6)
            c.plot(np.arange(401,551),np.linalg.norm(vel[-150:,3:6],axis=-1),ls=ls,color=color,lw=1.25,label=name+' '+score['stable'])
    a.axvline(0,color='#51586a',lw=.9,ls=':')
    a.set(ylim=(-.048,.048),xticks=[-3,0,2,4,6,8]);a.set_ylabel(tag+'号　实发增量（rad）')
    b.axvline(k-snap['first'],color='#51586a',lw=1,ls=':')
    b.set_ylabel('竖直轴转速（rad/s）')
    b.set_xticks([0,7,14,21,28,35,42]);b.set_xlim(0,51)
    c.axhline(1,color='#745d2d',lw=1,ls=':');c.set_ylabel('三轴合成转速（rad/s）')
    c.set_xticks([401,450,500,550]);c.set_xlim(401,550)
    c.legend(ncol=2,loc='upper right',frameon=True,fontsize=8.5,handlelength=1.5,columnspacing=.8)
    for ax in (a,b,c):
        ax.grid(alpha=.17)
        ax.tick_params(labelsize=9)
        for s in ['bottom','left']:ax.spines[s].set_color('#abb2bb')
axes[-1,0].set_xlabel('相对改动拍数（0为切换）')
axes[-1,1].set_xlabel('相对接手拍数（0为接手）')
axes[-1,2].set_xlabel('持稳评分步号')
for ax,t in zip(axes[0],['左髋偏航目标','绕竖直轴转动','连续150拍评分']):ax.set_title(t,pad=9)
fig.suptitle('只调整一次左膝历史输入，机身能停稳吗？',y=.985,fontsize=17)
fig.legend(*axes[0,0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,.95),ncol=4,frameon=False)
fig.text(.5,.89,'左、中两列竖线为改动时刻。右列横线为1rad/s，图例数字为满足全部条件的拍数。',ha='center')
fig.subplots_adjust(top=.824,bottom=.067,left=.08,right=.98,wspace=.30,hspace=.24)
fig.savefig(out/'comparison.png',dpi=120)
