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
out=Path(__file__).resolve().parents[2]/'records/reports/rise-early-pair'
def read(file):
    with (out/file).open() as f:return list(csv.DictReader(f))
meta=__import__('json').loads((out/'receipt.json').read_bytes())
stand=np.array(meta['stand'])
tags=['439','677','223','465']
contacts=read("solves.csv")
scores=read('summary.csv')
fig,axes=plt.subplots(4,3,figsize=(13,10.2),sharex='col',gridspec_kw={'width_ratios':[1,1.1,1.1]})
fig.patch.set_facecolor('#f9fbfd')
for i,tag in enumerate(tags):
    a,b,c=axes[i]
    snap=meta['snapshots'][tag];k=snap['clock']
    with np.load(out/(tag+'.npz')) as z:
        for j,color,ls,name in [(0,'#157366','-','原甲'),(3,'#25766b','--','原乙'),(1,'#c4511a','-','限幅甲'),(2,'#d66e30','--','限幅乙')]:
            score=next(v for v in scores if v['tag']==tag and v['arm']==meta['order'][j])
            def full(key):return np.concatenate((z['pre_'+key],z[key][j]))
            q=full('q');vel=full('v');w,x,y,u=q[:,3:7].astype(float).T
            spin=(vel[:,3:6]*np.stack([2*(x*u-w*y),2*(y*u+w*x),1-2*(x*x+y*y)],-1)).sum(-1)
            force=[float(x['right']) for x in contacts if x['tag']==tag and x['arm']==meta['order'][j]]
            assert len(force)==50
            idx=k-175
            a.plot(np.arange(51)*4,np.r_[0,np.cumsum(force)*4],ls=ls,color=color,lw=1.6,marker='.',ms=4,label=name)
            b.plot(np.arange(snap['first'],402)-snap['first'],spin[snap['first']-175:227],ls=ls,color=color,lw=1.6)
            c.plot(np.arange(401,551),np.linalg.norm(vel[-150:,3:6],axis=-1),ls=ls,color=color,lw=1.25,label=name+' '+score['stable'])
    a.axvline(60,color='#51586a',lw=.9,ls=':')
    a.set(xticks=[0,60,100,140,200]);a.set_ylabel(tag+'号　角冲量（mN·m·s）')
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
axes[-1,0].set_xlabel('快照后时间（ms）')
axes[-1,1].set_xlabel('相对接手拍数（0为接手）')
axes[-1,2].set_xlabel('持稳评分步号')
for ax,t in zip(axes[0],['右脚累计角冲量','绕竖直轴转动','连续150拍评分']):ax.set_title(t,pad=9)
fig.suptitle('收紧右髋俯仰目标增量后，机身能停稳吗？',y=.985,fontsize=17)
fig.legend(*axes[0,0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,.95),ncol=4,frameon=False)
fig.text(.5,.89,'左列标出60ms，中列标出快照时刻。右列横线为1rad/s，图例数字为满足全部条件的拍数。',ha='center')
fig.subplots_adjust(top=.824,bottom=.067,left=.08,right=.98,wspace=.30,hspace=.24)
fig.savefig(out/'comparison.png',dpi=120)

plt.close(fig)
fig,axes=plt.subplots(2,2,figsize=(12,7),sharex=True,sharey=True)
fig.patch.set_facecolor('#f9fbfd')
for i,rep in enumerate('ab'):
    rows=[r for r in read("pressure.csv") if r['tag']=='439' and r['rep']==rep]
    def y(key):return np.array([float(r[key]) for r in rows])
    for j,ax in enumerate(axes[i]):
        group=[('left','左脚','#cb521d'),('right','右脚','#008575'),('both','双脚合计','#153459')] if j==0 else [('contact','合力变化','#008575'),('pos','压力中心移动','#945c9f'),('spread','各点受力分布','#cb521d'),('left','左脚合计','#153459')]
        for key,name,color in group:
            z=y('force_x')+y('force_y') if key=='contact' else y('centre_x')+y('centre_y') if key=='pos' else y(key)
            ax.plot(y('ms'),z,color=color,lw=2,label=name)
        ax.axhline(0,lw=1,color='#48585e')
        ax.set_xticks([0,20,60,100,116,140,160,200]);ax.set_xlim(0,200)
        ax.grid(alpha=.15)
        ax.axvline(116,ls=':',color='#81411d',lw=1.4)
        if i==0:ax.legend(ncol=2,frameon=False,fontsize=9,loc='lower left')
        if j==0:ax.set_ylabel('甲乙'[i]+'组　差值（mN·m·s）')
        if i==1:ax.set_xlabel('第360步快照后时间（ms）')
axes[0,0].set_title('哪只脚先改变方向？')
axes[0,1].set_title('左脚变化来自哪里？')
axes[0,0].set_ylim(-1.8,1.02)
fig.suptitle('439号两次配对的累计角冲量差',fontsize=18,y=.978)
fig.text(.5,.893,'每条线都用限幅组减去对应原控制。竖线标出116ms，此时两遍候选左脚的接触点数都为0。',ha='center')
fig.subplots_adjust(top=.8,left=.079,right=.98,bottom=.09,hspace=.13,wspace=.07)
fig.savefig(out/'reversal.png',dpi=125)

plt.close(fig)
fig,axes=plt.subplots(2,2,figsize=(11,5.8),sharex=True,sharey='col')
fig.patch.set_facecolor('#f9fbfd')
for i,rep in enumerate('ab'):
    rows=[r for r in read("pressure.csv") if r['tag']=='439' and r['rep']==rep and 48<=int(r['ms'])<=184]
    for j,key in enumerate(['n','normal']):
        ax=axes[i,j]
        for name,color,label in [('old','#187563','原控制'),('new','#bd4a1e','限幅')]:
            y=[float(r[name+'_'+key]) for r in rows]
            t=[int(r['ms']) for r in rows]
            ax.step([44]+t,[y[0]]+y,color=color,where='pre',lw=1.6,label=label)
            ax.scatter([116],[y[t.index(116)]],color=color,s=29,zorder=4)
        ax.set_xlim(48,182);ax.grid(alpha=.12);ax.axvspan(112,116,color='#ecc15e',alpha=.35)
        ax.set_xticks([60,80,100,116,140,160,180])
        if j==0:ax.set_ylabel('甲乙'[i]+'组　接触点数');ax.set_yticks([0,1,2,3,4]);ax.set_ylim(-.32,4.48)
        else:ax.set_ylabel('法向力合计（N）')
        if i==1:ax.set_xlabel('第360步快照后时间（ms）')
fig.suptitle('439号左脚接触与受力',fontsize=18,y=.97)
fig.legend(*axes[0,0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,.916),frameon=False,ncol=2)
fig.text(.5,.799,'每段台阶为一次4ms求解，色带标出112至116ms。重叠时只看到橙线。',ha='center')
fig.subplots_adjust(top=.746,left=.08,right=.976,bottom=.12,hspace=.15,wspace=.22)
fig.savefig(out/'gap.png',dpi=120)
