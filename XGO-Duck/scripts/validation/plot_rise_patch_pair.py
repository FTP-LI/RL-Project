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
out=Path(__file__).resolve().parents[2]/'records/reports/rise-patch-pair'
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
fig.suptitle('减小右踝下调量后，机身能停稳吗？',y=.985,fontsize=17)
fig.legend(*axes[0,0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,.95),ncol=4,frameon=False)
fig.text(.5,.89,'左列标出60ms，中列标出快照时刻。右列横线为1rad/s，图例数字为满足全部条件的拍数。',ha='center')
fig.subplots_adjust(top=.824,bottom=.067,left=.08,right=.98,wspace=.30,hspace=.24)
fig.savefig(out/'comparison.png',dpi=120)

plt.close(fig)
cross=read('cross.csv')
fig,axes=plt.subplots(1,3,figsize=(13,5.9))
fig.patch.set_facecolor('#fbfbf9')
for col,(ax,key,title) in enumerate(zip(axes,['front_ms','spin200','good'],['前200ms前掌有力时间（ms）','200ms竖直转速绝对值（rad/s）','连续评分期合格拍数（满分150）'])):
    for h,tag in enumerate(['439','677','223','465']):
        orig=[float(r[key]) for r in cross if r['tag']==tag and r['arm'].startswith('original')]
        y=6-2*h
        ax.axhspan(y-.72,y+.72,color='#eef2f4',alpha=.62)
        ax.plot([min(orig),max(orig)],[y,y],lw=9,color='#bfcdd8',solid_capstyle='round',label='四遍原控制范围' if h==0 else None)
        for j,group,label,color in [(0,'hip','右髋候选','#17657d'),(1,'ankle','右踝候选','#ba5318')]:
            f=[r for r in cross if r['tag']==tag and r['test']==group and r['arm'].startswith('alternate')]
            for i,row in enumerate(f):
                ax.scatter(float(row[key]),y+(.33 if j==0 else -.33)+(.074 if not i else -.074),
                    color=color,marker='o' if i==0 else '^',edgecolors='white',linewidth=.6,s=55,zorder=4,
                    label=label+'甲乙'[i] if h==0 else None)
        ax.set_title(title,fontsize=12,pad=12)
    ax.set_yticks([6,4,2,0],['439号','677号','223号','465号'])
    ax.grid(axis='x',alpha=.18);ax.set_ylim(-.95,6.95)
    if key=='good':ax.set_xlim(-12,162);ax.set_xticks([0,50,100,150])
fig.suptitle('两次单项对照与原控制的重复范围',fontsize=18,y=.98)
fig.text(.5,.874,'每行使用同一份快照。465号两次都未触发，用于查看自然波动。灰线缩成点表示四遍原控制取值相同。',ha='center')
fig.legend(*axes[0].get_legend_handles_labels(),ncol=5,loc='lower center',frameon=False,bbox_to_anchor=(.5,.006))
fig.subplots_adjust(left=.07,right=.98,bottom=.158,top=.75,wspace=.26)
fig.savefig(out/'repeat.png',dpi=120)

plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(12.6,6.2))
fig.patch.set_facecolor('#fbfbf9')
for ax,file,title in zip(axes,['recovery.csv','history.csv'],['本轮与上轮　4个编号，共32条','较早的6组记录　8个编号，共48条']):
    rows=read(file)
    ax.axhline(0,lw=1.25,color='#5b6870')
    for status,color,marker,name in [(True,'#12796a','o','连续150拍通过'),(False,'#b1481e','x','未满150拍')]:
        table=[r for r in rows if (int(r['stable'])==150)==status]
        ax.scatter([float(r['angle30']) for r in table],[float(r['delta']) for r in table],c=color,
             marker=marker,s=52,alpha=.79,label=name)
    ax.set_title(title,pad=10)
    ax.set_xlabel('第30拍前向轴仰角（°）')
    ax.grid(alpha=.16)
    if file=='history.csv':
        for label,role,num,offset in [('439号通过','support-a','439',(-64,-45)),('352号未通过','selected-repeat','352',(16,-8)),('跨入评分期','support-a','352',(-57,55))]:
            row=next(r for r in rows if r['role']==role and r['world']==num)
            ax.annotate(label,(float(row['angle30']),float(row['delta'])),xytext=offset,textcoords='offset points',
                       arrowprops=dict(arrowstyle='-',color='#5b6870'),fontsize=10)
        y=[float(r['delta']) for r in rows]
        ax.set_ylim(min(y)-2,max(y)+2)
    else:
        for label,tag,offset in [('439号','439',(-14,40)),('677号','677',(16,-12)),('223号','223',(20,-1)),('465号','465',(-32,36))]:
            row=next(r for r in rows if r['tag']==tag and r['arm']=='original-a')
            ax.annotate(label,(float(row['angle30']),float(row['delta'])),xytext=offset,textcoords='offset points',arrowprops=dict(arrowstyle='-',color='#5b6870'),fontsize=10)
        ax.set_ylim(-4,4.5)
axes[0].set_ylabel('第35拍减第30拍的仰角变化（°）')
fig.suptitle('向上抬就能站稳吗？',fontsize=18,y=.978)
fig.text(.5,.885,'站立接手记为第0拍。横线上方表示前端抬高，下方表示前端降低。两图坐标范围不同，重叠的点表示数值接近。',ha='center')
fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=2,frameon=False,bbox_to_anchor=(.5,.012))
fig.subplots_adjust(top=.77,bottom=.19,left=.073,right=.982,wspace=.16)
fig.savefig(out/'direction.png',dpi=120)
