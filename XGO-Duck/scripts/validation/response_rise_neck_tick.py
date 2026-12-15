"""Plot archived observations. No physics or device I/O."""
from pathlib import Path
import csv
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager,FontProperties
font='/mnt/c/Windows/Fonts/msyh.ttc';fontManager.addfont(font)
mpl.rcParams.update({'font.family':FontProperties(fname=font).get_name(),'axes.unicode_minus':False,'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
out=Path(__file__).resolve().parents[2]/'records/reports/rise-neck-tick'
def read(name):
    with (out/name).open() as f:return list(csv.DictReader(f))
neck=read('neck.csv');geo=read('geometry.csv')
fig,axes=plt.subplots(1,2,figsize=(11,4.8))
a,b=axes
for i,(key,name,c) in enumerate([('297-low','297号低载','#236487'),('297-high','297号高载','#bc4d31'),('439','439号','#008579')]):
    for rep in 'ab':
        series=[[r for r in neck if r['tag']==key and r['arm']==arm+'-'+rep] for arm in ['original','alternate']]
        val=[1000*(float(x['angle'])-float(y['angle'])) for y,x in zip(*series)]
        a.plot(range(0,61,4),[0]+val,color=c,lw=1.8,ls='-' if rep=='a' else '--',label=name if rep=='a' else None)
        row=next(r for r in geo if r['tag']==key and r['ms']=='40' and r['rep']==rep)
        x=i*2.7+(-.46 if rep=='a' else .46)
        up=0.;down=0.
        for field,cat,cc in [('base_um','机身升降','#206294'),('rotation_um','躯干转动','#e29733'),('neck_um','颈部俯仰','#0e8471'),('others_um','其余关节','#8d6c9b')]:
            delta=float(row[field])
            b.bar(x,delta,bottom=up if delta>0 else down,color=cc,width=.85,label=cat if i==0 and rep=='a' else None)
            if delta>0:up+=delta
            else:down+=delta
        b.text(x,up+1.5 if up>down*-1 else down-3.4,('甲' if rep=='a' else '乙'),ha='center',fontsize=10)
a.set(xticks=range(0,61,10),xlabel='首次调整后时间（ms）',ylabel='实测颈角差（毫弧度）',xlim=(0,60))
b.set(xticks=[0,2.7,5.4],xticklabels=['297号低载','297号高载','439号'],ylim=(-30,52),ylabel='40ms时头部间隙差（微米）')
for ax in axes:
    ax.axhline(0,color='#52616e',ls=':',lw=1)
    ax.legend(loc='upper center',bbox_to_anchor=(.5,1.16),ncol=4,fontsize=9,frameon=False,columnspacing=.9,handlelength=1.3)
    ax.grid(axis='y',alpha=.14)
fig.suptitle('颈角与头部间隙变化（候选减原控制）',fontweight='bold',fontsize=15)
fig.subplots_adjust(left=.075,bottom=.14,top=.77,right=.98,wspace=.25)
fig.savefig(out/'response.png',dpi=120)
