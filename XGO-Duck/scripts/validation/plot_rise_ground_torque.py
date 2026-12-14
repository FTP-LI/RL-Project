"""Paired forces at the time of the observed standing rotation."""
from pathlib import Path
import csv,numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt,font_manager as fm
font=Path('/mnt/c/Windows/Fonts/msyh.ttc')
if font.exists():fm.fontManager.addfont(str(font))
matplotlib.rcParams['font.family']=next(x for x in ['Microsoft YaHei','Noto Sans CJK SC','SimHei'] if x in {f.name for f in fm.fontManager.ttflist})
matplotlib.rcParams['axes.unicode_minus']=False

out=Path(__file__).resolve().parents[2]/'records/reports/rise-ground-torque'
rows=list(csv.DictReader((out/'signals.csv').open()))
fig,axes=plt.subplots(3,2,figsize=(11.2,7.6),sharex=True,sharey='row')
fig.subplots_adjust(top=.832,bottom=.115,left=.107,right=.98,wspace=.08,hspace=.23)
fig.suptitle('原位置两遍｜脚底切向力与机身转动',fontsize=16,y=.992)
lines=[]
for col,w in enumerate([439,677]):
    axes[0,col].set_title(str(w)+'号')
    lo,hi=(391,401) if w==439 else (401,416)
    for trial,color in [(1,'#0B6487'),(4,'#D55422')]:
        rr=[r for r in rows if int(r['world'])==w and int(r['trial'])==trial]
        k=np.array([int(r['k'])+float(r['ms'])/20 for r in rr])
        for row,key in enumerate(['vertical','left_Nm','right_Nm']):
            vals=np.array([float(r[key]) for r in rr])
            if row:
                # Sum all five 4 ms solves for each 20 ms interval.
                vals=vals.reshape(-1,5).mean(1)*1000
                x=k[::5]+.5
            else:x=k
            ax=axes[row,col];line,=ax.plot(x,vals,c=color,lw=1.5,label=f'原位置第{trial}遍')
            if col==row==0:lines.append(line)
    for ax in axes[:,col]:
        ax.axhline(0,c='#42424b',ls=':',lw=.9);ax.axvspan(lo,hi,color='#DCF0E9',alpha=.7)
        ax.spines[['top','right']].set_visible(False)
        ax.grid(alpha=.1)
        ax.set(xlim=(380,424),xticks=[380,385,391,396,401,406,411,416,421])
    axes[2,col].set_xlabel('控制步号')
for ax,txt in zip(axes[:,0],['竖直轴转速（rad/s）','左脚力矩（mN·m）','右脚力矩（mN·m）']):ax.set_ylabel(txt)
fig.legend(handles=lines,loc='upper center',bbox_to_anchor=(.5,.944),ncol=2,frameon=False)
fig.text(.5,.012,'绿色为预先选定的比较时段。转速每4ms读取，足底力矩按每拍5次求解取均值。正负号表示方向。',ha='center',fontsize=10)
fig.savefig(out/'force.png',dpi=113)
