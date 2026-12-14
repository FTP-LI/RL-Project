"""Show vertical and total rotation with the same sampling clock."""
from pathlib import Path
import csv,numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt,font_manager as fm
font=Path('/mnt/c/Windows/Fonts/msyh.ttc')
if font.exists():fm.fontManager.addfont(str(font))
matplotlib.rcParams['font.family']=next(x for x in ['Microsoft YaHei','Noto Sans CJK SC','SimHei'] if x in {f.name for f in fm.fontManager.ttflist})
matplotlib.rcParams['axes.unicode_minus']=False

out=Path(__file__).resolve().parents[2]/'records/reports/rise-rotation-window'
rows=list(csv.DictReader((out/'aligned.csv').open()))
fig,axes=plt.subplots(2,2,figsize=(11.6,6.3),sharex=True,sharey='row')
fig.subplots_adjust(top=.805,bottom=.14,left=.082,right=.985,wspace=.09,hspace=.21)
fig.suptitle('第401步开始评分时，机身还在转吗？',fontsize=16,y=.988)
lines=[]
for col,w in enumerate([439,677]):
    axes[0,col].set_title(str(w)+'号')
    for i,color,style in [(1,'#827484','--'),(4,'#887040',':'),(2,'#09668C','-'),(3,'#D15222','-')]:
        rr=[r for r in rows if int(r['world'])==w and int(r['trial'])==i and 384<=int(r['k'])<=423]
        k=np.array([int(r['k']) for r in rr])
        for row,key in enumerate(['vertical','total']):
            y=np.abs([float(r[key]) for r in rr])
            ax=axes[row,col]
            line,=ax.plot(k,y,color=color,lw=1.8,ls=style,label=('原位置' if i in (1,4) else '移近')+'第'+str(i)+'遍')
            if col==row==0:lines.append(line)
            if i in (2,3) and any((k>=401)&(y>1)):
                j=np.flatnonzero((k>=401)&(y>1))[0]
                ax.scatter(k[j],y[j],s=32,color=color,zorder=6)
                ax.annotate(str(k[j]),(k[j],y[j]),xytext=(7 if i==2 else 7,9 if i==2 else -17),textcoords='offset points',color=color,fontsize=9)
    for ax in axes[:,col]:
        ax.axhline(1,ls='--',c='#505868',lw=1)
        ax.axvspan(401,423,color='#DCF0E9',alpha=.6)
        ax.spines[['top','right']].set_visible(False)
        ax.grid(alpha=.12)
        ax.set(xlim=(384,423),xticks=[385,390,395,401,405,410,415,420],ylim=(0,None))
    axes[1,col].set_xlabel('控制步号')
axes[0,0].set_ylabel('竖直轴分量绝对值（rad/s）')
axes[1,0].set_ylabel('总角速度（rad/s）')
fig.legend(handles=lines,loc='upper center',bbox_to_anchor=(.5,.937),ncol=4,frameon=False)
fig.text(.5,.016,'浅绿色区域从评分首拍开始。圆点标出移近原点后各遍在评分期首次超过1rad/s的时刻。评分看下排。',ha='center',fontsize=10)
fig.savefig(out/'rotation.png',dpi=115)
