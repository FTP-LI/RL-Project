"""Show the transfer time, speed trajectory and final hold without joining different branches."""
from pathlib import Path
import csv,numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt,font_manager as fm
font=Path('/mnt/c/Windows/Fonts/msyh.ttc')
if font.exists():fm.fontManager.addfont(str(font))
matplotlib.rcParams['font.family']=next(x for x in ['Microsoft YaHei','Noto Sans CJK SC','SimHei'] if x in {f.name for f in fm.fontManager.ttflist})
matplotlib.rcParams['axes.unicode_minus']=False

out=Path(__file__).resolve().parents[2]/'records/reports/rise-pitch-repeat'
def get(name):return list(csv.DictReader((out/name).open()))
rows=get('motion.csv')
roles=[f'{role}-{p}' for p in range(1,5) for role in ['original','pitch']]
table={r:[x for x in rows if x['role']==r] for r in roles}
def col(r,key):return np.array([float(x[key]) for x in table[r]])
fig,axes=plt.subplots(2,2,figsize=(12.2,7.7),gridspec_kw=dict(height_ratios=[1,1.48],width_ratios=[1,1.38]))
fig.subplots_adjust(top=.841,bottom=.113,left=.1,right=.957,wspace=.247,hspace=.43)
fig.suptitle('297号同一快照的四对重复试验',fontsize=17,y=.978)
colors=['#175a85','#bf4c23']
for j,label in enumerate(['原控制','左髋单拍']):
    fig.text(.417+j*.142,.902,'━  '+label,ha='center',color=colors[j],fontsize=12)
a,b=axes[0]
for idx,r in enumerate(roles):
    k=col(r,'k')
    a.plot((k[:7]-k[0])*20,col(r,'angle')[:7],color=colors[idx%2],marker='o',ms=3,alpha=.72)
    b.plot(k,col(r,'speed'),color=colors[idx%2],alpha=.72,lw=1.15)
a.set(xlabel='修改后时间（ms）',ylabel='左髋实测角（rad）',xticks=range(0,121,20))
b.set(xlabel='控制步号',ylabel='躯干转速（rad/s）',xlim=(394,456))
b.axhline(1,color='#222',ls='--',lw=.9)
a.set_title('前120ms的关节响应',fontsize=12,loc='left')
b.set_title('评分起点前后的转速',fontsize=12,loc='left')
for ax in [a,b]:
    ax.spines[['right','top']].set_visible(False)
    ax.grid(alpha=.13)
c,d=axes[1]
tags=[]
for i,r in enumerate(roles):
    good=col(r,'stable')[-150:].astype(int)
    count=good.sum()
    c.barh(i,count,color=colors[i%2],height=.63)
    c.text(count+3,i,str(count),va='center')
    d.barh(i,150,left=400.5,height=.64,color='#edd9cc')
    change=np.diff(np.r_[0,good,0])
    for lo,hi in zip(np.where(change==1)[0],np.where(change==-1)[0]):
        d.barh(i,hi-lo,left=400.5+lo,height=.64,color='#17806a')
    tags.append('第'+str(i//2+1)+'对'+['原控制','候选'][i%2])
c.set_yticks(range(8),tags)
d.set_yticks([])
for ax in (c,d):
    ax.set_ylim(7.6,-.6)
    ax.spines[['right','top','left']].set_visible(False)
    ax.tick_params(axis='y',length=0)
    ax.grid(axis='x',alpha=.16)
    for x in [1.5,3.5,5.5]:ax.axhline(x,color='#ccc',lw=.7)
c.set(xlim=(0,173),xticks=[0,50,100,150],xlabel='末段150拍中的合格拍数')
d.set(xlim=(400.5,550.5),xticks=[401,430,460,490,520,550],xlabel='控制步号')
c.set_title('合格拍数',loc='left',fontsize=12)
d.set_title('逐拍评分',loc='left',fontsize=12)
fig.text(.5,.019,'右下图绿色表示合格，浅棕色表示失分。每拍20ms，同一初态重复4对。',ha='center',fontsize=10)
fig.savefig(out/'repeat.png',dpi=132)
