"""Plot only saved samples. Recreate with a Chinese font and matplotlib."""
from pathlib import Path
import csv,numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt,font_manager as fm
font=Path('/mnt/c/Windows/Fonts/msyh.ttc')
if font.exists():fm.fontManager.addfont(str(font))
matplotlib.rcParams['font.family']=next(x for x in ['Microsoft YaHei','Noto Sans CJK SC','SimHei'] if x in {f.name for f in fm.fontManager.ttflist})
matplotlib.rcParams['axes.unicode_minus']=False
out=Path(__file__).resolve().parents[2]/'records/reports/rise-turn-at-428'
def read(f):
    with (out/f).open() as h:return list(csv.DictReader(h))
def col(rows,k):return np.array([float(a[k]) for a in rows])
def line(ax,x,y,color,title):
    ax.plot(x,y,marker='o',ms=3.7,color=color,lw=2,label=title)
blue='#12618D';red='#B94125';green='#098075';dark='#26384C'
fig,((a,b),(c,d))=plt.subplots(2,2,figsize=(12.4,7.2),layout='constrained')
fig.suptitle('297号｜交接读数与站稳时的转动',weight='bold',fontsize=17,color=dark)
x=np.arange(3)
p=[r for r in read('readings.csv') if r['world']=='297' and r['k']=='351']
for i,(key,text,color) in enumerate([('solved_head','上一步求解结束',blue),('decision_head','第351步决策',red)]):
    bars=a.bar(x+(i-.5)*.34,col(p,key)*100,.34,color=color,label=text)
    a.bar_label(bars,fmt='%.1f',padding=2)
a.set(xticks=x,xticklabels=['原控制甲','原控制乙','三拍候选'],ylabel='头部载荷（体重百分比）',ylim=(0,18))
a.set_title('第351步的两次读取')
a.legend(ncol=2,frameon=False,loc='upper center')
for role,name,color in [('selected-first','原控制甲',blue),('selected-repeat','原控制乙',red),('head-free','三拍候选',green)]:
    r=[v for v in read('readings.csv') if v['world']=='297' and v['role']==role and 349<=int(v['k'])<=354]
    line(b,col(r,'k'),col(r,'right_knee'),color,name)
b.set(title='右膝目标',xlabel='控制步',ylabel='目标角（rad）')
b.axvline(351,ls=':',color=dark);b.legend(frameon=False,fontsize=9)
r=[v for v in read('peak.csv') if v['world']=='297' and v['role']=='selected-repeat']
t=col(r,'ms')
line(c,t,col(r,'speed'),red,'三轴角速率')
c.axhline(1,ls='--',lw=1.3,color=dark,label='站稳上限')
c.set(title='原控制乙的评分',ylabel='角速率（rad/s）')
c.legend(frameon=False,loc='lower left',fontsize=9)
d.bar(t,col(r,'torque_mNm'),3.4,color=[blue if x>=0 else red for x in col(r,'torque_mNm')])
d.axhline(0,lw=1,color=dark)
d.set(title='原控制乙绕质心的竖轴合力矩',ylabel='约束力矩（mN·m）')
for z in (c,d):
    z.axvline(0,ls=':',lw=1.4,color=dark)
    z.set(xlabel='相对第428步（ms）',xticks=np.arange(-50,41,10))
for z in (a,b,c,d):
    z.spines[['right','top']].set_visible(False);z.grid(axis='y',alpha=.2);z.set_axisbelow(True)
fig.savefig(out/'turn.png',dpi=103)
