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
out=Path(__file__).resolve().parents[2]/'records/reports/rise-spin-steps'
def read(file):
    with (out/file).open() as f:return list(csv.DictReader(f))
blue,orange,teal,purple='#175da0','#bd431c','#12785d','#7253a5'
fig,ax=plt.subplots(2,2,figsize=(14,8))
fig.subplots_adjust(left=.08,right=.97,top=.85,bottom=.13,hspace=.46,wspace=.23)
fig.text(.08,.944,'677号  /  同一右膝指令的四遍重放',fontsize=19,color='#163954')
fig.text(.08,.90,'上排比较同组候选甲乙，横轴从第356步发令开始。下排每条线或每行代表一遍，均按第401至550步评分。',fontsize=12)
for a in ax.flat:
    a.grid(axis='y',color='#dfe7ef',lw=.8);a.set_axisbelow(True)
for j,col,lab in [(1,blue,'第一组'),(2,orange,'第二组')]:
    sel=[r for r in read('solver.csv') if r['one']==f'{j}-probe-a' and r['two']==f'{j}-probe-b']
    for i,(field,scale,label,edge) in enumerate([('load',100,'双脚中较大的载荷差（体重%）',1.),('omega',1,'角速度向量差的模长（rad/s）',.02)]):
        a=ax[0,i]
        x=np.array([int(r['ms']) for r in sel]);y=scale*np.array([float(r[field]) for r in sel])
        first=np.flatnonzero(y>=edge)[0]
        a.semilogy(x,np.maximum(y,edge*.001),color=col,label=f'{lab}  {x[first]}ms',lw=1.65)
        a.scatter(x[first],y[first],s=50,color=col,edgecolor='white',zorder=4)
        a.set_xlim(0,305);a.set_xlabel('求解结束时刻（ms）');a.set_title(label,loc='left')
        if j==2:
            a.axhline(edge,lw=1.2,color='#526676',ls='--');a.legend(loc='lower right',fontsize=9)
a=ax[1,0];a.set_title('绕竖直方向的转速分量（rad/s）',loc='left')
colors=[blue,teal,orange,purple];names=['第一组甲','第一组乙','第二组甲','第二组乙']
arms=['1-probe-a','1-probe-b','2-probe-a','2-probe-b']
data=np.load(out/'677.npz')
from core_rise_first_hundred import limits
for n,(key,c) in enumerate(zip(arms,colors)):
    series=[r for r in read('timeline.csv') if r['arm']==key and 388<=int(r['k'])<=410]
    a.plot([int(r['k']) for r in series],[float(r['spin']) for r in series],color=c,label=names[n],lw=1.9)
a.axvspan(401,402,color='#f9e8c5',zorder=-1);a.set_xticks([388,392,396,401,405,410]);a.set_xlabel('控制步')
a.legend(ncol=2,fontsize=9,loc='lower right')
from verify_rise_spin_steps import scores
a=ax[1,1];a.set_title('每一拍的站稳判定',loc='left')
sc=read('scores.csv')
for n,j in enumerate([1,2,5,6]):
    good=np.logical_and.reduce(list(scores(data['q'][j],data['v'][j],data['feet'][j]).values()))[-150:]
    assert good.sum()==int(sc[j]['stable'])
    for t,ok in enumerate(good):
        a.broken_barh([(401+t,1)],(3-n-.31,.62),color=teal if ok else '#e19260',linewidth=0)
a.set_xlim(401,551);a.set_xticks([401,430,460,490,520,550]);a.set_yticks([3,2,1,0],[names[n]+'   '+sc[j]['stable'] for n,j in enumerate([1,2,5,6])])
a.set_xlabel('控制步    绿色为通过，橙色为失分')
fig.text(.08,.027,'上排使用对数纵轴。虚线分别为体重的1%和0.02rad/s，圆点为首次达到该值。左下浅黄色为最初两个评分时刻。',fontsize=11,color='#304968')
fig.savefig(out/'comparison.png',dpi=112)
