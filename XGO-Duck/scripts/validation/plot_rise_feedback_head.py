"""Match original geometry and fixed sequences before reviewing the pulse."""
from pathlib import Path
import csv
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager,FontProperties
font='/mnt/c/Windows/Fonts/msyh.ttc';fontManager.addfont(font)
mpl.rcParams.update({'font.family':FontProperties(fname=font).get_name(),'axes.unicode_minus':False,'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
out=Path(__file__).resolve().parents[2]/'records/reports/rise-feedback-head'
def read(file):
    with (out/file).open() as f:return list(csv.DictReader(f))
blue,orange,teal,purple='#175da0','#bd431c','#12785d','#7253a5'
f,axes=plt.subplots(2,2,figsize=(12.6,7.4))
f.subplots_adjust(left=.09,right=.96,top=.795,bottom=.13,hspace=.46,wspace=.25)
f.text(.057,.92,'首次受力分歧    |    同一个最低点，两种接触变化',size=18,color='#162f47',weight='bold')
f.text(.057,.858,'上排显示分歧时的GPU接触点数量，下排显示分歧前乙减甲的高度差。两组对齐到各自较早接手的时刻。',size=11,color='#475968')
data=read('geometry.csv');effects=read('diff.csv')
for j,(tag,at) in enumerate([('297',-68),('677',-100)]):
    a,b=axes[:,j]
    rr=[r for r in data if r['tag']==tag and int(r['ms'])==at]
    for i,(k,col,label) in enumerate([('count',blue,'原位'),('shift_count',teal,'水平平移后')]):
        rect=a.bar(np.arange(2)+.16*(2*i-1),[int(r[k]) for r in rr],.31,label=label,color=col)
        a.bar_label(rect,padding=3)
    a.set_xticks(range(2),[('甲' if r['arm']=='a' else '乙')+'    最低点 '+format(float(r['height_um']),'+.3f')+' 微米' for r in rr])
    a.set_title(tag+'号    接手前'+str(-at)+'ms',loc='left',size=14,weight='bold')
    a.set_ylim(0,3);a.set_yticks([0,1,2]);a.set_ylabel('接触点数');a.legend(loc='upper right',ncol=2,frameon=False)
    selection=[r for r in effects if r['tag']==tag and at-24<=int(r['ms'])<=at]
    t=[int(r['ms']) for r in selection]
    for name,label,col,mark in [('heave_um','升降',blue,'o'),('rotation_um','旋转',orange,'s'),('neck_um','颈俯仰',purple,'^'),('delta_um','合计',teal,'D')]:
        b.plot(t,[float(r[name]) for r in selection],label=label,color=col,lw=1.7,marker=mark,ms=4.5)
    b.set_xticks(t);b.grid(axis='y',alpha=.2);b.set_xlabel('相对接手时间（ms）');b.set_ylabel('高度差（微米）')
    b.legend(ncol=4,frameon=False,loc='lower left',bbox_to_anchor=(0,1),fontsize=10)
f.savefig(out/'comparison.png',dpi=112)
plt.close(f)
