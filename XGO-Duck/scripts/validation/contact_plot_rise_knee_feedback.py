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
out=Path(__file__).resolve().parents[2]/'records/reports/rise-knee-feedback'
def read(file):
    with (out/file).open() as f:return list(csv.DictReader(f))
blue,orange,teal,purple='#175da0','#bd431c','#12785d','#7253a5'
f,axes=plt.subplots(2,2,figsize=(12.4,7.5))
f.subplots_adjust(left=.082,right=.962,top=.79,bottom=.155,wspace=.21,hspace=.37)
f.text(.048,.923,'双膝反馈复验    |    头部受力与交接',size=19,color='#162f47',weight='bold')
f.text(.048,.862,'时间零点为本组较早接手的一拍。曲线取每4ms的求解载荷，圆点和方块取每20ms发令时的读数。',size=12,color='#475968')
prior=read('precontact.csv');data=read('handoff.csv')
for j,tag in enumerate(['297','677']):
    a,b=axes[:,j]
    for ax in (a,b):
        ax.axvline(0,ls=':',color='#435a70');ax.set_axisbelow(True);ax.grid(axis='y',alpha=.2)
        ax.set_xlim(-165,48);ax.set_xticks(range(-160,50,20))
    for arm,label,color,marker in [('alternate-a','反馈甲',blue,'o'),('alternate-b','反馈乙',orange,'s')]:
        series=[r for r in prior if r['tag']==tag and r['arm']==arm]
        ticks=[r for r in data if r['tag']==tag and r['arm']==arm]
        t=[int(x['offset_ms']) for x in ticks]
        a.step([int(x['ms']) for x in series],[float(x['head_bw'])*100 for x in series],where='post',color=color,lw=1.5)
        a.scatter(t,[float(x['head_bw'])*100 for x in ticks],marker=marker,s=49 if label=='反馈甲' else 27,color=color,zorder=4,label=label)
        b.plot(t,[float(x['sensor']) for x in ticks],marker=marker,ms=6,color=color,ls='-' if label=='反馈甲' else '--',label=label)
    a.set_title(tag+'号    第'+('352' if j==0 else '355')+'步为零点',loc='left',size=14,weight='bold')
    a.set_ylim(-1,21);a.set_ylabel('头部载荷（体重百分比）')
    a.legend(ncol=2,loc='upper left',frameon=False)
    b.axhline(38,ls=':',color=teal,lw=1.7)
    b.set_ylim(35,39.4);b.set_ylabel('双膝反馈均值（°）')
    b.set_xlabel('相对时间（ms）')
f.text(.048,.04,'绿色虚线为38°。两遍到达角度条件时，头部接触标志仍可能不同。各组数据画到实际接手为止。',color='#475968',size=11)
f.savefig(out/'contact.png',dpi=118)
plt.close(f)
