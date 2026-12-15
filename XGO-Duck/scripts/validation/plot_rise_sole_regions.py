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
out=Path(__file__).resolve().parents[2]/'records/reports/rise-sole-regions'
def read(file):
    with (out/file).open() as f:return list(csv.DictReader(f))
blue,orange,teal,purple='#175da0','#bd431c','#12785d','#7253a5'
def setup(title,sub):
    f,axes=plt.subplots(2,2,figsize=(13,7.6))
    f.subplots_adjust(left=.078,right=.966,top=.79,bottom=.1,hspace=.56,wspace=.23)
    f.text(.045,.925,title,weight='bold',color='#162f47',size=19)
    f.text(.045,.865,sub,color='#475968',size=12)
    for a in axes.flat:
        a.set_axisbelow(True);a.grid(axis='y',alpha=.18)
        a.tick_params(labelsize=10)
    return f,axes.flat
def title(a,s):
    a.set_title(s,loc='left',pad=11,size=13,color='#162f47',weight='bold')
f,(a,b,c,d)=setup('677号    |    左脚外缘的力从前部转到后部','第1组甲第一对，发令前同一快照。40ms发令，56ms观察受力。负高度表示仿真网格略低于地面。')
rows=read('regions.csv')
title(a,'01    后外侧最低点高度（微米）')
title(b,'02    56ms各区竖向力（牛）')
title(c,'03    全脚竖向力（牛）')
title(d,'04    只换左踝实测角引起的换区次数')
for i,(role,label,color) in enumerate([('base1','原样',blue),('change1','改动',orange)]):
    rr=[x for x in rows if x['kind']=='exact' and x['tag']=='run1a' and x['role']==role]
    for ax,key in [(a,'rear_out_um'),(c,'left_N')]:
        v=[float(x[key]) for x in rr]
        t=np.arange(40,80,4)
        ax.plot(t,v,'o-' if not i else 's--',color=color,lw=2,label=label,ms=5)
        ax.set_xticks(t)
        if not i:ax.axvline(56,color='#8396a7',ls=':')
        ax.set_xlabel('距第363步发令的时间（ms）',fontsize=10)
    vals=[float(rr[4][u+'_N']) for u in ['front_in','rear_in','front_out','rear_out']]
    rect=b.bar(np.arange(4)+.18*(2*i-1),vals,.36,color=color,label=label)
    b.bar_label(rect,fmt='%.2f',fontsize=10,padding=3)
a.axhline(0,c='gray',lw=.8)
a.text(.42,.84,'56ms    原样 +0.46    改动 −0.84',transform=a.transAxes,size=10)
b.set_xticks(range(4),['前内侧','后内侧','前外侧','后外侧'])
b.legend(frameon=False,ncol=2,loc='upper right')
b.set_ylim(0,2.7)
c.legend(frameon=False,ncol=2,loc='lower left')
vals=[int(x['over20']) for x in read('effects.csv') if x['component']=='ankle' and x['over20']]
rect=d.bar(range(4),vals,.6,color=[teal,blue,blue,teal])
d.set_xticks(range(4),['第1组','第2组','第3组','第4组'])
d.bar_label(rect,labels=[str(x)+' / 128' for x in vals],padding=4)
d.set_ylim(0,128)
f.savefig(out/'comparison.png',dpi=130)
plt.close(f)
