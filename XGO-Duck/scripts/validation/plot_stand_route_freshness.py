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
out=Path(__file__).resolve().parents[2]/'records/reports/stand-route-freshness'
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
f,axes=setup('连续路线复遍    |    站稳判断在哪一拍出错','每格20ms。上排为仿真双脚接触和姿态，中排为3个近邻的当拍投票，下排再加前两拍与本拍惯性判断。')
rr=read('focus.csv')
for ax,(w,start,end,desc) in zip(axes,[(316,404,415,'316号    第409步左脚离地'),(584,550,561,'584号    第555步左脚离地'),(677,409,426,'677号    第414步左脚、第424步右脚离地')]):
    sub=[r for r in rr if r['role']=='selected-repeat' and int(r['world'])==w and start<=int(r['step'])<=end]
    title(ax,desc)
    for j,r in enumerate(sub):
        for i,value in enumerate([r['truth_bits']=='15',r['vote']=='1',all(x['vote']=='1' for x in rr if x['role']=='selected-repeat' and int(x['world'])==w and start+j-2<=int(x['step'])<=start+j) and r['imu']=='1']):
            ax.add_patch(plt.Rectangle((j-.47,2-i-.465),.94,.93,color='#d1e8e3' if value else orange))
            if not value:ax.text(j,2-i,'×',ha='center',va='center',color='white',weight='bold')
    ax.set_xticks(range(len(sub)),range(start,end+1),rotation=55)
    ax.set(xlim=(-.55,end-start+.55),ylim=(-.53,2.55))
    ax.set_yticks([0,1,2],['组合','投票','仿真'])
    ax.tick_params(length=0,labelsize=9)
    for spine in ax.spines.values():spine.set_visible(False)
    ax.grid(False)
ax=axes[3]
title(ax,'误确认集中在哪些窗口')
for i,r in enumerate(read('disagreements.csv')[:3]):
    ax.barh(2-i,int(r['count']),left=int(r['first'])-.5,color=orange if i<2 else blue,height=.45)
    ax.text(int(r['last'])+1,2-i,r['count']+'个',va='center')
ax.set_yticks([2,1,0],['584误认','677误认','316漏认'])
ax.set_xlim(550,608);ax.set_xlabel('150拍窗口末步')
ax.grid(False);ax.grid(axis='x',alpha=.2)
f.text(.05,.025,'绿色为通过，橙色叉号为未通过。右下图统计原始连续轨迹的51个窗口，未注入停更。',size=10,color='#475968')
f.savefig(out/'comparison.png',dpi=130)
plt.close(f)
