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
out=Path(__file__).resolve().parents[2]/'records/reports/rise-second-knee'
def read(file):
    with (out/file).open() as f:return list(csv.DictReader(f))
blue,orange,teal,purple='#175da0','#bd431c','#12785d','#7253a5'
fig,axes=plt.subplots(2,2,figsize=(13.6,8.2))
fig.subplots_adjust(left=.083,right=.97,top=.802,bottom=.127,wspace=.26,hspace=.52)
fig.text(.044,.926,'677号   /   同一条右膝改令，为什么只有一遍站满？',size=19,color='#15374d',weight='bold')
fig.text(.044,.866,'第356步仅将右膝正向增量减少0.004rad。上排为两遍候选在同一步号的绝对差，下排为各遍实测转速。',size=11.5)
gap=[x for x in read('gaps.csv') if x['tag']=='677' and x['one']=='probe-a' and x['two']=='probe-b' and 363<=int(x['k'])<=372]
k=[int(x['k']) for x in gap]
for ax,col,factor,c,title,yl in [(axes[0,0],'max_foot',100,orange,'两脚中较大的垂直载荷差','体重占比（%）'),(axes[0,1],'rate_gap',1,blue,'机身角速度向量差','向量差的长度（rad/s）')]:
    ax.axvspan(366,367,color='#f7e6c4')
    ax.plot(k,[float(x[col])*factor for x in gap],'-o',color=c,ms=5)
    ax.set(xticks=[363,365,366,367,368,370,372],xlabel='控制步',ylabel=yl)
    ax.set_title(title,loc='left',weight='bold')
for arm,c,title,sty in [('baseline-a','#849aaa','基准甲','--'),('baseline-b','#7651aa','基准乙',':'),('probe-a',orange,'候选甲','-'),('probe-b',teal,'候选乙','-')]:
    z=[x for x in read('rotation.csv') if x['tag']=='677' and x['arm']==arm and 389<=int(x['k'])<=409]
    for ax,col in zip(axes[1],['rate','spin']):
        ax.plot([int(x['k']) for x in z],[float(x[col]) for x in z],sty,color=c,lw=2,marker='o',ms=3,label=title)
axes[1,0].axhline(1,ls='--',color='#334455')
axes[1,0].set_title('总转速   /   第401步起要求不超过1rad/s',loc='left',weight='bold')
axes[1,1].set_title('绕世界竖直方向的转速分量',loc='left',weight='bold')
for ax in axes[1]:
    ax.axvspan(400.5,402.5,color='#f7e6c4',zorder=-1)
    ax.set(xticks=[389,392,395,398,401,403,406,409],xlabel='控制步',ylabel='转速（rad/s）')
axes[1,0].legend(ncol=2,fontsize=9,loc='upper right',frameon=False)
for ax in axes.flat:
    ax.grid(axis='y',color='#dfe9ee');ax.set_axisbelow(True)
fig.text(.048,.024,'黄色标出第366至367步和第401至402步。每步20ms。第367步的受力和转速来自同一拍，无法据此确定拍内先后。',color='#354c65')
fig.savefig(out/'comparison.png',dpi=110)
