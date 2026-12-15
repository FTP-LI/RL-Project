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
out=Path(__file__).resolve().parents[2]/'records/reports/rise-fixed-sole-677'
def read(file):
    with (out/file).open() as f:return list(csv.DictReader(f))
blue,orange,teal,purple='#175da0','#bd431c','#12785d','#7253a5'
def subset(name,tag,role,ms=84):
    return [x for x in read(name+'.csv') if x['tag']==tag and x['arm']==role and int(x['ms'])<=ms]
fig,axes=plt.subplots(2,2,figsize=(13.6,8.5),dpi=122,layout='constrained')
fig.suptitle('677号左脚支撑｜固定指令与单拍对照',fontsize=18)
for col,(field,unit) in enumerate([('low_um','脚底最低点（微米）'),('left_N','左脚竖向力（N）')]):
    ax=axes[0,col]
    for name,arm,label,co in [('history','original-a','历史甲',blue),('history','original-b','历史乙',orange),('fixed','a1','重建甲一',teal),('fixed','b1','重建乙一',purple)]:
        a=subset(name,'run2',arm)
        a=[x for x in a if 44<=int(x['ms'])<=72]
        ax.plot([int(x['ms']) for x in a],[float(x[field]) for x in a],color=co,
            ls='-' if name=='history' else '--',label=label,marker='o' if name=='history' else 'x',ms=5)
    ax.set_title('第2组｜'+unit,loc='left')
    ax.set_xticks(range(44,73,4));ax.axvline(60,ls=':',color='#777')
    ax.axhline(0,color='#555',lw=.9);ax.grid(axis='y',alpha=.18)
    ax.set_xlabel('距第363步发令的时间（ms）')
    ax.legend(ncol=2,fontsize=10,loc='lower left' if col==0 else 'upper left')
    if col==0:
        ax.set_ylim(min(ax.get_ylim()[0]-15,-250),24)
        ax.annotate('60ms　甲 +0.817　乙 −0.203',xy=(60,0),xytext=(46,-68),
            arrowprops=dict(arrowstyle='->',color='#485565'),fontsize=10)
    else:ax.set_ylim(-.5,8.7)
from matplotlib.colors import ListedColormap
for ax,source,when in zip(axes[1],['pulse','exact'],[363,365]):
    table=sorted(read(source+'-pairs.csv'),key=lambda x:x['tag'])
    z=np.array([[int(x[k]) for k in ['base1','base2','change1','change2']]for x in table])
    im=ax.imshow(z>0,cmap=ListedColormap(['#d9f3e9','#f8cab6']),aspect='auto',vmin=0,vmax=1)
    for i in range(len(z)):
        for j in range(4):
            ax.text(j,i,str(z[i,j]) if z[i,j] else '连续',ha='center',va='center',fontsize=10,
                color='#9d3518' if z[i,j] else '#096044')
    ax.set_xticks(range(4),['原样一','原样二','改动一','改动二'])
    ax.set_yticks(range(len(z)),['第'+r['tag'][3]+'组'+('甲' if r['tag'][-1]=='a' else '乙') for r in table])
    ax.axvline(1.5,color='white',lw=3)
    for k in [1.5,3.5,5.5]:ax.axhline(k,color='white',lw=1.5)
    ax.set_title(f'从第{when}步恢复｜30次求解中左脚零载荷次数',loc='left')
    ax.set_xlabel('连续表示全程有力，数字为零载荷次数')
fig.savefig(out/'comparison.png')

rows=read('ankle-moment.csv')
fig,axes=plt.subplots(1,2,figsize=(12.8,4.6),dpi=128,layout='constrained')
fig.suptitle('第365步同状态对照｜改动减原样',fontsize=17)
for ax,field,title in zip(axes,['ground_diff','angle_diff'],['地面对左踝的力矩差（mN·m）','左踝实测角度差（微弧度）']):
    for tag,co in zip('1234',[orange,blue,teal,purple]):
        x=[r for r in rows if r['tag'][3]==tag and int(r['ms'])<=68]
        ticks=sorted({int(r['ms']) for r in x})
        table=np.array([[float(r[field]) for r in x if int(r['ms'])==k] for k in ticks])
        assert table.shape==(8,4)
        ax.fill_between(ticks,table.min(1),table.max(1),color=co,alpha=.18)
        ax.plot(ticks,table.mean(1),label='第'+tag+'组',color=co,marker='o',ms=4)
    ax.axhline(0,color='#565656',lw=.9)
    ax.axvspan(55.6,56.4,color='#777777',alpha=.14)
    ax.set_xticks(ticks);ax.set_title(title,loc='left')
    ax.set_xlabel('距第363步发令的时间（ms）')
    ax.grid(axis='y',alpha=.2)
    ax.legend(loc='upper left',ncol=2,fontsize=9)
    ax.margins(y=.17)
fig.savefig(out/'moment.png')
