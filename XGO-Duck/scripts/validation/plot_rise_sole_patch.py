"""Plot paired contact loads and the signed front-to-rear tilt."""
from pathlib import Path
import csv
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager,FontProperties
font='/mnt/c/Windows/Fonts/msyh.ttc';fontManager.addfont(font)
mpl.rcParams.update({'font.family':FontProperties(fname=font).get_name(),'axes.unicode_minus':False,'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
out=Path(__file__).resolve().parents[2]/'records/reports/rise-sole-patch'
def read(file):
    with (out/file).open() as f:return list(csv.DictReader(f))
import sys
from matplotlib.colors import LinearSegmentedColormap
ankle='--ankle' in sys.argv
if ankle:out=out.parent/'rise-patch-pair'
poses=read('poses.csv')
feet=read('feet.csv')
tit='右踝下调量减半' if ankle else '右髋俯仰增量减半'
colors=LinearSegmentedColormap.from_list('sole',['#f1f4f6','#8fced2','#258b9a','#123c60'])
arms=['original-a','alternate-a','original-b','alternate-b']
fig,axes=plt.subplots(2,2,figsize=(13.5,8.6),gridspec_kw={'width_ratios':[1.48,1]})
fig.patch.set_facecolor('#fbfbf9')
for i,tag in enumerate(['439','677']):
    a,b=axes[i]
    rows=[]
    for j,arm in enumerate(arms):
        rr=[x for x in feet if x['tag']==tag and x['arm']==arm]
        for zone in ['front_inner','front_outer','rear_inner','rear_outer']:
            rows.append([float(x[zone+'_N']) for x in rr])
        pp=rr if ankle else [x for x in poses if x['tag']==tag and x['arm']==arm]
        tx=[float(x['ms'])-(4 if ankle else 0) for x in pp]
        b.plot(tx,[float(x['front_minus_rear']) for x in pp],label=['原甲','候选甲','原乙','候选乙'][j],
           lw=1.8,ls='-' if j<2 else '--',color=['#136878','#c85423'][j%2],marker='' if ankle else '.',ms=6)
    img=a.imshow(rows,aspect='auto',extent=(0,200,16,0),interpolation='nearest',cmap=colors,vmin=0,vmax=5)
    a.set_yticks(np.arange(16)+.5,labels=[s+'　'+z for s in ['原甲','候选甲','原乙','候选乙'] for z in ['前内','前外','后内','后外']],fontsize=8)
    for k in (4,8,12):a.axhline(k,lw=.8,color='#485566')
    for edge in (76,80):a.axvline(edge,lw=1.25,color='#de6528')
    a.set_title(tag+'号左脚各区域法向力',pad=8)
    b.axhline(0,color='#45515b',lw=1)
    b.axvspan(76,80,color='#de6528',alpha=.15)
    b.grid(alpha=.14);b.set_ylabel('前缘高度减后缘高度（mm）')
    b.set_title(tag+'号左脚底面高差',pad=8)
    for ax in (a,b):
        ax.set_xticks([0,20,40,60,80,100,116,140,156,180,200])
        ax.tick_params(axis='x',labelsize=9);ax.set_xlim(0,200)
        if i:ax.set_xlabel('发令前快照后时间（ms）')
fig.suptitle(tit+'后，左脚哪里在受力？',y=.985,fontsize=18)
fig.text(.5,.918,'橙色框为76至80ms这次求解。左图颜色越深，支撑力越大。右图高于零表示前脚掌较高。',ha='center')
fig.subplots_adjust(left=.08,right=.98,top=.84,bottom=.16,wspace=.19,hspace=.3)
cb=fig.colorbar(img,cax=fig.add_axes([.094,.066,.36,.018]),orientation='horizontal',extend='max')
cb.set_label('区域法向力（N）')
fig.legend(*axes[0,1].get_legend_handles_labels(),ncol=4,frameon=False,loc='center',bbox_to_anchor=(.81,.06))
fig.savefig(out/'sole.png',dpi=125)
