"""Four paired repeats and the second original pair in solver time."""
from pathlib import Path
import csv
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager,FontProperties
font='/mnt/c/Windows/Fonts/msyh.ttc';fontManager.addfont(font)
mpl.rcParams.update({'font.family':FontProperties(fname=font).get_name(),'axes.unicode_minus':False,'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
out=Path(__file__).resolve().parents[2]/'records/reports/rise-ankle-677-repeats'
def read(file):
    with (out/file).open() as f:return list(csv.DictReader(f))
blue,orange,teal,purple='#175da0','#bd431c','#12785d','#7253a5'
pairs=read('pairs.csv')
sol=[x for x in read('solve_pairs.csv') if x['tag']=='run2' and x['rule']=='original' and int(x['ms'])<=100]
motion=read('motion.csv')
fig,axes=plt.subplots(2,2,figsize=(13.5,8.2),dpi=124,layout='constrained')
fig.suptitle('677号起身｜每组从自己的第363步快照重复四遍',fontsize=18,fontweight='bold')
ax=axes[0,0]
scores=np.array([[int(p[x]) for x in ['original_a','original_b','candidate_a','candidate_b']] for p in pairs])
ax.imshow(150-scores,cmap='Oranges',vmin=-1,vmax=19,aspect='auto')
for i in range(4):
    for j in range(4):
        ax.text(j,i,str(scores[i,j]),ha='center',va='center',fontsize=14,color='white' if scores[i,j]<139 else '#103044')
ax.set_xticks(range(4),['原样甲','原样乙','减半甲','减半乙'])
ax.set_yticks(range(4),[f'第{i+1}组' for i in range(4)])
ax.set_title('第401至550步合格拍数（满分150）',loc='left')
ax=axes[0,1]
for role,name,col in zip(['original-a','original-b','alternate-a','alternate-b'],['原样甲','原样乙','减半甲','减半乙'],[blue,teal,orange,purple]):
    samples=[x for x in motion if x['tag']=='run2' and x['arm']==role and 382<=int(x['k'])<=414]
    ax.plot([int(x['k']) for x in samples],[float(x['speed']) for x in samples],color=col,label=name,lw=2)
ax.axhline(1,ls='--',color='gray');ax.axvline(401,ls=':',color='#444')
ax.set_title('第2组｜躯干合成角速度（rad/s）',loc='left')
ax.legend(ncol=2,fontsize=10);ax.set_xlabel('控制步（401起要求不超过1rad/s）')
ms=[int(x['ms']) for x in sol]
for ax,field,title in zip(axes[1],['left_N','total_mNm'],['左脚竖向力（N）','地面对质心竖轴的总力矩（mN·m）']):
    for j,name,col in zip('ab',['原样甲','原样乙'],[blue,teal]):
        ax.plot(ms,[float(x[field+'_'+j]) for x in sol],label=name,color=col,lw=1.8,marker='o' if j=='a' else 'x',ms=5)
    ax.axvspan(56,64,color='#fab344',alpha=.20)
    ax.set_title('第2组｜'+title,loc='left')
    ax.set_xticks([0,20,40,56,64,80,100])
    ax.set_xlabel('距第363步发令的时间（ms，按求解开始标记）')
    ax.legend(ncol=2,fontsize=10,loc='upper left')
    ax.margins(y=.22)
for ax in axes.flat[1:]:ax.grid(axis='y',alpha=.18)
fig.savefig(out/'comparison.png')
