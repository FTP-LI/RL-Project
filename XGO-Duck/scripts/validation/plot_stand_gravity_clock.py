"""Draw the earlier spin separately from late left-knee memory changes."""
from pathlib import Path
import csv
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager,FontProperties
font='/mnt/c/Windows/Fonts/msyh.ttc';fontManager.addfont(font)
mpl.rcParams.update({'font.family':FontProperties(fname=font).get_name(),'axes.unicode_minus':False,'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
out=Path(__file__).resolve().parents[2]/'records/reports/stand-gravity-clock'
def read(file):
    with (out/file).open() as f:return list(csv.DictReader(f))
rows=[v for v in read('summary.csv') if v['status']!='same']
labels={'selected-first':'原控制首遍','selected-repeat':'原控制复遍','support-a':'支撑等待甲','support-b':'支撑等待乙','floor-a':'附加倾角甲','floor-b':'附加倾角乙'}
fig,ax=plt.subplots(figsize=(11,6.7));fig.patch.set_facecolor('#f9fbfd')
rows.sort(key=lambda v:(v['status'],int(v['world']),v['role']))
for i,row in enumerate(rows):
    k=int(row['entry']);pending=row['status']=='pending'
    ax.scatter(k,i+.10,facecolors='white',edgecolors='#2b3753',s=68,lw=1.7,zorder=5)
    if pending:
        ax.annotate('',(k+1.15,i-.12),(k,i-.12),arrowprops=dict(arrowstyle='->',color='#ba581d',lw=1.6))
        ax.text(k+1.35,i-.12,'至此仍在等待',color='#9c4716',va='center',fontsize=10)
    else:
        k1=int(row['late_entry'])
        ax.plot([k1,k],[i-.12,i+.1],lw=1.7,color='#117765')
        ax.scatter(k1,i-.12,color='#117765',s=45,zorder=6)
        ax.text(k1-.28,i-.12,f'提前{20*(k-k1)}ms',color='#116b5e',va='center',ha='right',fontsize=10)
    if int(row['old_veto']):ax.text(359.55,i,'是',ha='center',color='#294269',fontsize=11,va='center')
ax.set_yticks(range(len(rows)),[labels[v['role']]+' · '+v['world']+'号' for v in rows])
ax.invert_yaxis();ax.set_xlim(344,360.25)
ax.set_xticks(range(346,357));ax.set_xlabel('控制步号（每步20ms）')
ax.grid(axis='x',alpha=.2)
ax.axhline(3.5,color='#8c9299',lw=1,ls='--')
ax.text(359.55,-.7,'旧时刻\n检查变化',va='bottom',ha='center',fontsize=10)
fig.suptitle('重力读数多晚20ms，交接反而可能提前',y=.98,fontsize=17)
fig.text(.5,.90,'空心圆为原交接时刻，实心点为提前交接。箭头只表示原交接时仍在等待，长度不代表延迟。',ha='center',fontsize=11)
fig.subplots_adjust(left=.22,right=.96,top=.79,bottom=.12)
fig.savefig(out/'handoff.png',dpi=122)
