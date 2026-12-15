"""Plot archived observations. No physics or device I/O."""
from pathlib import Path
import csv
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager,FontProperties
font='/mnt/c/Windows/Fonts/msyh.ttc';fontManager.addfont(font)
mpl.rcParams.update({'font.family':FontProperties(fname=font).get_name(),'axes.unicode_minus':False,'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
out=Path(__file__).resolve().parents[2]/'records/reports/rise-knee-ankle-entry'
def read(file):
    with (out/file).open() as f:return list(csv.DictReader(f))
records=read('aligned.csv')
fig,axes=plt.subplots(3,2,figsize=(11.6,8),sharex=True,sharey='row')
fig.patch.set_facecolor('#f8fafc')
for j,role in enumerate(['support-a','support-b']):
    a,b,c=axes[:,j]
    for w,col in [('297','#ba561d'),('677','#285680'),('346','#6d52a0'),('439','#00705a')]:
        rows=[r for r in records if r['world']==w and r['role']==role and int(r['from_entry'])>=-3]
        grid=[int(r['from_entry']) for r in rows]
        lab=w+'号'+(' 通过' if rows[0]['complete']=='1' else ' 未通过')
        for ax,key in [(a,'right_knee_actual'),(b,'right'),(c,'pitch')]:
            ax.plot(grid,[float(r[key]) for r in rows],label=lab,marker='o',markersize=3,lw=1.9,color=col)
    a.set_title('支撑等待'+'甲乙'[j],loc='left',weight='bold',pad=31)
    a.legend(bbox_to_anchor=(0,1.02),loc='lower left',ncol=4,frameon=False,columnspacing=.8,fontsize=9,borderaxespad=0,handlelength=1.4,handletextpad=.3)
    for ax in (a,b,c):
        ax.axvspan(-.17,.17,color='#ffdb82',alpha=.52,zorder=0)
        ax.set_xticks(range(-3,11));ax.set_xlim(-3.25,10.25);ax.grid(axis='y',alpha=.22)
    c.set_xlabel('相对接手步号（每步20ms）')
axes[0,0].set_ylabel('本拍右膝角变化（rad）')
axes[1,0].set_ylabel('右脚载荷（体重倍数）')
axes[2,0].set_ylabel('躯干俯仰转速（rad/s）')
fig.suptitle('接手后，右膝和右脚如何响应？',fontsize=17,fontweight='bold',y=.973)
fig.text(.5,.91,'第0拍是站立策略首次参与控制。上排为本拍发出指令到下一拍的角度变化，下两排为发出指令时的读数。',ha='center',fontsize=10)
fig.subplots_adjust(left=.107,right=.98,top=.8,bottom=.09,hspace=.17,wspace=.13)
fig.savefig(out/'entry.png',dpi=118)
