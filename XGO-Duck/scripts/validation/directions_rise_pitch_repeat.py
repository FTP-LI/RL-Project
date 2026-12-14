"""Show the transfer time, speed trajectory and final hold without joining different branches."""
from pathlib import Path
import csv,numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt,font_manager as fm
font=Path('/mnt/c/Windows/Fonts/msyh.ttc')
if font.exists():fm.fontManager.addfont(str(font))
matplotlib.rcParams['font.family']=next(x for x in ['Microsoft YaHei','Noto Sans CJK SC','SimHei'] if x in {f.name for f in fm.fontManager.ttflist})
matplotlib.rcParams['axes.unicode_minus']=False

out=Path(__file__).resolve().parents[2]/'records/reports/rise-pitch-repeat'
def get(name):return list(csv.DictReader((out/name).open()))
tab=get('feedback.csv')
fig,axes=plt.subplots(2,2,figsize=(11.7,6.7),sharex=True,sharey=True)
fig.subplots_adjust(left=.1,right=.96,bottom=.13,top=.807,wspace=.12,hspace=.35)
fig.suptitle('297号左髋单拍后的转动方向',fontsize=17,y=.98)
for j,ax in enumerate(axes.ravel()):
    rows=[x for x in tab if x['role']==f'pitch-{j+1}']
    def field(name):return np.array([float(x[name]) for x in rows])
    k=field('k')
    ax.axvspan(401,415,color='#f4e5d8',alpha=.55)
    ax.plot(k,field('actual'),lw=2,color='#134c79',label='绕竖直轴的实际转速')
    ax.plot(k,field('estimated'),ls='none',marker='o',mfc='none',ms=4,color='#007963',label='用陀螺仪和重力方向估算')
    ax.plot(k,field('feedback'),lw=1.9,color='#b54e19',label='当前右髋反馈使用的转速')
    ax.axhline(0,color='#777777',lw=.8)
    ax.set_title(f'第{j+1}对候选',loc='left',fontsize=12)
    ax.set_xticks([385,390,395,401,405,410,415])
    ax.spines[['top','right']].set_visible(False)
    ax.grid(alpha=.15)
    ax.set_xlim(385,415)
    if j%2==0:ax.set_ylabel('有符号转速（rad/s）')
    if j>1:ax.set_xlabel('控制步号')
fig.legend(*axes[0,0].get_legend_handles_labels(),ncol=3,loc='upper center',bbox_to_anchor=(.5,.924),frameon=False)
fig.text(.5,.015,'浅色区域自第401步开始。橙线是沿另一条轴的分量，正负号表示转动方向。',ha='center',fontsize=10)
fig.savefig(out/'feedback.png',dpi=125)
