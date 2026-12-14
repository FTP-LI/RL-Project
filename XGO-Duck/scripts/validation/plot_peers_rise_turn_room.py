"""Plot common times on the controller and physical clocks."""
from pathlib import Path
import csv
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager,FontProperties
font='/mnt/c/Windows/Fonts/msyh.ttc';fontManager.addfont(font)
mpl.rcParams.update({'font.family':FontProperties(fname=font).get_name(),'axes.unicode_minus':False,'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
out=Path(__file__).resolve().parents[2]/'records/reports/rise-turn-room'
with (out/'windows.csv').open() as f:data=list(csv.DictReader(f))
fig,axes=plt.subplots(3,2,figsize=(12.4,8.8))
fig.subplots_adjust(top=.825,left=.1,bottom=.108,right=.97,hspace=.27,wspace=.24)
fig.text(.09,.942,'297号与同批仰卧起身参照',fontsize=20,color='#123354',weight='bold')
for col,clock in enumerate(['offset','k']):
    rows=[r for r in data if r['clock']==clock]
    t=np.array([int(r['t']) for r in rows])
    for j,(key,label) in enumerate([('left_yaw_rate','左髋偏航速度(rad/s)'),('left','左脚载荷/体重'),('signed_yaw','转身速度(rad/s)')]):
        ax=axes[j,col]
        for group,color,name in [('peer','#167588','167、223、465号共12条轨迹'),('case','#c3471c','297号4条轨迹')]:
            lo,hi=[np.array([float(r[key+'_'+group+'_'+u]) for r in rows]) for u in ['min','max']]
            ax.fill_between(t,lo,hi,alpha=.19,color=color)
            ax.plot(t,lo,color=color,lw=1.4,label=name);ax.plot(t,hi,color=color,lw=1.4)
        ax.set_ylabel(label)
        ax.set_xlim(t[0],t[-1]);ax.set_xticks(t[::2]);ax.grid(lw=.5,color='#e2e8f0')
        if j!=2:ax.tick_params(labelbottom=False)
        if j==0:ax.set_title(['按站立控制接手时刻对齐','按同一步号对齐'][col],color='#103451',fontsize=13,pad=9)
        if j==2:ax.set_xlabel(['接手后的控制步数','控制步号'][col])
        ax.axvline(([18,22,22] if col==0 else [365,369,371])[j],ls=':',c='#41475a')
fig.legend(*axes[0,0].get_legend_handles_labels(),ncol=2,frameon=False,loc='upper left',bbox_to_anchor=(.082,.924))
fig.text(.085,.023,'色带表示最小值至最大值。每步20ms。左列接手后第22拍对应297号第369步。两列只展示各自共同处于15°以内的时段。',color='#153753')
fig.savefig(out/'peer.png',dpi=115)
