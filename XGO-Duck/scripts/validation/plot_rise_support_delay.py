"""Show the actual delay, speed trajectory and final hold without joining different branches."""
from pathlib import Path
import csv,numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt,font_manager as fm
font=Path('/mnt/c/Windows/Fonts/msyh.ttc')
if font.exists():fm.fontManager.addfont(str(font))
matplotlib.rcParams['font.family']=next(x for x in ['Microsoft YaHei','Noto Sans CJK SC','SimHei'] if x in {f.name for f in fm.fontManager.ttflist})
matplotlib.rcParams['axes.unicode_minus']=False

out=Path(__file__).resolve().parents[2]/'records/reports/rise-support-delay'
def get(name):return list(csv.DictReader((out/name).open()))
events=get('handoff.csv')
worlds=[439,677,297,167,465]
roles=['selected-first','selected-repeat','support-delay']
colors=['#2c6387','#be653c','#00775d']
labels=['原控制甲','原控制乙','按支撑等待']
motion=get('motion.csv')
with np.load(out/'conditions.npz') as z:
    flags=z['flags'];assert z['arms'].tolist()==roles
fig,axes=plt.subplots(5,2,figsize=(11.8,9.4),gridspec_kw={'width_ratios':[1.37,1]})
fig.subplots_adjust(top=.854,bottom=.085,left=.092,right=.955,wspace=.19,hspace=.41)
fig.suptitle('交接后的转速与末段站稳情况',fontsize=16,y=.99)
lines=[]
for row,w in enumerate(worlds):
    ax,bar=axes[row]
    for idx,role in enumerate(roles):
        trace=[v for v in motion if v['world']==str(w) and v['role']==role and 365<=int(v['k'])<=430]
        assert len(trace)==66
        line,=ax.plot([int(v['k']) for v in trace],[float(v['speed_rad_s']) for v in trace],
            color=colors[idx],lw=1.7,ls=['-','--','-'][idx],label=labels[idx])
        if row==0:lines.append(line)
        y=2-idx
        good=flags[idx,300:,w]==0
        bar.barh(y,np.ones(150),left=np.arange(401,551)-.5,color=np.where(good,'#27856e','#d87647'),height=.7,linewidth=0)
        bar.text(554,y,str(int(good.sum())),va='center',fontsize=10)
    ax.axhline(1,c='#333945',lw=.9,ls=':');ax.axvspan(401,430,color='#dceee8',alpha=.65)
    ax.set_xticks([365,375,385,395,401,410,420,430]);ax.set_xlim(365,430);ax.set_ylim(bottom=0,top=max(2,ax.get_ylim()[1]))
    ax.set_ylabel(f'{w}号\nrad/s',rotation=0,ha='right',va='center',labelpad=6)
    ax.spines[['top','right']].set_visible(False);ax.grid(alpha=.10)
    bar.set(xlim=(400,568),ylim=(-.5,2.5),yticks=[2,1,0],yticklabels=['甲','乙','候选'],xticks=[401,425,450,475,500,525,550])
    bar.spines[:].set_visible(False);bar.tick_params(length=0)
    if row==0:
        ax.set_title('三轴总角速度',fontsize=12,pad=9)
        bar.set_title('第401至550步合格拍数',fontsize=12,pad=9)
    if row==4:
        ax.set_xlabel('控制步号');bar.set_xlabel('控制步号')
fig.legend(handles=lines,loc='upper center',bbox_to_anchor=(.5,.947),ncol=3,frameon=False)
fig.text(.5,.01,'左图虚线为1rad/s，浅绿色为评分时段。右图绿色表示全部站稳条件都通过，橙色表示至少一项超限。',ha='center',fontsize=10)
fig.savefig(out/'hold.png',dpi=110)
