"""Show the matched left knee intervention and separate rotation from tilt."""
from pathlib import Path
import csv
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager,FontProperties
font='/mnt/c/Windows/Fonts/msyh.ttc';fontManager.addfont(font)
mpl.rcParams.update({'font.family':FontProperties(fname=font).get_name(),'axes.unicode_minus':False,'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
out=Path(__file__).resolve().parents[2]/'records/reports/rise-contact-pair'
def read(file):
    with (out/file).open() as f:return list(csv.DictReader(f))
sub=read('substeps.csv');motion=read('motion.csv');turn=read('axes.csv')
blue,orange,teal,purple='#185893','#bc4b22','#137961','#7957a4'
groups=[('original-a','原甲',blue,'-'),('original-b','原乙',blue,'--'),('alternate-a','候选甲',orange,'-'),('alternate-b','候选乙',orange,'--')]
fig,axes=plt.subplots(3,3,figsize=(13.5,9.1))
fig.patch.set_facecolor('#f9fbfd')
for i,tag in enumerate(['677','297','439']):
    for role,label,col,ls in groups:
        r=[v for v in sub if v['tag']==tag and v['arm']==role][:50]
        k=int(r[0]['k'])
        xs=[(int(v['k'])-k)*20+int(v['ms_end']) for v in r]
        for j,key in enumerate(['actuator','v_after','left']):
            y=np.array([float(v[key]) for v in r])*(100 if j==2 else 1)
            axes[i,j].plot(xs,y,ls=ls,color=col,label=label,lw=1.6 if ls=='-' else 1.25)
    for j,title in enumerate(['左膝执行器力矩（N·m）','左膝转速（rad/s）','左脚载荷（%体重）']):
        ax=axes[i,j];ax.set_title(tag+'号 · '+title);ax.grid(alpha=.2)
        ax.axvspan(0,20,color='#ebc370',alpha=.22);ax.set_xlim(0,200)
        if i==2:ax.set_xlabel('首拍发令后时间（ms）')
fig.legend(*axes[0,0].get_legend_handles_labels(),loc='upper center',frameon=False,ncol=4)
fig.tight_layout(rect=(0,.01,1,.95));fig.savefig(out/'response.png',dpi=142)
plt.close(fig)
fig,axes=plt.subplots(3,1,figsize=(10.3,8.4),sharex=True)
fig.patch.set_facecolor('#f9fbfd')
for t,role,label,col,ls in [('current','alternate-a','左膝保持甲',blue,'-'),('current','alternate-b','左膝保持乙',orange,'-'),('previous','legacy-b','上轮1拍乙',teal,'--')]:
    seq=[v for v in turn if v['kind']==t and v['arm']==role and 380<=int(v['k'])<=430]
    for ax,key in zip(axes,['speed','spin','line']):
        ax.plot([int(v['k']) for v in seq],[float(v[key]) for v in seq],label=label,color=col,ls=ls,lw=1.8)
axes[0].axhline(1,color='#435665',ls=':',label='评分上限')
for i,(ax,unit) in enumerate(zip(axes,['躯干角速度模','绕竖直轴的转速','两踝连线转速'])):
    ax.axvline(391,color='#805a9f',lw=1,ls=':');ax.axvline(401,color='#6f7884',lw=.95);ax.axvspan(403,416,color='#deb263',alpha=.13)
    ax.set_ylabel(unit+'（rad/s）');ax.grid(alpha=.18);ax.set_xlim(380,430)
    if i:ax.axhline(0,color='#6f7884',lw=.8)
axes[0].legend(ncol=4,loc='lower center',bbox_to_anchor=(.5,1.02),frameon=False)
axes[-1].set_xlabel('297号 · 控制步号（第401步开始评分）')
fig.tight_layout();fig.savefig(out/'turn.png',dpi=148);plt.close(fig)
# The earlier controls use the same command at the same handoff. Show their variation.
prev=out.parent/'rise-load-timing'
old=list(csv.DictReader((prev/'motion.csv').open()))
fig,axes=plt.subplots(5,1,figsize=(11,8.4),sharex=True)
fig.patch.set_facecolor('#f9fbfd')
for i,tag in enumerate(['677','297','439','223','465']):
    for row,(items,arm,label) in enumerate([(old,'original-a','上轮原甲'),(old,'original-b','上轮原乙'),(motion,'original-a','本轮原甲'),(motion,'original-b','本轮原乙'),(motion,'alternate-a','本轮候选甲'),(motion,'alternate-b','本轮候选乙')]):
        good=[int(v['good']) for v in items if v['tag']==tag and v['arm']==arm and int(v['k'])>=401]
        assert len(good)==150
        ax=axes[i]
        ax.imshow(np.array(good)[None],aspect='auto',cmap=mpl.colors.ListedColormap(['#c24235','#72c7ae']),vmin=0,vmax=1,interpolation='nearest',extent=(400.5,550.5,5-row-.43,5-row+.43))
        ax.text(552,5-row,str(sum(good)),ha='left',va='center',fontsize=10)
    ax.set_yticks(range(5,-1,-1),['上轮原甲','上轮原乙','本轮原甲','本轮原乙','本轮候选甲','本轮候选乙'],fontsize=9)
    ax.set_ylim(-.55,5.55);ax.set_ylabel(tag+'号',rotation=0,labelpad=28,va='center')
    ax.set_xticks([401,425,450,475,500,525,550])
    for spine in ax.spines.values():spine.set_visible(False)
axes[0].set_title('两轮原控制与本轮候选（绿色合格，红色失分，右侧为合格拍数）',pad=10)
axes[-1].set_xlabel('评分步号（每拍20ms）')
fig.tight_layout(rect=(.01,.01,.97,.99));fig.savefig(out/'scores.png',dpi=148)

plt.close(fig)
sole=read('sole.csv')
fig,axes=plt.subplots(2,2,figsize=(12,6.8),sharex=True)
fig.patch.set_facecolor('#f9fbfd')
for i,trial in enumerate('ab'):
    pts=[r for r in sole if r['kind']=='current' and r['arm']=='alternate-'+trial and r['source']=='control' and 386<=int(r['k'])<=401]
    xs=[int(r['k']) for r in pts]
    for j,fields in enumerate([[('line','两踝连线',blue),('lowest','最低点相对移动',teal),('pivot','脚掌转动贡献',orange)],[('left_pivot','左脚贡献',purple),('right_pivot','右脚贡献',orange)]]):
        ax=axes[i,j]
        for key,label,col in fields:ax.plot(xs,[float(r[key]) for r in pts],label=label,color=col,marker='.',ms=5,lw=1.7)
        if j==0:
            ax.fill_between(xs,[float(v['low']) if v['low'] else np.nan for v in pts],[float(v['high']) if v['high'] else np.nan for v in pts],color=teal,alpha=.13)
        ax.axhline(0,color='#455461',lw=.8)
        ax.axvline(391,color='#825e87',ls=':',lw=1.2)
        ax.set_xticks([386,389,391,394,397,401]);ax.grid(alpha=.2)
        if i==0:ax.legend(loc='lower center',bbox_to_anchor=(.5,1.03),frameon=False,ncol=len(fields))
        if j==0:ax.set_ylabel('297号候选'+'甲乙'[i]+'（rad/s）')
        if i==1:ax.set_xlabel('控制步号')
fig.tight_layout();fig.savefig(out/'sole.png',dpi=153)
