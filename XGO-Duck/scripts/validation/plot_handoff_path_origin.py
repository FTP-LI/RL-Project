"""Separate missed contacts from false contacts at handoff."""
from pathlib import Path
import csv,numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt,font_manager as fm
font=Path('/mnt/c/Windows/Fonts/msyh.ttc')
if font.exists():fm.fontManager.addfont(str(font))
matplotlib.rcParams['font.family']=next(x for x in ['Microsoft YaHei','Noto Sans CJK SC','SimHei'] if x in {f.name for f in fm.fontManager.ttflist})
matplotlib.rcParams['axes.unicode_minus']=False
out=Path(__file__).resolve().parents[2]/'records/reports/handoff-path-origin'
def read(name):
    with (out/name).open() as f:return list(csv.DictReader(f))
frames=read('aligned.csv')
fig,panels=plt.subplots(3,3,figsize=(11.8,7.1),dpi=115,sharex=True)
for i,w in enumerate([677,439,297]):
    for role,text,color in [('screen','起身初筛','#235ba5'),('selected-first','全程首遍','#b53e21'),('selected-repeat','全程复遍','#008366')]:
        rec=[x for x in frames if int(x['world'])==w and x['role']==role]
        t=[20*int(x['relative']) for x in rec]
        assert t[0]==-200 and 0 in t
        for j,name in enumerate(['left_knee','speed','left']):
            y=[float(x[name]) if name!='left' else min(float(x['left']),float(x['right'])) for x in rec]
            ax=panels[i,j]
            ax.plot(t,y,color=color,lw=1.65,label=text)
            ax.plot(t[-1],y[-1],'s',color=color,ms=5)
            if j==0:
                a=[n for n,z in enumerate(rec) if z['head']=='1']
                ax.scatter(np.array(t)[a],np.array(y)[a],color=color,s=14,marker='o',zorder=3)
    for ax in panels[i]:
        ax.axvline(0,ls='--',lw=.8,color='#595959')
        ax.spines[['top','right']].set_visible(False)
        ax.set_xticks([-200,-150,-100,-50,0,50,100]);ax.set_xlim(-207,112)
        if i==2:ax.set_xlabel('相对时间（ms）')
    panels[i,0].axhline(.705,color='#555',ls=':',lw=1.)
    panels[i,0].set_ylabel(str(w)+'号')
for ax,lab in zip(panels[0],['左膝实测角（rad）','躯干角速度（rad/s）','较轻一侧足底载荷占体重比例']):ax.set_title(lab)
fig.legend(*panels[0,0].get_legend_handles_labels(),ncol=3,frameon=False,loc='upper center')
fig.subplots_adjust(top=.88,left=.075,right=.977,bottom=.14,hspace=.24,wspace=.3)
fig.text(.5,.025,'0ms为首次允许交接。方块为实际交接，左列圆点表示头部接触，横虚线标出历史原控制成功记录的中位数。',ha='center')
fig.savefig(out/'transfer.png')
rows=read('endpoints.csv')
fig,panels=plt.subplots(2,2,figsize=(10,5.2),dpi=116)
for i,w in enumerate([774,885]):
    for role,text,c in [('selected-first','全程首遍','#b53e21'),('selected-repeat','全程复遍','#008366')]:
        subset=[x for x in rows if int(x['world'])==w and x['role']==role and 624<=int(x['k'])<=646]
        a,b=panels[i]
        t=np.arange(624,647);g=np.array([float(x['head_gap_um']) for x in subset])
        a.plot(t[:11],g[:11],color=c,label=text,marker='o',ms=3)
        b.step(t,np.cumsum([float(x['lost']) for x in subset]),where='post',color=c,lw=1.8)
        b.set_xlim(624,646);b.set_ylim(-2,38);b.set_xticks([624,629,632,636,641,646])
        a.set_xlim(623.7,634.3);a.set_xticks([624,626,628,630,632,634])
        a.set_ylabel(str(w)+'号');a.axhline(0,color='#5d677b',lw=.6)
    for ax in panels[i]:
        ax.spines[['top','right']].set_visible(False);ax.axvline(632,color='#444',ls=':',lw=.9)
        if i:ax.set_xlabel('控制步号')
panels[0,0].set_title('头部最低点距地高度（μm）')
panels[0,1].set_title('窗口内累计未计入的前转角（°）')
fig.legend(*panels[0,0].get_legend_handles_labels(),loc='upper center',ncol=2,frameon=False)
fig.subplots_adjust(left=.094,right=.975,top=.84,bottom=.146,hspace=.26,wspace=.20)
fig.savefig(out/'roll.png')
