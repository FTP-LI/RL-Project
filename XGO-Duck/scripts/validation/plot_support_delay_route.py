"""Compare nominal handoffs and the left-turn group before command admission."""
from pathlib import Path
import csv,numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt,font_manager as fm
font=Path('/mnt/c/Windows/Fonts/msyh.ttc')
if font.exists():fm.fontManager.addfont(str(font))
matplotlib.rcParams['font.family']=next(x for x in ['Microsoft YaHei','Noto Sans CJK SC','SimHei'] if x in {f.name for f in fm.fontManager.ttflist})
matplotlib.rcParams['axes.unicode_minus']=False
out=Path(__file__).resolve().parents[2]/'records/reports/support-delay-route'
def data(name):
    with (out/name).open() as f:return list(csv.DictReader(f))
readings=data('inputs.csv');switch=data('switch.csv');motion=data('motion.csv')
fig,plots=plt.subplots(3,2,figsize=(11,7.3),dpi=120)
for i,w in enumerate([677,439,297]):
    ax,b=plots[i]
    for role,label,c in [('screen','起身初筛','#286eae'),('selected-first','全程首遍','#bc5527'),('selected-repeat','全程复遍','#00836d')]:
        def take(rows):return [z for z in rows if int(z['world'])==w and z['role']==role]
        rows=take(readings)
        s,=take(switch)
        seq=[z for z in rows if 334<=int(z['k'])<=366]
        k=[int(z['k']) for z in seq];v=[min(float(z['left_bw']),float(z['right_bw'])) for z in seq]
        ax.plot(k,v,color=c,lw=1.7,label=label)
        for clock,mark in [('eligible','o'),('entry','s')]:
            if s[clock] and int(s[clock]) in k:
                n=k.index(int(s[clock]));ax.plot(k[n],v[n],marker=mark,mec=c,mfc=c if mark=='s' else 'white',ms=6)
        seq=[z for z in take(motion) if 350<=int(z['k'])<=425]
        b.plot([int(z['k']) for z in seq],[float(z['speed_rad_s']) for z in seq],color=c,lw=1.7)
    ax.set_ylabel(f'{w}号\n载荷占体重比例')
    ax.axhline(.4,color='black',lw=.8,ls='--');b.axhline(1,color='black',lw=.8,ls='--')
    ax.set_xlim(334,366);b.set_xlim(350,425);b.set_ylabel('角速度（rad/s）')
    b.axvspan(401,425,color='#e1f2ec',zorder=0)
    for obj in [ax,b]:
        obj.spines[['top','right']].set_visible(False)
        obj.grid(axis='x',color='#eeeeee',lw=.6)
        if i==2:obj.set_xlabel('控制步号')
plots[0,0].set_title('每拍承重较少的一只脚');plots[0,1].set_title('站立交接后的躯干转速')
fig.legend(*plots[0,0].get_legend_handles_labels(),loc='upper center',ncol=3,frameon=False)
fig.subplots_adjust(top=.894,bottom=.12,left=.082,right=.976,hspace=.3,wspace=.23)
fig.text(.5,.018,'空心圆为首次允许交接，实心方块为实际接手。左图虚线为40%体重，右图虚线为1rad/s，绿色从第401步开始。',ha='center')
fig.savefig(out/'switch.png')
angles=data('angles.csv')
fig,axes=plt.subplots(3,2,figsize=(10,6.2),dpi=119,sharex='col')
for i,w in enumerate([649,774,885]):
    seq=[x for x in angles if x['role']=='selected-first' and int(x['world'])==w]
    a,b=axes[i];ks=np.array([int(x['k']) for x in seq])
    missing=np.array([float(x['no_contact']) for x in seq])
    a.bar(ks,missing,color='#c65d30',width=.7);a.set(ylim=(0,9.5),ylabel=f'{w}号\n未计转角（°）')
    a.set_xlim(600,660);a.axvspan(624,646,color='#ffedd5',zorder=0)
    for key,color,lab in [('angle','#777777','几何转角'),('effective','#166b85','有效转角')]:
        b.plot(ks,[float(x[key]) for x in seq],color=color,label=lab,lw=2)
    b.axhline(330,color='#ba5023',ls='--',lw=1)
    b.set(xlim=(642,665),ylim=(235,383),yticks=[250,290,330,370])
    b.text(664,309,f"{float(seq[-1]['effective']):.2f}°",color='#166b85',ha='right')
    for obj in [a,b]:
        obj.spines[['top','right']].set_visible(False)
        if i==2:obj.set_xlabel('控制步号')
axes[0,0].set_title('首遍未接地时的正向转角');axes[0,1].set_title('首遍有效转角峰值')
fig.legend(*axes[0,1].get_legend_handles_labels(),loc='upper center',ncol=2,frameon=False)
fig.subplots_adjust(top=.876,bottom=.128,left=.08,right=.974,wspace=.15,hspace=.22)
fig.text(.5,.016,'橙色区域为第624至646步。虚线为330°要求，曲线截至各自的有效转角峰值。',ha='center')
fig.savefig(out/'roll.png')
