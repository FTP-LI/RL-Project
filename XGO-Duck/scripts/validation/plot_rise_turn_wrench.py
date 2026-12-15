"""Measured knee command at the handoff and the complete final hold window."""
from pathlib import Path
import csv
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager,FontProperties
font='/mnt/c/Windows/Fonts/msyh.ttc';fontManager.addfont(font)
mpl.rcParams.update({'font.family':FontProperties(fname=font).get_name(),'axes.unicode_minus':False,'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
out=Path(__file__).resolve().parents[2]/'records/reports/rise-turn-wrench'
def rows(file):
    with (out/file).open() as f:return list(csv.DictReader(f))
cases=rows('cases.csv');contacts=rows('wrenches.csv');heads=rows('handoff_clock.csv')
fig,axes=plt.subplots(2,2,figsize=(13,8),layout='constrained')
fig.suptitle('交接条件与双脚角冲量',fontsize=18,fontweight='bold')
labels=['局部甲','局部乙','上次全批甲','上次全批乙','补录甲','补录乙']
colors=['#178487','#1eb2b5','#7a7889','#a49bb6','#bc4916','#e49332']
scores=[r for r in cases if r['world']=='677']
ax=axes[0,0]
values=[float(r['omega_401']) for r in scores]
bars=ax.barh(np.arange(6),values,color=colors)
ax.set_yticks(np.arange(6),labels)
ax.invert_yaxis();ax.axvline(1,lw=1,ls=':',color='#2b3038')
ax.set_title('677号｜第401步合成转速与末段合格拍数',loc='left')
ax.set(xlabel='转速（rad/s）',xlim=(0,1.35*max(1,max(values))))
for j,r in enumerate(scores):
    ax.text(values[j]+.02,j,r['hold']+'/150',va='center',fontsize=10)
ax=axes[0,1]
ax.set_title('297号｜头部接触与站立接手',loc='left')
for j,row in enumerate([r for r in cases if r['world']=='297']):
    for v in heads:
        if (v['series'],v['role'],v['world'])!=(row['series'],row['role'],'297'):continue
        ax.scatter(int(v['k']),j,c='#be4721' if v['head']=='1' else '#b3ddd9',s=75,edgecolor='none')
    ax.scatter(int(row['entry']),j,marker='s',s=185,facecolors='none',edgecolors='#122c3a',linewidth=1.6)
ax.set_yticks(np.arange(6),labels);ax.invert_yaxis()
ax.set_xticks(range(347,358));ax.set_xlabel('控制步　红点为头部接触，方框为交接')
for j,side in enumerate(['left','right']):
    ax=axes[1,j]
    ax.set_title('677号｜'+['左脚','右脚'][j]+'相对质心的累积角冲量',loc='left')
    ax.axhline(0,color='#718696',ls=':',lw=.9)
    for k,r in enumerate(['alternate-a','alternate-b','phase-a','phase-b']):
        entries=[v for v in contacts if v['role']==r and v['world']=='677' and 374<=int(v['k'])<402]
        assert len(entries)==140
        p=k if k<2 else k+2
        ax.plot(np.linspace(374,402,141),np.r_[0,np.cumsum([float(v[side+'_Nm'])*4 for v in entries])],
          lw=2,ls='--' if k%2 else '-',color=colors[p],label=labels[p])
    ax.axvspan(394,402,color='#edf4f5',zorder=-1)
    ax.set(xlim=(374,402),xlabel='控制步',ylabel='角冲量（mN·m·s）')
    ax.legend(frameon=False,fontsize=9,ncol=2)
    ax.grid(axis='y',alpha=.18)
fig.savefig(out/'impulse.png',dpi=128,bbox_inches='tight')
print('Verified 4 solved trajectories and 6 observed handoffs')

records=rows('paired297.csv')
fig,axes=plt.subplots(2,2,figsize=(12,7.1),layout='constrained')
fig.suptitle('297号｜以站立接手为第0拍',fontsize=17,fontweight='bold')
for ax,key,title,unit,trigger in zip(axes.ravel(),['left_x_mm','left_N','right_Nm','world_spin'],
    ['左脚压力中心相对质心的世界x坐标','左脚竖直载荷','右脚对质心的力矩','躯干绕世界竖直轴的转速'],
    ['位置（mm）','载荷（N）','力矩（N·m）','转速（rad/s）'],[11,12,12,14]):
    curves=np.array([[float(t[key]) for t in records if t['role']==side and int(t['age'])<=25]
                          for side in ['alternate-a','alternate-b','phase-b','phase-a']])
    xx=np.arange(8,26)
    ax.fill_between(xx,curves[:3].min(0),curves[:3].max(0),color='#a1d9d4',alpha=.62,label='3条通过轨迹的范围')
    ax.plot(xx,curves[-1],color='#bb4518',lw=2,marker='o',ms=3.5,label='补录甲')
    ax.axvline(trigger,color='#495865',ls=':',lw=1)
    ax.set_title(title+'｜第'+str(trigger)+'拍',loc='left')
    ax.set(xlim=(8,25),xlabel='接手后拍数',ylabel=unit)
    ax.set_xticks([8,10,11,12,14,16,18,20,22,24])
    ax.grid(axis='y',alpha=.18)
    ax.legend(fontsize=9,frameon=False,loc='best')
fig.savefig(out/'paired297.png',dpi=125,bbox_inches='tight')
