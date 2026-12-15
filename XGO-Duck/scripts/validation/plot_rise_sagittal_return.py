"""Render a comparison from the independently checked tables."""
from pathlib import Path
import csv
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager,FontProperties
font='/mnt/c/Windows/Fonts/msyh.ttc';fontManager.addfont(font)
mpl.rcParams.update({'font.family':FontProperties(fname=font).get_name(),'axes.unicode_minus':False,'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
out=Path(__file__).resolve().parents[2]/'records/reports/rise-sagittal-return'
def read(file):
    with (out/file).open() as f:return list(csv.DictReader(f))
blue,orange,teal,purple='#175da0','#bd431c','#12785d','#7253a5'
def series(t,field,x='k'):
    return [int(r[x]) for r in t],[float(r[field]) for r in t]
def figure(title,note):
    fig,ax=plt.subplots(2,2,figsize=(14,9))
    fig.subplots_adjust(left=.075,right=.97,top=.84,bottom=.1,hspace=.49,wspace=.22)
    fig.text(.075,.942,title,fontsize=19,color='#16384f')
    fig.text(.075,.893,note,fontsize=11)
    for a in ax.flat:
        a.grid(axis='y',alpha=.23)
        a.set_axisbelow(True)
    return fig,ax
fig,ax=figure('站立接手后，机身往哪边倒？','上排为上一轮双膝反馈乙，纵轴是控制器收到的重力投影角。左下为原控制。右下是双膝反馈与两条局部回放。')
trace=read('axes.csv')
for a,w,title in [(ax[0,0],297,'297号乙'),(ax[0,1],439,'439号乙')]:
    t=[r for r in trace if r['world']==str(w) and r['role']=='phase-b' and 371<=int(r['k'])<=401]
    for key,label,col in [('pitch','前后',orange),('side','左右',teal),('tilt','总倾角',blue)]:
        a.plot(*series(t,key),color=col,label=label,lw=2)
    a.set_title(title,loc='left');a.set_ylabel('角度（°）')
    a.axhline(15,color='0.4',lw=1,ls=':');a.axhline(0,color='0.5',lw=1)
    a.legend(ncol=3,loc='upper left',fontsize=9)
for w,role,col in [(297,'first',blue),(297,'repeat',teal),(439,'first',orange),(439,'repeat',purple),(167,'repeat','#797979')]:
    t=[r for r in trace if r['world']==str(w) and r['role']=='selected-'+role and 20<=int(r['age'])<=40]
    ax[1,0].plot(*series(t,'pitch','age'),label=f"{w}号{'甲' if role=='first' else '乙'}",lw=2,color=col)
ax[1,0].set_title('原控制的前后投影角',loc='left')
ax[1,0].axvline(30,color='0.5',ls=':');ax[1,0].axhline(10,color='0.5',ls=':')
ax[1,0].set_ylabel('前倾（°）');ax[1,0].legend(fontsize=9,ncol=3)
with (out.parent/'rise-early-spin/pairs.csv').open() as f:old=list(csv.DictReader(f))
for source,arm,label,col in [('knee-batch','phase-a','甲',blue),('knee-batch','phase-b','乙',teal),
    ('knee-phase','677-alternate-b','膝角交接回放',orange),('load-timing','677-alternate-b','载荷时序回放',purple)]:
    t=[r for r in old if r['world']=='677' and r['source']=='rise-'+source and r['arm']==arm and int(r['k'])>=391]
    ax[1,1].plot(*series(t,'right_yaw'),color=col,lw=2,ls='--' if '回放' in label else '-',label=label)
ax[1,1].axvline(395,color='0.4',ls=':')
ax[1,1].set_title('677号右髋偏航目标',loc='left')
ax[1,1].set_ylabel('目标角（rad）');ax[1,1].set_ylim(-.05,.26);ax[1,1].legend(ncol=2,fontsize=9)
for a in ax.flat:a.set_xlabel('距交接的拍数（每拍20ms）' if a==ax[1,0] else '控制步')
fig.savefig(out/'direction.png',dpi=112)
plt.close(fig)

if not (out/'response.csv').exists():raise SystemExit(0)
commands=read('commands.csv');score=read('response.csv');motion=read('motion.csv')
arms=['selected-first','selected-repeat','phase-a','phase-b'];labels=['原控制甲','原控制乙','右踝对照甲','右踝对照乙']
changes=[r for r in score if int(r['changed'])]
w=int(max(changes,key=lambda x:int(x['changed']))['world']) if changes else 297
fig,ax=figure(f'右踝增量对照   /   {w}号','上排按同一步号比较。下排左图保留同一状态下的原始目标、实发目标与关节角。右图为固定8例的合格拍数。')
for arm,name,c in zip(arms,labels,[blue,teal,orange,purple]):
    t=[r for r in commands if r['role']==arm and int(r['world'])==w and 360<=int(r['k'])<=410]
    a=[r for r in motion if r['role']==arm and int(r['world'])==w and 360<=int(r['k'])<=410]
    ax[0,0].plot(*series(t,'pitch'),label=name,color=c,lw=1.8);ax[0,1].plot(*series(a,'speed_rad_s'),color=c,lw=1.8)
    for r in t:
        if abs(float(r['normal'])-float(r['received']))>2e-5:ax[0,0].scatter(int(r['k']),float(r['pitch']),s=45,color=c,edgecolor='white',zorder=5)
for a,title,limit in [(ax[0,0],'前后投影角（°） · 圆点为改令',10),(ax[0,1],'实际总转速（rad/s）',1)]:
    a.set_title(title,loc='left');a.axvline(401,color='0.4',ls=':');a.axhline(limit,color='0.4',ls=':');a.set_xlabel('控制步')
fig.legend(*ax[0,0].get_legend_handles_labels(),loc='upper right',bbox_to_anchor=(.98,.987),ncol=4,fontsize=10)
probe=max(changes,key=lambda x:int(x['changed'])) if changes else {'role':'phase-a','first':390}
role=probe['role'];k=int(probe['first']);t=[r for r in commands if r['role']==role and int(r['world'])==w and -6<=int(r['k'])-k<=10]
for key,label,c,style in [('normal','原始目标',blue,'--'),('received','实发目标',orange,'-'),('angle','实际角度',teal,'-')]:
    ax[1,0].plot(*series(t,key),label=label,color=c,lw=2,ls=style,marker='.')
ax[1,0].set_title(f'{labels[arms.index(role)]}的右踝角度（rad）',loc='left')
ax[1,0].set_xlabel('控制步');ax[1,0].legend(fontsize=9,ncol=3)
if changes:ax[1,0].axvspan(k-.5,k+4.5,color='0.5',alpha=.13)
ids=[152,176,223,297,404,428,439,677]
with np.load(out/'conditions.npz') as z:scores=(z['flags'][:,-150:,ids]==0).sum(1)
a=ax[1,1];a.imshow(scores,aspect='auto',cmap='YlGnBu',vmin=0,vmax=150)
a.grid(False);a.set_title('末段持稳合格拍数（满分150）',loc='left')
a.set_xticks(range(8),ids);a.set_yticks(range(4),labels)
for i in range(4):
    for j in range(8):
        a.text(j,i,str(scores[i,j]),ha='center',va='center',color='white' if scores[i,j]>90 else '#173850')
fig.savefig(out/'comparison.png',dpi=112)
