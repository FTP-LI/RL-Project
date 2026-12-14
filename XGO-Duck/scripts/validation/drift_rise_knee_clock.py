"""State differences before and after a shared handoff step."""
from pathlib import Path
import csv,numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt,font_manager as fm
font=Path('/mnt/c/Windows/Fonts/msyh.ttc')
if font.exists():fm.fontManager.addfont(str(font))
matplotlib.rcParams['font.family']=next(x for x in ['Microsoft YaHei','Noto Sans CJK SC','SimHei'] if x in {f.name for f in fm.fontManager.ttflist})
matplotlib.rcParams['axes.unicode_minus']=False
out=Path(__file__).resolve().parents[2]/'records/reports/rise-knee-clock'
def read(name):
    with (out/name).open() as f:return list(csv.DictReader(f))

r=read('same-entry.csv')
def values(name):return np.array([float(x[name]) for x in r])
k=values('k')
fig,ax=plt.subplots(2,2,figsize=(11,5.6),gridspec_kw={'width_ratios':[1,2]})
colors=['#167260','#ad4a1e']
for tag,color,label in zip(('load','knee'),colors,('按支撑等待','按左膝等待')):
    ax[0,0].step(k,values(tag+'_right'),where='mid',c=color,ls='-' if tag=='load' else '--',lw=2,label=label)
    ax[1,1].plot(k,values(tag+'_speed'),c=color,lw=2)
ax[0,0].set(yticks=[0,1],yticklabels=['离地','接触'],ylim=(-.2,1.3),title='右脚接触记录')
ax[1,0].plot(k,values('angle_delta')*1000,c='#416293',marker='.',ms=7)
ax[1,0].set(title='最大实测关节角差（mrad）',ylim=(0,5))
ax[0,1].plot(k,values('target_delta'),c='#416293')
ax[0,1].set_ylim(-.03,.9)
ax[0,1].set_title('最大关节目标差（rad）')
ax[1,1].set_title('躯干角速度大小（rad/s）')
ax[1,1].axhline(1,c='#424242',ls=':',lw=1.1)
for a in ax.flat:
    a.spines[['top','right']].set_visible(False)
    a.grid(alpha=.1)
for a in ax[:,0]:
    a.set(xlim=(199,210),xticks=[200,202,204,206,208,210])
    a.axvline(204,c='#677487',ls=':',lw=1)
for a in ax[:,1]:
    a.set(xlim=(350,405),xticks=[353,360,370,380,390,401])
    for t in (353,401):a.axvline(t,c='#677487',ls=':',lw=1)
for a in ax[1]:a.set_xlabel('控制步号')
fig.subplots_adjust(left=.075,right=.98,hspace=.50,wspace=.24,top=.83,bottom=.18)
fig.legend(*ax[0,0].get_legend_handles_labels(),loc='upper center',ncol=2,frameon=False)
fig.text(.5,.02,'677号两段记录均在第353步交接。左图标出第204步，右图标出交接与第401步，水平虚线为1rad/s。',ha='center')
fig.savefig(out/'same-entry.png',dpi=115)
