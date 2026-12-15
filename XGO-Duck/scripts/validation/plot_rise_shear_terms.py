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
out=Path(__file__).resolve().parents[2]/'records/reports/rise-shear-terms'
def read(file):return list(csv.DictReader((out/file).open()))
t=read('terms.csv');j=read('joints.csv')
fig,axes=plt.subplots(2,2,figsize=(12.8,7.5),layout='constrained')
fig.suptitle('297号｜水平力、目标角与关节响应',fontsize=17,fontweight='bold')
for ax,joint,field,title,unit in [(axes[0,0],'left_hip_roll','target','左髋侧摆目标','°'),(axes[0,1],'right_hip_yaw','target','右髋偏航目标','°'),(axes[1,0],'right_ankle','speed','右踝实测转速','rad/s')]:
    data=[r for r in j if r['world']=='297' and r['joint']==joint and r['field']==field]
    x=np.arange(17)
    vals=lambda k:np.array([float(r[k]) for r in data])
    ax.fill_between(x,vals('low'),vals('high'),color='#b8e0db',label='3条通过轨迹范围')
    ax.plot(x,vals('observed_a'),color='#b93c16',lw=2,marker='o',ms=3,label='补录甲')
    ax.axvline(9 if field=='target' else 10,color='#466272',ls=':',lw=1)
    ax.legend(loc='best',frameon=False,fontsize=9,ncol=2)
    ax.set(xlabel='接手后拍数',ylabel=unit,xlim=(0,16))
    ax.set_title(title,loc='left');ax.grid(axis='y',alpha=.2)
ax=axes[1,1]
a=[r for r in t if r['world']=='297' and r['reference']=='phase-b']
for key,label,col,ls in [('force','水平力项','#bd421e','-'),('arm','力臂项','#087e87','-'),('couple','接触力偶项','#826c94','--')]:
    ax.plot(np.arange(8,17),[float(r[key]) for r in a],lw=2,color=col,ls=ls,marker='o',ms=3,label=label)
ax.axvline(12,color='#466272',ls=':',lw=1)
ax.legend(frameon=False,fontsize=9,ncol=3)
ax.set(xlabel='接手后拍数',ylabel='力矩差（mN·m）',xlim=(8,16))
ax.set_title('右脚力矩差｜补录甲减补录乙',loc='left')
ax.grid(axis='y',alpha=.2)
fig.savefig(out/'terms.png',dpi=128,bbox_inches='tight')
