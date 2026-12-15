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
out=Path(__file__).resolve().parents[2]/'records/reports/rise-before-unload'
def read(file):
    with (out/file).open() as f:return list(csv.DictReader(f))
blue,orange,teal,purple='#175da0','#bd431c','#12785d','#7253a5'


t=read('around-turn.csv')
fig,axes=plt.subplots(2,2,figsize=(12.8,7.4),layout='constrained')
for ax,field,title,unit in zip(axes.flat,['received','gap','motion','right'],['左髋俯仰实发目标','实发目标减去实测角','左髋实际角度相对转向当拍的变化','右脚承担的载荷'],['目标角（rad）','角度差（rad）','角度变化（rad）','占体重比例（%）']):
    for role,label,c in zip(['selected-first','selected-repeat','phase-a','phase-b'],['原控制甲','原控制乙','左髋对照甲','左髋对照乙'],[blue,purple,orange,teal]):
        a=[r for r in t if r['role']==role and r['world']=='439']
        assert len(a)==9
        ax.plot([int(r['ms']) for r in a],[float(r[field])*(100 if field=='right' else 1) for r in a],label=label,color=c,marker='o',ms=4,lw=2)
    if field in ('gap','motion'):ax.axhline(0,color='#718195',ls=':',lw=1)
    ax.axvline(0,color='#718195',ls='--',lw=1);ax.grid(axis='y',alpha=.2)
    ax.set_xticks([-60,-20,0,20,40,60,100,150,200]);ax.set(xlabel='相对首次转向的时间（ms）',ylabel=unit)
    ax.set_title(title,loc='left',weight='bold')
axes[0,0].legend(frameon=False,ncol=2,loc='lower left',fontsize=10)
fig.suptitle('439号  /  以各自原始左髋目标首次转向为零点',weight='bold',fontsize=16)
fig.savefig(out/'trial.png',dpi=120)
