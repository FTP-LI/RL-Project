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
out=Path(__file__).resolve().parents[2]/'records/reports/rise-turn-history'
rows=list(csv.DictReader((out/'spin.csv').open()))
fig,axes=plt.subplots(2,2,figsize=(12.7,7.1),layout='constrained')
roles=['alternate-a','alternate-b','phase-a','phase-b']
colors=['#007f88','#1fadab','#b33a15','#ec943c']
labels=['局部甲','局部乙','全批甲','全批乙']
fig.suptitle('677号右脚掌的转速来自哪里',fontweight='bold',fontsize=17)
for row,(key,title) in enumerate([('foot','右脚掌绝对转速'),('relative','扣除躯干后的关节贡献之和')]):
    for col in range(2):
        ax=axes[row,col]
        for j,r in enumerate(roles):
            data=[t for t in rows if t['role']==r and int(t['k'])>=355]
            xx=[int(t['age' if col else 'k']) for t in data]
            yy=[float(t[key]) for t in data]
            ax.plot(xx,yy,ls='--' if j%2 else '-',lw=2.1,color=colors[j],label=labels[j])
        ax.axvspan(26 if col else 380,28 if col else 382,alpha=.18,color='#c0a233')
        ax.set_title(title,loc='left')
        ax.set(xlabel='交接后拍数' if col else '控制步',ylabel='世界竖直轴转速（rad/s）',xlim=(20,45) if col else (374,399))
        ax.grid(axis='y',alpha=.15)
        if not row:ax.legend(ncol=2,fontsize=9,frameon=False)
fig.savefig(out/'spin.png',dpi=130,bbox_inches='tight')
print('Plotted 196 poses')
