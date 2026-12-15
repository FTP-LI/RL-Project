"""Compare matched contact histories over seven full ticks."""
from pathlib import Path
import csv
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager,FontProperties
font='/mnt/c/Windows/Fonts/msyh.ttc';fontManager.addfont(font)
mpl.rcParams.update({'font.family':FontProperties(fname=font).get_name(),'axes.unicode_minus':False,'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
out=Path(__file__).resolve().parents[2]/'records/reports/rise-ready-alignment'
def read(file):
    with (out/file).open() as f:return list(csv.DictReader(f))
steps=read('aligned.csv')
fig,axes=plt.subplots(2,3,figsize=(13,6.5))
fig.patch.set_facecolor('#f9fbfd')
for i,tag in enumerate(('439','677')):
    for j,(key,zero,title) in enumerate([('knee_error','ready_age','右膝目标减实测角（rad）'),('right','ready_age','右脚载荷（体重比例）'),('elevation','entry_age','机身前向轴仰角（°）')]):
        ax=axes[i,j]
        for code,name,color in [('selected','立即接手','#2461a2'),('support','按载荷等待','#d75025'),('floor','加倾角条件','#138378')]:
            for a,word in enumerate(['甲','乙']):
                role=code+'-'+(['first','repeat'] if code=='selected' else ['a','b'])[a]
                vals=[r for r in steps if r['role']==role and r['world']==tag and -3<=int(r[zero])<=(12 if j<2 else 30)]
                ax.plot([int(r[zero]) for r in vals],[float(r[key]) for r in vals],color=color,ls='--' if a else '-',lw=1.6,label=name+word)
        ax.axvline(0,color='#6d7e90',lw=1);ax.grid(alpha=.18)
        ax.set_title(tag+'号 · '+title)
        ax.set_xlabel(('首次允许' if j<2 else '实际接手')+'前后拍数（每拍20ms）')
fig.legend(*axes[0,0].get_legend_handles_labels(),loc='upper center',ncol=6,frameon=False)
fig.tight_layout(rect=(.01,.01,.99,.92))
fig.savefig(out/'alignment.png',dpi=142)
