"""Read only archived groups. Plot the original wait and the geometry failure separately."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt,font_manager as fm
font=Path('/mnt/c/Windows/Fonts/msyh.ttc')
if font.exists():fm.fontManager.addfont(str(font))
matplotlib.rcParams['font.family']=next(x for x in ['Microsoft YaHei','Noto Sans CJK SC','SimHei'] if x in {f.name for f in fm.fontManager.ttflist})
base=Path(__file__).resolve().parents[2]/'records/reports'
def table(f):
    with f.open() as src:return list(csv.DictReader(src))
A='#006d7a';B='#b04b0a'
def style(ax):
    ax.spines[['top','right']].set_visible(False)
    ax.grid(alpha=.13)
out=base/'rise-head-free-streak'
series=table(out/'head.csv');timing=table(out/'timing.csv');gate=table(out/'gate.csv')
fig,ax=plt.subplots(3,3,figsize=(11,7),layout='constrained',sharex=True,sharey='row')
for i,(role,label) in enumerate(zip(['selected-first','selected-repeat','head-free'],['原控制甲','原控制乙','连续离地'])):
    for j,w in enumerate([297,439,677]):
        rows=[r for r in series if r['role']==role and int(r['world'])==w]
        path=next(r for r in timing if r['role']==role and int(r['world'])==w)
        k=int(path['first'])
        points=[r for r in gate if r['role']==role and int(r['world'])==w and k<=int(r['k'])<=k+3]
        panel=ax[i,j]
        panel.bar([int(r['ms']) for r in rows],[float(r['load']) for r in rows],width=3,color='#1c6f8f')
        top=max(.12,max(float(r['load']) for r in series if r['role']==role)*1.26)
        for n,r in enumerate(points):
            panel.text(n*20,top*.91,'接触' if int(r['contact']) else '离地',ha='center',va='top',color='#a24510' if int(r['contact']) else '#167257',fontsize=9)
        if path['wait_ms'] and int(path['wait_ms'])<=60:
            panel.axvline(int(path['wait_ms']),ymax=.76,color='#9b4826',linestyle='--',lw=1)
        panel.set_xticks([0,20,40,60]);panel.set_xlim(-6,66);panel.set_ylim(0,top);style(panel)
        if i==0:panel.set_title(f'{w}号',fontsize=12)
        if j==0:panel.set_ylabel(label+'\n头部载荷 / 体重',fontsize=10)
        if i==2:panel.set_xlabel('距首次满足原条件 (ms)')
fig.suptitle('头部接触读数与两拍之间的载荷',fontsize=14)
fig.savefig(out/'sample.png',dpi=134)
