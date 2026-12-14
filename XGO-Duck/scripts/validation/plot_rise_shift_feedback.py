"""Show the actual geometry at the previous and refreshed states on the same scale."""
from pathlib import Path
import csv,numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt,font_manager as fm
font=Path('/mnt/c/Windows/Fonts/msyh.ttc')
if font.exists():fm.fontManager.addfont(str(font))
matplotlib.rcParams['font.family']=next(x for x in ['Microsoft YaHei','Noto Sans CJK SC','SimHei'] if x in {f.name for f in fm.fontManager.ttflist})
matplotlib.rcParams['axes.unicode_minus']=False
out=Path(__file__).resolve().parents[2]/'records/reports/rise-shift-feedback'
with np.load(out/'measurements.npz') as z:d=dict(z)
q=d['q'].astype(float)
tilt=np.degrees(np.arccos(np.clip(1-2*(q[...,4:6]**2).sum(-1),-1,1)))
speed=np.linalg.norm(d['v'][...,3:6],axis=-1)
fig,axes=plt.subplots(4,2,figsize=(11.8,9.5),sharex=True)
for row,w in enumerate([297,439,677,223]):
    j=d['worlds'][0].tolist().index(w)
    for col,(y,unit,limit) in enumerate([(tilt,'倾角（°）',15),(speed,'角速度（rad/s）',1)]):
        ax=axes[row,col]
        for i,color,name,style in [(0,'#33425a','原位甲','-'),(3,'#7284ba','原位乙','--'),(1,'#04836e','移近甲','-'),(2,'#d66f27','移近乙','--')]:
            ax.plot(range(343,551),y[i,:,j],lw=1.55,label=name,color=color,ls=style)
        ax.axvspan(401,550,color='#b3d1c6',alpha=.21)
        ax.axhline(limit,color='#ab284b',ls=':',lw=1.4)
        ax.set_xlim(343,550);ax.set_ylim(bottom=0);ax.set_xticks([343,370,401,430,460,490,520,550])
        if row==0:ax.set_title(unit)
        if col==0:ax.set_ylabel(f'{w}号')
        if row==3:ax.set_xlabel('控制步号')
        ax.spines[['right','top']].set_visible(False);ax.grid(alpha=.12)
fig.legend(*axes[0,0].get_legend_handles_labels(),loc='upper center',frameon=False,ncol=4)
fig.tight_layout(rect=[0,0,1,.95]);fig.savefig(out/'feedback.png',dpi=122)
