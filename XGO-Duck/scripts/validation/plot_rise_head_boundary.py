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
out=Path(__file__).resolve().parents[2]/'records/reports/rise-head-boundary'
with (out/'crossings.csv').open() as f:data=list(csv.DictReader(f))
with (out/'pitch.csv').open() as f:p=list(csv.DictReader(f))
fig,axes=plt.subplots(2,2,figsize=(10,6.6))
for i,(w,title) in enumerate([('297','297号'),('439','439号')]):
    for j,(key,ylabel) in enumerate([('gap_um','网格最低点间隙（μm）'),('head_bw','头部载荷（倍体重）')]):
        ax=axes[j,i]
        for role,lab,c,style,m in zip(['selected-first','selected-repeat','pitch-only'],['原控制甲','原控制乙','单髋输出'],['#223f65','#dc7926','#008371'],['-','--',':'],['o','s','x']):
            pts=[r for r in data if r['world']==w and r['role']==role]
            t=[int(r['ms']) for r in pts];y=[float(r[key]) for r in pts]
            ax.plot(t,y,marker=m,lw=2,ls=style,c=c,label=lab,ms=7,markerfacecolor='none')
        ax.axhline(0,ls=':',color='#676767',lw=.8);ax.axvline(t[2],ls='--',color='#ac345a',lw=1)
        ax.set_xticks(t);ax.set_ylabel(ylabel)
        if j==0:ax.set_title(f'{title}｜{t[2]}ms时头部受力不同')
        else:ax.set_xlabel('从第342步起算（ms）')
        ax.spines[['top','right']].set_visible(False);ax.grid(alpha=.15)
fig.legend(*axes[0,0].get_legend_handles_labels(),loc='upper center',ncol=3,frameon=False)
fig.tight_layout(rect=[0,.01,1,.93]);fig.savefig(out/'jaw.png',dpi=127)
