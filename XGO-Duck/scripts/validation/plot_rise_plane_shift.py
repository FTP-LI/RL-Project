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
out=Path(__file__).resolve().parents[2]/'records/reports/rise-plane-shift'
with (out/'positions.csv').open() as f:rows=list(csv.DictReader(f))
rows=[r for r in rows if int(r['ms']) in (40,152)]
fig,axes=plt.subplots(1,2,figsize=(10.5,3.65))
from matplotlib.colors import ListedColormap
for ax,w,title in zip(axes,['297','439'],['297号  152ms','439号  40ms']):
    keep=[r for r in rows if r['world']==w]
    grid=np.array([[int(r[k+'_count']) for k in ['original','x','y','xy']] for r in keep])
    ax.imshow(grid,cmap=ListedColormap(['#eaf0f5','#168172','#1f3f60']),vmin=0,vmax=2,aspect='auto')
    ax.set_yticks(range(3),['原控制甲','原控制乙','单髋候选'])
    ax.set_xticks(range(4),['原位置','仅移X','仅移Y','同时平移'])
    for edge in ax.spines.values():edge.set_visible(False)
    ax.tick_params(length=0,pad=8)
    ax.set_title(title,pad=10)
    for i,j in np.ndindex(grid.shape):
        ax.text(j,i,str(grid[i,j]),ha='center',va='center',color='white' if grid[i,j] else '#213755',fontsize=15)
fig.suptitle('同一姿态下的头部接触点数',fontsize=15)
fig.tight_layout(rect=[0,0,1,.92]);fig.savefig(out/'points.png',dpi=136)
