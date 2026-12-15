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


from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
runs=read('repeats.csv')
samples=[152,176,223,297,404,428,439,677,167,346,352,465]
grid=np.zeros((len(samples),2*len(runs)),int)
for n,t in enumerate(runs):
    with np.load(out.parent/t['source']/'conditions.npz') as data:
        masks=data['flags'][:2,-150:,:]
        passed=(masks==0).all(axis=1)&data['roll'][:2].astype(bool)
        assert list(passed.sum(1))==[int(t['pass_a']),int(t['pass_b'])]
        grid[:,n*2:n*2+2]=passed[:,samples].T
fig,ax=plt.subplots(figsize=(13.3,6.2),layout='constrained')
ax.imshow(grid,cmap=ListedColormap(['#f4ac6b','#15516f']),aspect='auto',vmin=0,vmax=1)
ax.axhline(7.5,color='white',lw=4)
for j in np.arange(.5,29,1):ax.axvline(j,color='white',lw=.4 if j%2==.5 else 2.2)
for j in np.arange(.5,11,1):ax.axhline(j,color='white',lw=.6)
for row,w in enumerate(samples):
    for col in range(30):
        ax.text(col,row,'过' if grid[row,col] else '缺',color='white' if grid[row,col] else '#672807',ha='center',va='center',fontsize=9)
    ax.text(30.4,row,str(np.sum(grid[row,::2]!=grid[row,1::2]))+'组',ha='left',va='center')
ax.set_yticks(np.arange(12),[str(w)+'号' for w in samples]);ax.set_xticks(np.arange(30),['甲','乙']*15)
ax.set_xlim(-.5,32);ax.set_xlabel('每组两遍原控制    /    上方为固定8例，下方为另外4例')
for col in range(15):ax.text(col*2+.5,-.92,str(col+1),ha='center',va='center')
ax.text(31,-.92,'结论不同',ha='center',va='center')
ax.set_title('15组原控制重复运行  /  按时起身、末段持稳和滚翻准入',loc='left',pad=35,weight='bold')
ax.spines['bottom'].set_visible(False);fig.savefig(out/'repeats.png',dpi=120)
