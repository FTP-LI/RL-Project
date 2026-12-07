"""Plot measured neck motion and the load actually borne by each foot during the matched getup."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
try:
    from kernel import apply_figure_style
except ImportError:
    apply_figure_style=None


def main(key='getup_forward_support'):
    out=Path(__file__).resolve().parents[2]/'records/reports'/key.replace('_','-')
    with (out/'braking-traces.csv').open() as f:rows=list(csv.DictReader(f))
    if apply_figure_style:apply_figure_style(sizes=(11,10,9))
    font=Path('/mnt/c/Windows/Fonts/msyh.ttc')
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams['font.family']=font_manager.FontProperties(fname=str(font)).get_name()
    fig,axes=plt.subplots(3,2,figsize=(9,7.2),layout='constrained',sharex=True,sharey='row')
    for col,world in enumerate(('223','428')):
        selected=lambda role:[r for r in rows if r['world']==world and r['role']==role]
        import json
        roles=json.loads((out/'decision.json').read_bytes())['role_order'][1:]
        orig,rep,cand=map(selected,roles)
        assert len(orig)==len(rep)==len(cand)==150
        time=[float(r['elapsed_ms'])/1000 for r in cand]
        values=lambda arr,key:[float(r[key]) for r in arr]
        ax=axes[0,col];ax.set_title('场景'+world)
        for group,color,style,label in [(orig,'#344454','-','原路径一'),(rep,'#888888',':','原路径二'),(cand,'#145F85','-','候选修正')]:
            y=[float(r['forward_margin_mm']) if r['forward_margin_mm'] else float('nan') for r in group]
            ax.plot(time,y,style,color=color,label=label,lw=1.6)
        ax.axhline(0,color='#B36B1C',ls='--',lw=1)
        for j,side in enumerate(('left','right'),1):
            ax=axes[j,col];field=side+'_load_bw'
            ax.plot(time,values(orig,field),color='#84929C',lw=1.2,label='原控制一')
            ax.plot(time,values(rep,field),':',color='#414A53',lw=1,label='原控制二')
            ax.plot(time,values(cand,field),color='#145F85',lw=1.8,label='候选')
            if j==2:ax.set_xlabel('从第400拍起的时间（秒）')
    for ax,name in zip(axes[:,0],['前向支撑余量（毫米）','左脚载荷／体重','右脚载荷／体重']):ax.set_ylabel(name)
    axes[0,0].legend(loc='best',frameon=False,fontsize=8,ncol=2);axes[1,0].legend(loc='best',frameon=False,fontsize=8)
    fig.savefig(out/'forward-margin-and-load.png',dpi=175);plt.close(fig)
if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('stage',nargs='?',default='getup_forward_support');main(parser.parse_args().stage)
