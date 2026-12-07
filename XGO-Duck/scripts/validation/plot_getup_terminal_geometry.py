"""Show how the planned-to-measured tilt gap splits in each foot's frame."""
import argparse
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.text import Text

def main(out):
    try:
        from kernel import apply_figure_style
        apply_figure_style(sizes=(11,10,9))
    except ImportError:
        plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    for path in (Path('/mnt/c/Windows/Fonts/msyh.ttc'),Path('C:/Windows/Fonts/msyh.ttc')):
        if path.is_file():
            font_manager.fontManager.addfont(str(path))
            plt.rcParams['font.family']=font_manager.FontProperties(fname=str(path)).get_name()
            break
    with (out/'terminal-foot-and-leg.csv').open() as f:rows=list(csv.DictReader(f))
    roles=json.loads((out/'decision.json').read_bytes())['role_order']
    fig,ax=plt.subplots(figsize=(7.4,4.2),layout='constrained',dpi=150)
    colors=('#59636e','#067176','#a5581b')
    labels=[];points=[]
    for w in ('223','428'):
        for role,label in zip((roles[1],roles[-1]),('原控制第一遍','候选')):
            for foot,side in [('left','左脚'),('right','右脚')]:
                row=next((r for r in rows if r['world']==w and r['role']==role and r['foot']==foot and r['state']=='550'),None)
                if row:
                    labels.append(w+'  '+label+'  '+side);points.append([float(row['foot_pose_tilt_deg']),float(row['leg_shape_tilt_deg']),float(row['actual_tilt_deg'])-float(row['planned_tilt_deg'])])
    for i,(label,mark,col,offset) in enumerate(zip(('脚掌姿态','腿部形状','总偏差'),('o','s','D'),colors,(-.19,0,.19))):
        ax.scatter([p[i] for p in points],[j+offset for j in range(len(points))],label=label,c=col,marker=mark,s=27,zorder=3)
    ax.set_yticks(range(len(labels)),labels);ax.invert_yaxis();ax.axvline(0,color='#83878d',lw=.8)
    ax.grid(axis='x',alpha=.20);ax.set_xlabel('对躯干倾角偏差的贡献（度）');ax.set_title('第550拍的躯干倾角',loc='left',pad=30)
    ax.legend(loc='lower left',bbox_to_anchor=(0,1),ncol=3,frameon=False,borderaxespad=0)
    fig.canvas.draw();rend=fig.canvas.get_renderer()
    texts=[t for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip()]
    boxes=[t.get_window_extent(rend) for t in texts]
    assert not [(texts[i].get_text(),texts[j].get_text()) for i in range(len(boxes)) for j in range(i) if boxes[i].overlaps(boxes[j])]
    fig.savefig(out/'terminal-geometry.png');plt.close(fig)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('directory',type=Path);main(p.parse_args().directory)
