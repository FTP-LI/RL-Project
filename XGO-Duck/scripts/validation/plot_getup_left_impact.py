"""Plot pre-solve sole clearance and post-solve vertical load on the same interval clock."""
import argparse
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    with (args.out/'impact.csv').open() as f:
        rows=list(csv.DictReader(f))
    fig,axs=plt.subplots(2,2,figsize=(9,5.5),layout='constrained',sharex=True,sharey='row')
    for col,scene in enumerate(('297','677')):
        axs[0,col].set_title('Scene '+scene)
        for role,style in [('original-first','-'),('original-repeat','--'),('neck-pitch-candidate',':')]:
            points=[r for r in rows if r['scene']==scene and r['branch']==role and 74<=int(r['solve_end_ms'])<=92]
            for row,key in enumerate(('entry_gap_mm','normal_N')):
                axs[row,col].plot([int(r['solve_end_ms']) for r in points],[float(r[key]) for r in points],
                                  style,marker='.',label=role)
        axs[1,col].set_xlabel('End of solve interval (ms)')
    axs[0,0].legend(frameon=False,fontsize=8)
    axs[0,0].set_ylabel('Entry sole clearance (mm)')
    axs[1,0].set_ylabel('Solved left foot force (N)')
    fig.savefig(args.out/'impact.png',dpi=160)

if __name__=='__main__':
    main()
