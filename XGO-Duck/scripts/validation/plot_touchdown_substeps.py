"""Plot the solver-clock samples from the exported lesson CSV files."""
import argparse
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report', type=Path)
    args = parser.parse_args()
    with (args.report/'events.csv').open() as f:
        events = list(csv.DictReader(f))
    with (args.report/'substeps.csv').open() as f:
        rows = list(csv.DictReader(f))
    fig, axes = plt.subplots(1,2,figsize=(10,3.9),layout='constrained')
    names = [('full','0','Full / 0'),('half','0','Half / 0'),('early','0','Early end / 0'),
             ('original','0','Original / 0'),('original','1','Success / 1')]
    for (group,env,name), style in zip(names,['-','--','-.',':','-']):
        event, = [r for r in events if r['group']==group and r['env']==env]
        for ax,foot in zip(axes,['right','left']):
            matched = [r for r in rows if r['group']==group and r['env']==env and r['foot']==foot]
            if foot=='right' and env=='1':
                continue
            anchor = float(event['first_1N_ms']) if foot=='left' else 0
            values = [(float(r['solve_end_ms'])-anchor,float(r['vertical_N'])) for r in matched]
            lo,hi = (-15,55) if foot=='left' else (1440,1480)
            x,y=zip(*[(t,v) for t,v in values if lo<=t<=hi])
            ax.plot(x,y,style,marker='.',label=name)
    for ax,title,xlabel in zip(axes,['Right foot touchdown','Left foot after transfer'],
                               ['Time since reset (ms)','Time from right foot reaching 1 N (ms)']):
        ax.set(title=title,xlabel=xlabel,ylabel='Vertical ground force (N)')
        ax.legend(frameon=False,fontsize=8)
        ax.grid(axis='y',alpha=.2)
    fig.savefig(args.report/'loads.png',dpi=180)

if __name__=='__main__':
    main()
