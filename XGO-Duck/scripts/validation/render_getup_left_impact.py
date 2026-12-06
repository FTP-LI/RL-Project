"""Render the negative neck pulse from 2 ms native states and the matched references."""
from pathlib import Path
import argparse
import analyze_getup_neck_order as neck
from render_getup_support_moment import main as render


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    neck.OUT=args.output
    key='getup_left_impact_observer_retry'
    neck.analyze(key,'formal')
    render(key,args.output,neck=True)

if __name__=='__main__':
    main()
