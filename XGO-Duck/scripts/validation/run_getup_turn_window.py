"""Replay two original branches and record contact moments from 300 to 640 ms."""
import argparse
from run_getup_support_moment import ROOT,main

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('actions',nargs='+',choices=['freeze','sample'])
    for action in parser.parse_args().actions:
        main('probe',action,family='getup_turn_window',out=ROOT/'records/reports/getup-turn-window',
             probe_end=132,wrench_window=(115,132))
