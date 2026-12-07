"""Review the common release and the secondary control-335 fork."""
import argparse
import test_getup_settled_leg_tracking as stage
from review_getup_terminal_tilt import main

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['video','tracking','score'])
    main(p.parse_args().action,stage,('Current route','Nominal settle 1','Nominal settle 2','Leg tracking'))
