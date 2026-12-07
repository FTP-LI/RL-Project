"""Review the common release and the secondary control-400 fork."""
import argparse
import test_getup_dwell_timing as stage
from review_getup_terminal_tilt import main

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['video','tracking','score'])
    main(p.parse_args().action,stage,('Current route','Full dwell 1','Full dwell 2','Shorter dwell'))
