"""Review the common release and the secondary control-400 fork."""
import argparse
import test_getup_first_supported_handoff as stage
from review_getup_terminal_tilt import main

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['video','tracking','score'])
    main(p.parse_args().action,stage,('Current route','Early path 1','Early path 2','First supported sample'))
