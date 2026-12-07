"""Review the common release and the secondary control-335 fork."""
import argparse
import test_getup_supported_neck_return as stage
from review_getup_terminal_tilt import main

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['video','tracking','score'])
    main(p.parse_args().action,stage,('Current route','Folded neck 1','Folded neck 2','Supported neck return'))
