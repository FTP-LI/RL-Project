"""Review the common release from control 175."""
import argparse
import test_getup_measured_fork_paths as stage
from review_getup_terminal_tilt import main

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['video','tracking','score'])
    main(p.parse_args().action,stage,('Current route','Stored path A','Stored path B','Measured path'))
