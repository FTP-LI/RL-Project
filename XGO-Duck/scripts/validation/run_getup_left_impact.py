"""Test the opposite neck pitch sign, holding time, magnitude and eligibility fixed."""
import argparse
from run_getup_support_moment import main as run,ROOT

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('actions',nargs='+',choices=['freeze','sample','score'])
    parser.add_argument('--observer-retry',action='store_true',help='Same frozen intervention after an interrupted observation')
    args=parser.parse_args()
    key='getup_left_impact_observer_retry' if args.observer_retry else 'getup_left_impact'
    folder=ROOT/'records/reports/getup-left-impact'
    if args.observer_retry:
        folder=folder/'observer-retry'
        folder.mkdir(exist_ok=True)
        (folder/'decision.json').write_bytes((folder.parent/'decision.json').read_bytes())
    for action in args.actions:
        run('formal',action,family=key,out=folder,candidate='neck-reverse')
