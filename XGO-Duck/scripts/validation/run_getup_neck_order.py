"""A single neck pitch target increase at the common 60ms command reversal."""
import sys
from analyze_getup_neck_order import KEY,OUT
from run_getup_support_moment import main
if __name__=='__main__':
    for action in sys.argv[1:]:
        main('formal',action,family=KEY,out=OUT,candidate='neck-pitch-candidate')

