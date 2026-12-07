"""Score the repeated 896-world release separately from its one-packet diagnostics."""
from unittest.mock import patch
import probe_first_pitch_packet as experiment
import score_pitch_hold_development as scorer


if __name__=="__main__":
    with patch.multiple(scorer.stage,KEY=experiment.KEY,PLAN=experiment.PLAN,REPORT=experiment.REPORT,STAGE=experiment.STAGE):
        scorer.main("score")
