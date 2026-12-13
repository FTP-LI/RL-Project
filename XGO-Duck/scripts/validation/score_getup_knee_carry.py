"""Verify the duration change, excluding the first pulse already present in both controls."""
import test_getup_standing_knee_carry as stage
from score_getup_knee_history import score, components, audit

if __name__=="__main__":
    score("score",stage)
    components(stage.STAGE)
    audit(stage)
