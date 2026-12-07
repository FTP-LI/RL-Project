"""Verify the terminal route receipts, clips, delivered targets and first-support handoffs."""
from unittest.mock import patch
import archive_live_first_support_route as audit
import run_online_route_with_entry_receipts as current


if __name__=="__main__":
    with patch.object(audit,"stage",current):
        audit.main()
