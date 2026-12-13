"""Audit real path receipts, solver snapshots, two route recordings and the seven admissions."""
from unittest.mock import patch
import archive_live_first_support_route as archive
from audit_online_route_entries import main as audit
import run_online_second_dwell_route as route
from review_online_second_dwell import main as focus

if __name__=="__main__":
    with patch.object(archive,"stage",route):archive.main()
    audit(route.KEY)
    focus()
