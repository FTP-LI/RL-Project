"""Compare both first standing packets on one live frame, including identical controller memory."""
import csv
from copy import copy
from unittest.mock import patch
import numpy as np
import record_native_stand_transfer as capture
from check_getup_early_settled_dwell import Replay
from review_native_stand_transfer import CASES, OUT


class FrameCaptured(Exception):
    pass


def main():
    rows = []
    native = Replay.step
    for seed, world in CASES:
        def probe(law, w, k, short, path, q, v, sensed, previous, feet, head):
            args = w, k, short, path, q, v, sensed, previous, feet, head
            if law.count + 1 < law.r["gate"]["consecutive"]:
                return native(law, *args)
            alternate = copy(law)
            alternate.integral = law.integral.copy()
            alternate.law = copy(law.law)
            alternate.law.reference = dict(law.law.reference)
            alternate.history = previous - law.r["stand"]
            base_packet = native(law, *args)
            if law.entry is None:
                return base_packet
            assert k == law.entry
            other_packet = native(alternate, *args)
            assert alternate.entry == law.entry
            for j, joint in enumerate(law.r["names"]):
                rows.append(dict(seed=seed, world=world, internal_control=k, joint=joint,
                                 original_raw_rad=law.history[j], carried_raw_rad=alternate.history[j],
                                 original_packet_rad=base_packet[j], carried_packet_rad=other_packet[j],
                                 packet_delta_rad=other_packet[j]-base_packet[j]))
            raise FrameCaptured

        with patch.object(Replay, "step", probe):
            try:
                capture.main(seed, world)
            except FrameCaptured:
                print("paired first standing packet", seed, world, flush=True)
            else:
                raise RuntimeError("missing first standing packet")
    with (OUT/"first-history-packets.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
