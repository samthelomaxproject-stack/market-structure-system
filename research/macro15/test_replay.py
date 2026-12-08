"""Exercise the archive CLI, not just the price classifier."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

class TestReplay(unittest.TestCase):
    def test_completed_developing_and_empty_previous_bucket(self):
        date = "2026-11-30"

        def minute(clock, price):
            return dict(t=f"{date}T{clock}:00+00:00", o=price, h=price,
                        l=price, c=price, v=1)

        with TemporaryDirectory() as temp:
            root = Path(temp)
            days = ["2026-11-30", "2026-12-01", "2026-12-02",
                    "2026-12-03", "2026-12-04"]
            (root / "calendar.json").write_text(json.dumps([
                dict(open=f"{d}T14:30:00+00:00", close=f"{d}T21:00:00+00:00")
                for d in days
            ]))
            data = dict(source="alpaca", feed="iex", adjustment="raw")
            archive = json.dumps(dict(
                minute=data, daily=data, macro={"TEST": []},
                rows={"TEST": [minute("14:30", 10), minute("14:44", 999),
                               minute("15:00", 20)]},
            )).encode()
            (root / "fixture.json").write_bytes(archive)
            (root / "manifest.json").write_text(json.dumps(dict(completed={
                "TEST": dict(batch="fixture.json",
                             raw_sha256=hashlib.sha256(archive).hexdigest())
            })))
            subprocess.run([
                sys.executable, "-B", str(Path(__file__).with_name("replay.py")),
                "--archive", str(root), "--manifest", str(root / "manifest.json"),
                "--output", str(root / "out"),
            ], check=True, capture_output=True, text=True)
            rows = json.loads((root / "out/batches/fixture.json").read_text())["rows"]
        checkpoints = {(r["bucket"], r["state"]): r for r in rows}
        self.assertNotIn((1, "completed"), checkpoints)
        partial = checkpoints[0, "developing"]
        final = checkpoints[0, "completed"]
        self.assertEqual((datetime.fromisoformat(partial["at"]).astimezone(timezone.utc).strftime("%H:%M"), partial["ohlc"]["high"], partial["observed"]),
                         ("14:31", 10, 1))
        self.assertEqual((datetime.fromisoformat(final["at"]).astimezone(timezone.utc).strftime("%H:%M"), final["ohlc"]["high"], final["observed"]),
                         ("14:45", 999, 2))
        for state in ("completed", "developing"):
            self.assertIsNone(checkpoints[2, state]["previous"])
