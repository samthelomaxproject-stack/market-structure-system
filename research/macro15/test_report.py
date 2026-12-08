import unittest
from report import chart_split

class TestCutoff(unittest.TestCase):
    def test_developing_uses_partial_not_final(self):
        earlier = dict(at="2026-12-04T15:00:00+00:00", bucket=1)
        partial = dict(at="2026-12-04T10:10:00-05:00", bucket=2)
        final = dict(at="2026-12-04T15:15:00+00:00", bucket=2)
        later = dict(at="2026-12-04T15:30:00+00:00", bucket=3)
        self.assertEqual(chart_split([earlier, final, later], partial),
                         ([earlier, partial], [final, later]))

    def test_completed_cutoff_no_duplicate(self):
        now = dict(at="2026-12-04T15:15:00+00:00", bucket=2)
        self.assertEqual(chart_split([now], now), ([now], []))
