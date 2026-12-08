# Macro trend + 15-minute overextension (offline research)
See [method.md](method.md). This package is isolated from all production code.
No network client, credentials, alert integration, order functions, or new
opportunity-resolution rules are included.

From the repository root, run the focused tests:
`python3 -B -m unittest discover -s research/macro15`.

Pass local archive and manifest paths to `research/macro15/replay.py --archive DIR
--manifest FILE --output DIR --limit N` (Python 3.11); `--batch NAME` repeats
a named batch. The archive holds raw IEX minute and native daily batches plus
calendar.json; the manifest's completed symbol entries supply batch and SHA-256.
Data are not included. Use `research/macro15/report.py --output DIR` to summarize
and generate review charts. Main panels contain only candles available at the
selected checkpoint; a developing candle's final bar belongs in the later panel.
Labels are Eastern availability times, not candle opens.

Retained Nov 30–Dec 4, 2026 development evidence: 496 symbols, 2,480
symbol-sessions. Completed snapshots: 4,014 supported by the research proxy,
38,625 unsupported, 21,178 uncertain. Across completed and developing
checkpoints, 4,366 distinct flagged symbol-buckets. These are exploratory
classifications, not independently verified opportunities or trading performance.
