# Anchor learning and transaction roles

[한국어 보고서](../../docs/2026-12-21/anchor-trajectory.md)

V1539 replays eight historical dictionary updates from frozen input vectors. V1540 rechecks broad category enrichment at each step. V1541 holds 328 queries fixed across representations. V1534 and V1536–1538 test role order, a manually specified transfer construction and independent decoding. V1535 stopped before computation and is excluded here. V1543–1548 examine a weak direction estimator with excluded verb roots. The direction estimator remains experimental.

Run `python verify.py` in this directory for integrity and aggregate checks. This package contains diagnostic source snapshots. The private corpora, model assets, raw per-item results and local owner environment stay outside the public repository. Full local reruns require those files. The aggregate check uses only the Python standard library.
