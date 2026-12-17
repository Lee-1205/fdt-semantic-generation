# Direct assessment of shared fuzzy addresses and contextual meaning

[Report in Korean](../../docs/2026-12-17/anchor-sense.md) | [Previous study](../role-context/README.md)

Run `python verify.py` in this directory with Python 3.10+ to verify file hashes and aggregate results. The research scripts depend on the local Windows research environment, previous model assets, and preprocessed corpora. No private machine paths, raw corpora, checkpoints or individual predictions are distributed in this package.

V1354–55 fix document boundaries and contrast groups. V1356–59 learn and evaluate three context radii and a shuffled-supervision control. V1360–61 score stored decisions. V1362–63 test membership at individual addresses under stratified randomization. V1364 independently recomputes results on the original local data. The aggregate key tree denotes the prior V1262 residual readout. No change to the deployed research baseline.
