# Role learning and context-dependent meaning

[Report in Korean](../../docs/2026-12-17/role-context.md) | [Previous study](../auxiliary-scope/README.md)

Run `python verify.py` in this directory with Python 3.10+ to verify file hashes and aggregate results. The research scripts depend on the local Windows research environment, previous model assets, and preprocessed corpora. No private machine paths, raw corpora, checkpoints or individual predictions are distributed in this package.

V1343 trains two small role networks under a fixed budget. V1344–47 compare isolated encoding and readout. V1348–49 hold core predictions fixed and switch the dependency predictor. V1350–51 compare address weights, projected lexical vectors and directional context. V1353 verifies the reported results from local states and outputs. The prior V1146 model remains the baseline.
