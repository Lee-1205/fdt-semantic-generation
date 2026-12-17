# How does prior coverage affect English word selection?

[Study report in Korean](../../docs/2026-12-17/output-transfer.md) | [Previous study](../shared-context/README.md)

Run `python verify.py` from this directory to check hashes, paired counts, score decomposition and rank statistics using Python's standard library. The experimental scripts document the local pipeline. Running the models requires previous modules including metric_ed_v1231 and product_ed_v1232, corpora and intermediate arrays. This package excludes text, individual predictions and checkpoints.

The task is choosing one English hypernym among 1,662 candidates on previously inspected development documents. Switching calibration based on coactivation of prior anchors raised accuracy from 25.25% to 30.81% at the 17,399 sites with a supported target. Including all 28,375 annotated sites gives 18.89%. Most additional hits were on familiar lemmas. On 865 directed comparisons with lemmas held out from readout fitting, joint success fell from three to one. Reducing the shared score offset recovered the two losses while reducing single-site accuracy on those held-out lemmas. We retain both versions for research.

V1240–1243 test shared output coordinates and ranking against all negatives. V1244–1248 compare document and prior-based folds. V1247 stopped when the loss increased and V1248 used backtracking. V1249 stopped under a composite guard, with the specific trigger unresolved. V1250–1252 applied the scoring function in three sections. V1253–1257 test coactivation and audit the results. V1258–1259 separate common offsets from contextual terms. V1261 corrects a missing variable in V1260 and verifies the stored predictions. The package omits superseded failed entry points.
