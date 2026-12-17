# Can the same features distinguish senses across English words?

[Results in Korean](../../docs/2026-12-17/shared-context.md) | [Previous study](../operator-scope/README.md)

Run `python verify.py` to check file integrity and recompute aggregate identities. Source scripts document the experiments and depend on prior local modules, corpora and generated arrays. Keep sealed runs intact. This directory contains source and aggregate statistics only.

V1230 builds TRAIN contrasts from SemCor annotations. V1231 learns a common projection of 393 context features to 64 coordinates. V1232 learns an English hypernym readout with multiplicative features. V1233 applies it to the entire numerical development stream before scoring. The intervention replaces just the extra 512 coordinates. V1234 stopped after two output files due to a repeated keyword. V1235 reproduced both and completed scoring. V1236 and V1237 add a matched control and a separate pairwise loss. V1238 verifies the raw annotations and the saved predicted words. V1239 checks the rank of the targets after reproducing the earlier top predictions. All arms use the same frozen anchor table.

The predictions are single English words. Full-vocabulary accuracy, the relative order of two known labels, and same-sense comparison measure different things. Pairwise training improves joint first-place retrieval mainly for word and label combinations already observed. Generalization to held-out roots remains weak. The development material has been inspected before.
