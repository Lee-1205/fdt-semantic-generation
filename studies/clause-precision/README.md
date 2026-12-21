# Clause precision check

A document-fold logistic verifier tests whether a proposed six-role link should be withheld. Only this verifier uses cross-fitted scores. The first-stage parser and ranker have already seen the training documents. EWT false positives fell from 17 to 10 at the cost of one correct link. All nine correct links with emitted text stayed available. The decoder was unchanged.

See the [Korean report](../../docs/2026-12-21/clause-precision.md) and the [parent study](../clause-scope/README.md). Use `python verify.py` for offline evidence checks. The corpus and local model files are excluded.
