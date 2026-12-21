# Clause fidelity and lexical contrasts

[한국어 분석](../../docs/2026-12-21/clause-semantics.md)

This snapshot records 24 bounded CPU checks and four aggregate reviews from the small English experimental branch. The neural parser and anchor bank stayed frozen. V1505 stopped with a local variable collision. The corrected run starts at V1506. V1514 is retained for comparison with V1515, which fixes a quantity and recipient regression. V1530 and V1532 are diagnostic projections only.

Run `python verify.py` in this directory with Python 3 to check package hashes and internal consistency of the saved aggregates. The check works offline. The experimental drivers require the local frozen checkpoints, previous artifacts and Windows supervisor. Raw datasets, model weights and machine-specific evidence remain local.

## Reading the results

- FIDELITY tracks the same selected predicate and argument links across output versions. A verbalized link can cover a fragment. The long controls count authored variants under a controlled grammar.
- MEMORY perturbs neural inputs with marker eligibility held constant. Its contrast scores precede quotation head repair.
- SEMANTICS includes the second-stage candidate classifier, 48 authored lexical contrasts, and a repeat audit of the anchor statistics.
- SIMILARITY contains rank correlations and WordNet antonym controls for the same static word inventory. Counts with the name unseen refer only to words excluded from the V1222 ridge fit. The word bank already covers them.

See [SimLex-999](https://aclanthology.org/J15-4004/) by Hill, Reichart and Korhonen (2015), [Princeton WordNet](https://wordnet.princeton.edu/), [UD English ParTUT](https://github.com/UniversalDependencies/UD_English-ParTUT/tree/r2.17), [UD English EWT](https://github.com/UniversalDependencies/UD_English-EWT/tree/r2.17) and [UD English LinES](https://github.com/UniversalDependencies/UD_English-LinES/tree/r2.17) for source documentation.
