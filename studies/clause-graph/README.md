# Predicate ownership and negation across clauses

[Report in Korean](../../docs/2026-12-21/clause-graph.md) | [Previous study](../anchor-sense/README.md)

Run `python verify.py` here with Python 3.10+ to check the published hashes and aggregate arithmetic. The CPU research scripts depend on the original guarded Windows environment, earlier assets and prepared linguistic resources. The public files document the computation. They exclude raw corpora, private paths, model weights and per-example output logs.

V1365–1407 explore time and coordination between events. V1408–1423 add scoped operators, a trained clause classifier and a speaker representation. V1424–1450 cover matrix polarity, overlapping arguments and modified subjects. V1451–1456 assess nominal transfer and repair dropped matrix negation. V1457 checks stored traces against annotated dependencies locally. Stopped and unlaunched workers are excluded from this snapshot.

The panel names in `scores.json` map to the version numbers in the report. The first frozen measurements on the three successive transfer panels were 249/384, 377/384 and 191/256. Follow-up corrections used these observed examples for design. The English web panels remained difficult, with 6/27 fully matched structural links and 4/27 matching contiguous spans. The 32 whole-sentence matches measure only single-event readout. No diffusion training or neural optimizer update was part of this study.
