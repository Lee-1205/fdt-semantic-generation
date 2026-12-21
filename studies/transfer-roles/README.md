# Transfer roles and word senses

[Research note in Korean](../../docs/2026-12-21/transfer-roles.md)

This small English E/D study contains a restricted role encoder and renderer, plus separate readouts of fuzzy lexical and contextual features. The readouts are diagnostic. None of their labels are fed to the renderer.

- V1549–1555 cover reported transfers, grammatical voice, missing roles, names, frequency evidence, and slot interventions.
- V1556–1563 cover a second controlled panel and a historical Tatoeba English subset, with abstention counts and changes to morphology and case.
- V1564 used a local manual assessment of decoded rows and is omitted from distribution. V1565 fits four cross-corpus noun diagnostics.
- V1566–1568 compare five-fold held-root predictions from SemCor training annotations. Each fold excludes matching predicted roots and spellings from probe targets. Clusters use unlabeled train and development mappings. Reference labels are read in V1569. The lexical material has historical exposure. All comparisons are exploratory.
- V1569 checks input digests, saved outputs, role changes, group membership and paired results. Only aggregate scores are published. The experiments require local corpora, prior modules, model assets, and the Windows CPU supervisor.

From this directory run `python -B verify.py` to check the exported package and metric identities using only the standard library. This check uses archived aggregates. The original annotations, audit indices, per-example scores, checkpoints, local paths and process inventory stay local.

In `scores.json`, `identical.cols` lists the readouts and `identical.rows` names the metrics in each group's matrix. The primary estimates are unweighted means over 73 matched groups. Resampling uses 72 spellings. Ranking uses half credit for ties. Joint correctness requires two separate correct decisions. A static shift leaves the matched ordering unchanged. The measured trade-off concerns a linear readout of two broad sets of noun classes. It does not establish general word-sense disambiguation. The natural sentence panel measures normalized text agreement with abstentions included in its denominator.
