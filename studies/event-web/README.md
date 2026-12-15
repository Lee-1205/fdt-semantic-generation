# Rechecking the event and web experiments

[한국어 논문](../../docs/2026-12-15/paper-ko.md) · [웹 영어 오류 분석](../../docs/2026-12-15/web-english.md) · [퍼지 벡터 손실 분석](../../docs/2026-12-15/packet-loss.md)

Run from the repository root with Python 3.10 or later. This check uses the standard library, no model downloads or network access.

```sh
python -B studies/event-web/verify.py
python -B studies/event-web/check_partition.py
```

The check recomputes both paper tables, intersections across event groups and the context swap counts. It also sums paired counts across 318 documents, checks the diagnostic partition and verifies SHA-256 hashes of the study files after normalizing CRLF to LF.

The second check uses [anonymous group sizes](partition_hist.json) for 1,916 rows with lexical targets. For each representation, an entry [[3,1],2] means two groups each with three occurrences of one target and one occurrence of another. The unavoidable error count for that entry is 2 × (4 − 3). [check_partition.py](check_partition.py) computes bounds from these counts. The histograms cannot recover the underlying vectors or test their semantics. The exact FP32 grouping, number masking and paired context comparisons were audited locally on the stored V602 tensors. No additional optimizer steps were taken. Scoring requires the predicted question flag to agree with the target.

| File | Contents |
| --- | --- |
| [event_counts.csv](event_counts.csv) | One row per synthetic item. Event is the family index. A value of 1 in original_view identifies one of the five unedited views. The context column scores the rotated readout from the balancing arm. |
| [document_counts.csv](document_counts.csv) | DEV counts by anonymous source document. The n column excludes overlaps with TRAIN. base6 and new6 are position hits for V598 and V600. six, twenty and group are output hits with 6 fields, 20 fields and grouped ordering. new and lost compare the last two columns. |
| [metrics.json](metrics.json) | Local run hashes, counts by subgroup and intervention, paired intervals and diagnostic categories. No source sentences. The 603 collision tuple includes empty and punctuation-only inputs. The report restricts the discrete bottleneck calculation to nonempty lexical targets. |
| [coverage.json](coverage.json) | Offline label coverage. These counts use reference annotations to test representation capacity, never to train on or generate from DEV. |
| [fields_v574.py](fields_v574.py) | The 12-field fuzzy network and objective from the paper, separated from private checkpoint loaders. |
| [web_ed_v600.py](web_ed_v600.py) · [role_ed_v601.py](role_ed_v601.py) · [web_ed_v602.py](web_ed_v602.py) | Trained and frozen interfaces, role-to-word projection, and attachment prediction. V598 and V599 are retained as controls. |
| [phrase_order.py](phrase_order.py) | V603 grouping. Receives slot values, not sentence offsets. |
| [capacity.py](capacity.py) | Independently computes the structural coverage counts from local TRAIN and DEV CoNLL-U files. |

## Open vocabulary and event binding · V614–625

[Korean study](../../docs/2026-12-15/open.md) · [Anonymized counts](open_counts.json) · [Checks](verify_open.py)

Run `python -B studies/event-web/verify_open.py` from the repository root. It uses the standard library to verify digests, resample documents, check intervention counts and exercise small constructed trees. Only the spelling readout received parameter updates. It retains recoverable orthography, adding 384 bytes per supplemented word. V615 stopped at preflight. V616 used its lexical module with a corrected worker import.

- V614 counts numeric collisions within matched groups. V616 groups include 13 rows with no lexical items. The long subset overlaps other strata. The document indices are anonymous and sorted numerically for paired resampling.
- Authored comparisons in `controls_ed_v615` and `contrasts_ed_v617/619/621` are correlated development probes. The metadata describes intended readings. The generators do not run inside the decoder. The 619 panel has 216 documents, including 12 pairs of sentences.
- The three suffixes 0/1/2 in 617 and 619 refer to V616/V617/V618. For 620 and 621 they denote V616/V618/V620. For 622 they denote V616/V620/V622. The 622 correction uses lemma counts from TRAIN. It is exploratory. The relative-clause score alone can miss a displaced object.
- V623 scores the object, number, addressee and relative pronoun together. Suffix 0 denotes V622. Suffixes 1–4 denote neither change, determiner only, object transfer only and both. This intervention is restricted to the top predicate. V624 fronts a relative object within a unique subtree. `delta` isolates this adjustment directly on V616 and repeats the initial edge check. In V625 suffix 0 keeps the event time in the lower clause and 1 moves it up. Alternative readings are diagnostics and are never selected against the reference for a headline result.
- The local reruns include complete predicted trees and weights. This release contains aggregate evidence, selected source modules and authored probes only. The EWT annotation attribution below applies to the new aggregated counts.

## Variable graphs and currency interventions · V604–613

[Study and interpretation in Korean](../../docs/2026-12-15/graph.md) · [Counts](graph_counts.json) · [Verifier](verify_graph.py)

Run `python -B studies/event-web/verify_graph.py` from the repository root. It checks the release hashes, anonymous document totals, disjoint error partitions, link counts, financial controls, and tiny exhaustive examples. No network or training files are required. The arrays in `intervals` give the lower and upper 95% paired document bootstrap limits for 604−603, 605−604, 606−605, 608−606 and 608−603. The public checks do not re-score private text or retrain the encoders.

- `web_ed_v604.py`, `graph_ed_v604.py`, `data_ed_v604.py` contain the learned link predictor, unordered tree, alignment and authored controls. `order_ed_v605.py` scores local order. The label `phrase` denotes V605 in the counts.
- `type_ed_v607.py` handles signed zero correctly. `partitive_ed_v608.py` edits the lexicalized tree. `graph_bounds.py` is an offline upper-bound diagnostic. It has access to the target for evaluation only. Web `final` and `finalall` use V608 outputs and V604 links. Rows with no lexical items remain in the denominator.
- `membership_ed_v610.py` tests abstention with the stored fuzzy prior. The 611–613 currency study is a separate branch. `money_ed_v611.py` contracts eligible groups after parsing. `atomic_ed_v612.py` groups bounded nonnegative money before parsing. Its common placeholder is internal to the encoder. `direction_ed_v613.py` reorders paired directional phrases after lexicalization.
- `controls_ed_v606.py`, `controls_ed_v611.py` and `controls_ed_v612.py` contain authored probes. Keys beginning with `test_` are new development controls, never the official treebank test split. Currency totals count occurrences including repeated values. Numeric masks on negative amounts are omissions, not evidence of content preservation.
- The source modules are research excerpts. Model-side modules require PyTorch and NumPy, along with the local frozen state. Exact memory and diffusion were off. No sentence-level EWT content or checkpoint is included. EWT-derived summary counts use the attribution and license below.

## Recompute the structural analysis

Use an existing, permitted local copy of [UD English EWT release r2.17](https://github.com/UniversalDependencies/UD_English-EWT/tree/r2.17). Place only the two files below under `research/artifacts/ed_ewt_r217_dec15/` relative to the repository root. Then run `python -B studies/event-web/capacity.py`. The script reads local files only.

| Input | SHA-256 |
| --- | --- |
| en_ewt-ud-train.conllu | `6fe5692f2e02198262483daba0626efe346dd19f0ce6c3ee7728b08af9b90a9c` |
| en_ewt-ud-dev.conllu | `de507882611c54f19934f9a65d654b37f55a5c315da1794b9f13348b28b39c12` |

Structural coverage excludes 13 rows without lexical content. An extra nonlexical slot can pass the position subset check in capacity.py but fail the exact selection screen in the error analysis. This accounts for 227 versus 226.

## Negation scope and argument assignment · V626–647

[Read the Korean study](../../docs/2026-12-15/joint.md) or run
`python -B studies/event-web/verify_joint.py` from the repository root with Python 3.10+.
This checks the arithmetic in [joint.json](joint.json), probes a scope reversal
on a constructed graph and verifies hashes. Local training states and individual
web sentences are excluded.

On 1,929 previously observed EWT development sentences, complete labelled links
and normalized output passed together on 466 baseline sentences, 493 with V629
and 525 after changing the order model. The last setting passed 0 of 199 sentences
longer than 24 lexical items. A separate, authored contrast test exposed a collision
between negation and adverb scope. On a second set, a hand-coded three-state
signal derived from relative order distinguished 20 of 20 pairs. Both outputs
matched on 19 pairs, and both outputs and the selected roles and operators
matched on 18. The signal addresses a narrow construction. Further combined
rules were examined on these same observations.

## Scope and attribution

The code excerpts supporting the models require PyTorch. The measured training environment used PyTorch 2.10.0 on CPU. The frozen character encoder, prior weights, training checkpoints, native process logs, and unredacted development records stay local. The public check establishes consistency of the aggregate evidence. It cannot re-run the original training or certify a new generalization result. The earlier November diffusion experiments remain separate.

Universal Dependencies English Web Treebank annotations © 2013–2021 The Board of Trustees of The Leland Stanford Junior University. [Source and rights](https://github.com/UniversalDependencies/UD_English-EWT/blob/r2.17/README.md). EWT-derived aggregates in this directory are distributed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Changes include token alignment, slot extraction, grouping and statistical aggregation. The underlying texts have separate rights and are excluded. The license statement for these aggregates does not relicense other repository contents.
