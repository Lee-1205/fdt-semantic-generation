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

## Recompute the structural analysis

Use an existing, permitted local copy of [UD English EWT release r2.17](https://github.com/UniversalDependencies/UD_English-EWT/tree/r2.17). Place only the two files below under `research/artifacts/ed_ewt_r217_dec15/` relative to the repository root. Then run `python -B studies/event-web/capacity.py`. The script reads local files only.

| Input | SHA-256 |
| --- | --- |
| en_ewt-ud-train.conllu | `6fe5692f2e02198262483daba0626efe346dd19f0ce6c3ee7728b08af9b90a9c` |
| en_ewt-ud-dev.conllu | `de507882611c54f19934f9a65d654b37f55a5c315da1794b9f13348b28b39c12` |

Structural coverage excludes 13 rows without lexical content. An extra nonlexical slot can pass the position subset check in capacity.py but fail the exact selection screen in the error analysis. This accounts for 227 versus 226.

## Scope and attribution

The code excerpts supporting the models require PyTorch. The measured training environment used PyTorch 2.10.0 on CPU. The frozen character encoder, prior weights, training checkpoints, native process logs, and unredacted development records stay local. The public check establishes consistency of the aggregate evidence. It cannot re-run the original training or certify a new generalization result. The earlier November diffusion experiments remain separate.

Universal Dependencies English Web Treebank annotations © 2013–2021 The Board of Trustees of The Leland Stanford Junior University. [Source and rights](https://github.com/UniversalDependencies/UD_English-EWT/blob/r2.17/README.md). EWT-derived aggregates in this directory are distributed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Changes include token alignment, slot extraction, grouping and statistical aggregation. The underlying texts have separate rights and are excluded. The license statement for these aggregates does not relicense other repository contents.
