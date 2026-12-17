# English role binding and clause order

[Architecture and findings in Korean](../../docs/2026-12-17/english-binding.md) | [Previous role readout](../english-role-transfer/README.md)

V1144 and V1145 separate training annotations from fuzzy inputs. V1146 trains two matched readers on the same 10,281 English Web Treebank sentences. V1148 reads English from saved states using the shared readout module from V1147. The first CPU driver stopped on a clock variable collision and was superseded by V1148. V1149 independently checks saved training and role scores. V1150 through V1152 add typed, single-level modifiers and test changes in the numeric packet. V1153 and V1154 check reference alignment, channel use and a finite-sample order bound.

Run `python verify.py` in this directory to check file integrity and arithmetic on published aggregates using the Python standard library. Training and full evaluation require local assets, earlier modules and supervised execution on Windows. This folder contains study source snapshots and aggregate measurements. Corpus text, individual predictions, local paths, checkpoints and system logs stay local.

In results.json the four counts per subgroup are eligible events, detected centers, correct role sites and correct sites with matching lowercased English heads. The two document resampling entries use sites, then sites with English. Both evaluation panels were seen during research. The exchange and swap tests use separate denominators. The clause score allows contracted negation only in its normalized variant. The order bound applies to deterministic permutations using only the observed sequence of slot types.
