# Word usage, boundaries and role selection

[Korean study report](../../docs/2026-12-16/scoped-memory.md)

From the repository root run `python -B studies/scoped-memory/verify.py` with Python 3.10+ for snapshot integrity and aggregate arithmetic. Recomputing features and predictions requires the local project dependencies, checkpoints, and data. Neither text corpora nor checkpoints are distributed here.

V856–857 separate cross-word mixing from scalar attenuation. V858–861 examine sentence-level word senses. V862–864 intervene on the span of contextual memory. V865 tests a linear readout learned from 24 training nouns, with a frozen language head. V866 and V868 explore a projection onto the span of written addresses. V869 independently scores the stored predictions. V859 stopped in reporting, and V860 checked its saved predictions. The V859 report fix is included for inspection only. V867 stopped before inference and is retained as a historical snapshot. V868 corrects its path handling.

A includes supervised nouns. B and D are supplied with deliberately informative usage examples. C receives no such support. P contains uses that should be preserved. The task maps two classes to diagnostic verb substitutions. The positional control can solve all supported choices on these templates. The harder problem of selecting roles independently of position remains open. Results are developmental and include post hoc comparisons. The new studies use fixed network weights and analytical fits.

We used non-review training dependencies and review annotations from [UD English EWT r2.17](https://github.com/UniversalDependencies/UD_English-EWT/tree/r2.17), including [STREUSLE](https://github.com/nert-nlp/streusle) by the corpus contributors, under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). We selected single-token lemmas and aggregated context counts. Diagnostic sentences were authored separately.
