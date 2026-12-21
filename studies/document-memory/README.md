# Document memory and English speaker binding

[Research report in Korean](../../docs/2026-12-21/document-memory.md)

Run `python -B verify.py` here to check source integrity and selected aggregate identities with the Python standard library. This is an offline consistency check. Running the original trials requires the local frozen models, annotated corpora, archived feature files, syntax module dependencies and Windows resource supervisor. The repository contains source and aggregate results. It excludes weights and corpus records.

- V1642–1644 calibrate local and longer contexts on training folds and compare natural noun decisions.
- V1645–1660 test active evidence against periodic and heterogeneous distractors. V1650 stopped on a count assumption. V1651 was never launched. V1652 handles the 31 zero-count candidates.
- V1661–1677 swap two speakers while holding the word multiset and final sentence fixed. The new 192 cases come from twelve nouns with 16 correlated variations per noun. Selectable alternate lexicalizations use a supervised inventory.
- V1678–1684 measure main-clause subjects on previously observed English web panels and train a logistic readout on the historical training partition. The table field `nested` counts sentences with multiple nsubj labels. For the original sentence condition read `readout` for fidelity. The field `hits` always scores a requested substitute, including for the original control.

The corpus and the role intervention use different denominators. Selecting a speaker and selecting a word sense are separate outcomes. The decoder operates on numeric roles, including lexical residuals, and uses a restricted English grammar.
