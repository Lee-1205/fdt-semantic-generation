# Do fuzzy word representations separate meanings or articles?

[Study report in Korean](../../docs/2026-12-16/lexical-transfer.md)

Run `python -B studies/lexical-transfer/verify.py` from the repository root with Python 3.10+ to check source hashes and the arithmetic across conditions. The files are research snapshots. GPU reproduction requires the local V784 and V821 weights, companion modules in the previous study, frozen intermediate tensors, local corpus, tokenizer, memory guards and supervised launch environment. Checkpoints and web text stay local.

The 10 verbs have one chosen substitute per reading. In results.json, arms.*.both names the changed frame plus changed cue panel. The inner both counter requires both readings to be correct (four correct positions for the paired order test). margin is V830 before edit restriction. frozen is that branch with the V784 packet veto. balanced is V837 with the same veto; balanced_raw excludes the veto. The V834/V837 challenge scores both include the veto. The familiar/observed/fresh buckets describe authored cue combinations and may share component words. No external retrieval, Exact copying or diffusion was active.

We used review annotations from [UD English EWT r2.17](https://github.com/UniversalDependencies/UD_English-EWT/tree/r2.17), including [STREUSLE](https://github.com/nert-nlp/streusle) by the corpus contributors, under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). We selected single-word tags and aligned them with the tokenizer. Experiment prompts were separately authored.
