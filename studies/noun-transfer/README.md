# Do learned noun categories control verb choice?

[Study in Korean](../../docs/2026-12-16/noun-transfer.md)

Use `python -B studies/noun-transfer/verify.py` with Python 3.10+ to verify source hashes and reported arithmetic. These are research snapshots. Reproduction depends on local V784 and V821 checkpoints, cached features, tokenizer, companion scripts, memory monitoring and the owned launch environment. No weights or raw web data are included.

The task changes one English token. The labels host and carry are diagnostic substitutes. B nouns were labeled in neutral contexts only, C nouns were excluded from branch training. In results.json the suffixes 0, 1, 2 correspond to A, B and C. old is the common test, new adds unseen constructions. noun is class accuracy, link is the highest attention position, cand is the proposed verb and word is the final emitted verb. swap uses V841 linked and patches representations offline only. Kp and Kc are coupled. Anchor memberships were recorded in one neutral context.
 
We used review annotations from [UD English EWT r2.17](https://github.com/UniversalDependencies/UD_English-EWT/tree/r2.17), including [STREUSLE](https://github.com/nert-nlp/streusle) by the corpus contributors, under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). We selected single-word tags and aligned them with the tokenizer. Experiment prompts were separately authored.
