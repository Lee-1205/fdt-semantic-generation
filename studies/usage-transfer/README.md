# Does word usage survive fuzzy memory?

[Korean report](../../docs/2026-12-16/usage-transfer.md)

Run `python -B studies/usage-transfer/verify.py` with Python 3.10+ to verify source hashes and aggregate arithmetic. Research snapshots require local checkpoints and companion scripts for full reproduction. The verification command requires only the standard library. No raw web text or weights are included.

The controlled study teaches the two categories on A only. B and D receive eight authored co-occurrences per noun. C receives none. The new D panel uses hold, with host and carry as diagnostic substitutions. In results.json fresh.word counts the final choice, fresh.exact counts whole sentences and patch compares the same trained model with different persistent usage values. web refers to an unchanged earlier head. web_nouns is a separate lemma-level CPU study of natural dependency contexts with 605 labeled training nouns and 48 other nouns. It uses no neural updates. Results concern one shared seed, a small development panel and one-token nouns.

We used non-review training dependencies and review annotations from [UD English EWT r2.17](https://github.com/UniversalDependencies/UD_English-EWT/tree/r2.17), including [STREUSLE](https://github.com/nert-nlp/streusle) by the corpus contributors, under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). We aggregated context counts and selected single-token lemmas. Experiment prompts were separately authored.
