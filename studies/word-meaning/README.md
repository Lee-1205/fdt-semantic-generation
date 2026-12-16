# Word meaning across contexts

[Findings in Korean](../../docs/2026-12-16/word-meaning.md)

Run `python -B studies/word-meaning/verify.py` from the repository root with Python 3.10+. It checks the aggregate arithmetic and research source hashes. The remaining scripts are snapshots from a Windows lab workspace. Their local dependencies include the original model shards, a pinned tokenizer, the corpus and OS supervision code. No trained state, corpus, full output or local path configuration is distributed here.

The category targets are derived locally from [UD English EWT r2.17](https://github.com/UniversalDependencies/UD_English-EWT/tree/r2.17), including [STREUSLE](https://github.com/nert-nlp/streusle) lexical supersenses by the respective corpus contributors (CC BY-SA 4.0). We filtered non-single-word expressions and aligned to BPE. The hand-authored contrasts are separate from the corpus.

The results cover supervised lexical categories. V819 and V821 have four separate training conditions each. V824 is a post-hoc frozen stress test. The 128 inputs reuse 32 clause pairs in four arrangements. No diffusion, text generation, template answers, external retrieval or Exact memory is used. This is a development study.
