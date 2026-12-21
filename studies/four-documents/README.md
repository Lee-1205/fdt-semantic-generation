# Four-document sense matching

[한국어 연구 보고서](../../docs/2026-12-21/four-documents.md)

V1584–1588 and the V1592 review investigate two distinct claims. English words from related categories share prior anchors. Different readings of one word can also have related contexts. We held the spelling, inflection mark, estimated family, prior and broad class constant, drew two occurrences per sense from four different documents and compared the three possible pairings. The existing development set supplies 4,909 overlapping comparisons from 207 spellings.

The current context channel gave 40.84% against 33.33% chance. An auxiliary read that pools left and right prior vectors separately gave 47.88% against 41.41% after matched vector reassignment. Removing recurring neighbors gave 40.40% against 35.26%. The effect was concentrated in verbs. The new supervised projection failed to beat its shuffled-pair control on the development set. We kept the existing model unchanged.

Run `python verify.py` with standard Python for integrity and arithmetic checks. The worker source documents a local experiment and depends on earlier frozen artifacts, local Windows supervision and licensed data. The public package contains source and aggregate measurements only. No V1589–1591 experiment ran. The pre-launch checks stopped on disk headroom and available RAM. No new decoder or diffusion result is claimed.
