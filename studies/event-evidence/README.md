# Shared anchors, event detection and temporal adjuncts

[Korean architecture and diagnostics](../../docs/2026-12-17/event-evidence.md) | [Earlier study](../question-scope/README.md)

Run `python verify.py` to check package hashes, event totals, role exchanges and detection errors from the aggregate data. The model is a small experimental branch with an existing frozen grammar and role network. Training here fits two regularized linear models on frozen signals. The three inputs are prior, context and grammar, with exact recall disabled. The output stage receives typed numerical packets.

V1199 generates diagnostic material. V1200–1203 are preserved for provenance only. They contain the original indexing bug in the agreement features. Use evidence_ed_v1204 and compare_ed_v1206 for the corrected computation. V1204 verifies all six affected columns against a separate child enumeration and all 88 unaffected columns against V1200. V1205 fits the classifiers. V1206–07 evaluate corrected packets, reusing V1203 outputs only for SHA-identical packets. V1209's statistics worker failed due to variable shadowing and is omitted. Its independent numeric helper valency_ed_v1209 is used with V1210 training statistics. V1211–13 test how often a temporal adjunct is read as an object. V1214 audits local files, controls and reversals.

The research drivers rely on earlier modules, trained assets, local English data and the original Windows research directory layout. They are included for review. The package excludes weights, licensed text collections, per-row output logs and machine records. The authored stimuli contain finite sets of English names and vocabulary. These are development observations. The temporal comparison was designed after inspecting an error.
