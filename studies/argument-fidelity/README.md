# Argument fidelity in a fuzzy English encoder and decoder

[Korean technical report](../../docs/2026-12-17/argument-fidelity.md) | [Previous study](../residual-channels/README.md)

The V1146 role reader is frozen throughout. V1174 selects training cues and inflection metadata. V1175 repairs local attachment conflicts, V1176 reads numerical events, and V1177 independently scores observed panels. V1178 creates controlled examples for V1179 and V1180, with a separate dataset validator and V1181 scorer. V1182 and V1183 correct and verify two plural inputs while preserving the original counts. The V1178 generator ended too quickly to capture its native identity. Its launcher raised a missing-identity error after dataset creation. Model workers were identified and their exits verified.

Run `python verify.py` in this directory to check published aggregates and hashes with the standard library. Model experiments need historical scripts, trained assets and licensed inputs in the local layout. The synthetic generator includes its own word pools. No corpus inputs, per-example logs, trained weights or process records are included. The long examples reuse short clauses and use coordination boundaries. Real web English gains were two events out of 1,195, and wh-questions remain difficult.
