# Do contextual distinctions reach the English output?

[한국어 보고서](../../docs/2026-12-21/context-output.md)

The frozen encoder supplies two fuzzy channels. We computed 39,028 training contexts for noun senses and compared several readers on a previously observed development stream. In the full noun task, separate left and right contexts produced 6,524 correct decisions out of 12,960. The within-group rotation gave 6,286 and the frequency baseline gave 6,868. The same reader chose intended alternatives for 46 of 80 controlled English sentences when restricted to senses with another attested expression. All 80 original forms were recoverable in that grammar.

The audit separates a missing context prototype, an available prototype with the wrong selection, a sense without a supported alternative, and a failed realization. Only the last of these specifically tests output errors after selection. Some alternatives accepted by the author rubric do not preserve all nuances. See the Korean report for details.

In 11 of 40 negation pairs the left/right reader changed the noun sense. The corresponding content words had identical prior addresses and weights. V1598 reconstructed the original decisions from saved fields and separated dropping the subject from adding the two auxiliary positions. Aligning the noun context made all 40 decisions consistent by construction. Only 24 pairs then had correct choices in both sentences. The last comparison uses score arithmetic on stored values. It has no new decoder outputs.

Use `python verify.py` for public file checks and numerical consistency. This package contains the three completed CPU diagnostics V1589–1591 and reviews V1593, V1597 and V1598. Local code requires the original Windows environment, archived assets and licensed data. No raw documents or weights are distributed. No new training of the neural model, decoder or diffusion model occurred.
