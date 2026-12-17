# Shared anchors and grammatical scope in English questions

[Korean report with model diagram](../../docs/2026-12-17/question-scope.md) | [Previous study](../argument-fidelity/README.md)

The original role network stays frozen in all conditions. V1184 intervenes on grammar. V1185 fits two small linear predictors on masked training forms. V1186 generates evaluation inputs. V1188 and V1189 compare two learned corrections with a baseline and exchange numerical roles after encoding. V1191 scores the outputs. The earlier V1187 launcher failed due to name shadowing and the V1190 evaluator had a JSON serialization error. The shared V1187 module is used by V1188.

V1192 restricts changes to candidate inversion constructions. V1193 checks nominal number using training inflections. V1194 audits positions and output. V1195 crosses 18 names and 64 question frames. V1196 changes only the name signal to the role reader while retaining contextual information and the lexical path to output. V1197 and V1198 decode and independently check the new numerical packets. The name intervention is diagnostic. No general suppression is enabled.

Run `python verify.py` here to check hashes, aggregate counts and paired outcomes. Reproducing inference requires the historical local directory layout with the previous study modules, licensed inputs and weights. This package omits private corpora, per-input records, model weights and machine logs. The generators contain synthetic word lists. The Korean report describes aggregate checks and illustrative synthetic inputs. The observed real web panel gained one supported clause in 1,195. Longer synthetic samples join independent events.
