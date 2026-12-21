# Open arguments and natural English coverage

The role decoder reproduced 4,192 authored event strings after development corrections. On the observed English Web Treebank sample it rendered 12 of 771 sentences. In 163 additional sentences a separate probe identified at least one annotated subject, predicate and object. The probe does not assert the resulting proposition. Read the [Korean report](../../docs/2026-12-21/open-arguments.md) for eligibility, first-pass results, interventions and limitations.

Run `python verify.py` from this directory with Python 3.10 or later and assertions enabled to check the file inventory, code compilation, SHA256 and aggregate arithmetic. This verification uses only the public package. Repeating model inference additionally requires the local frozen artifacts, previous modules and data. No checkpoint or raw corpus is distributed.

- V1831 fits alphabetic form features and V1835 fits context predictors. The form channel carries recoverable spelling and has no claim to concept induction.
- V1842, V1853 and V1860 construct separate controlled evaluations. V1865–1867 cover role assignment, intervention and document isolation. V1870–1873 address floating point sensitivity.
- V1874–1884 cover natural text, case and tense corrections, and independent argument observations.
- The verification, stability, web and binding groups in scores.json report separate stages. The first two older authored panels in the verification group used the new form route as their initial comparison. For the context table, the nine rows use combined features, syntax, both fuzzy inputs, prior, context, combined with context removed, combined with prior removed, shifted context, and original central POS.
- Each run used the Windows CPU owner with adaptive memory checks. Sealed local outputs are single-use. All research runs ended. No diffusion training occurred.
