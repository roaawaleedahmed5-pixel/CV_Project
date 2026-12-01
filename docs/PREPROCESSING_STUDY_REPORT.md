# CSE480 Milestone 1 — Handcrafted preprocessing study

## Objective and protocol
Oxford-IIIT Pet, 37 breeds; fixed seed-42 stratified TRAIN/VAL split (2944/736) and official TEST (3669). The assignment (Project Description Fall 26, Milestone 1 sections 1, 2, 5–8) requires a fixed descriptor and Euclidean 1-NN with TRAIN feature standardization. TA clarification as relayed by the team: extract the three handcrafted families together and select one shared recipe. All experiments use the same manifest order, RGB loader, bicubic stretch first, fixed descriptor settings, no mRMR and no TEST evaluation. Round 1 changes one operation relative to baseline; rounds 2–3 are supplementary resolution/parameter and interaction investigations. Each configuration uses colour 88, LBP 50, GLCM 40, HOG 1764/4356/8100 at 64/96/128, pooled HOG 36. Original and balanced evaluators score identical matrices. See FAMILY_BALANCING.md for weighting and ablation.

## Results
Counts and percentages transcribed from actual user terminal logs; not independently rerun here. All 82 automated tests passed before final export code was added. Smoke accuracy is not performance evidence. Full colour cache verification passed all nine first-round configurations. See CSV and figure in `results/preprocessing/final_study/`.

| ID | Recipe (resize first) | Original VAL % | Balanced VAL % | Features |
|---|---|---:|---:|---:|
| C00 | 128 resize | 7.0652 | 18.0707 | 8314 |
| C01 | 128 mean 3 | 7.3370 | 16.8478 | 8314 |
| C02 | 128 Gaussian 7 sigma 1 | 7.6087 | 16.3043 | 8314 |
| C03 | 128 median 3 | 7.0652 | 16.7120 | 8314 |
| C04 | 128 histogram EQ | 6.2500 | 14.9457 | 8314 |
| C05 | 128 contrast | 7.0652 | 17.3913 | 8314 |
| C06 | 128 z-score | 6.9293 | 15.2174 | 8314 |
| C07 | 96 resize | 7.6087 | 18.4783 | 4570 |
| C08 | 64 resize | 10.1902 | 17.2554 | 1978 |
| C09 | 96 mean 3 | 9.9185 | 16.8478 | 4570 |
| C10 | 96 Gaussian 3 sigma .5 | 8.4239 | 17.7989 | 4570 |
| C11 | 96 median 3 | 10.5978 | 16.1685 | 4570 |
| C12 | 96 contrast | 7.6087 | 17.7989 | 4570 |
| C13 | 96 histogram EQ | 9.3750 | 15.8967 | 4570 |
| C14 | 96 z-score | 8.1522 | 15.6250 | 4570 |
| C15 | 64 contrast | 9.7826 | 16.3043 | 1978 |
| C16 | 128 Gaussian 3 sigma .5 | 7.2011 | 17.1196 | 8314 |
| C17 | 96 Gaussian 7 sigma 1 | 9.7826 | 17.1196 | 4570 |
| C18 | 96 mild Gaussian + contrast | 8.2880 | 16.8478 | 4570 |
| C19 | 96 median + contrast | 9.6467 | 16.3043 | 4570 |
| C20 | 96 mean + contrast | 9.3750 | 16.1685 | 4570 |
| C21 | 64 median 3 | 11.6848 | 16.0326 | 1978 |
| C22 | 64 mild Gaussian | 9.9185 | 16.9837 | 1978 |

## Selection and interpretation
Primary C21 wins prescribed 1-NN: 86/736 = 11.6848%, 64×64 + median 3×3; extended C07 wins balanced 1-NN: 136/736 = 18.4783%, 96×96 resize only. C07 has 4570 vs 8314 baseline columns (45.03% fewer), but only three additional correct predictions over balanced C00; do not claim statistical significance. Filtering and contrast transformations did not improve balanced resize-only accuracy in these tested settings. Median helped original 1-NN at 64. Normalization and histogram equalization reduced balanced accuracy. No claim about untested settings. C06/C14 use signed z-score RGB moments, clipped [-3,3] histograms and fixed HSV mapping (clip(z,-3,3)+3)/6; this changes saturation and can affect hue, so comparison includes the documented signed-input adaptation. LBP compares signed values, GLCM quantizes [-3,3], HOG accepts signed gradients. See SIGNED_COLOR_NORMALISATION.md.

## Cost and evidence
Round 1 reused cached colour vectors; round 2/3 recomputed all descriptors. Their extraction timings are not directly comparable. Use actual summary JSON from each local configuration, with boundaries stated; no timing numbers are fabricated here. Final colour exporter records resize + operation + descriptor time excluding load/save, hardware/software and matrix bytes. Existing preprocessing notebook and results contain before/after examples; final figure script generates a consistent example set from a TRAIN image. Keep original notebook figures and experiment summaries. Report hardware from actual summaries. Remaining cost tables and classifier results belong to Member 5. The repeated VAL search may overfit; TEST is reserved for frozen evaluations. Two pipelines are retained explicitly, not a single mixed recipe. No TEST scores used to choose either.
