# Frozen handcrafted preprocessing — Member 1 handoff

Primary C21: bicubic stretch to 64×64, then channel-wise median 3×3 (reflect padding). Extended C07: bicubic stretch to 96×96, no other operations. No intensity normalization or contrast enhancement in either. One shared recipe per pipeline, never mix blocks between recipes. Original RGB uint8 input. Use the same recipe for TRAIN, VAL, TEST. TEST extraction is permitted now; do not use TEST scores to tune anything.

```python
from src.preprocessing.final import prepare_c21, prepare_c07, RECIPES
```

Member 2: use `export_texture_features(raw_root, 'features/texture/final_C21', ('train','val','test'), prepare_c21, RECIPES['C21'])` from `src.descriptors.texture.extract_texture_features`; repeat for C07 with the matching callable and metadata. LBP 50, GLCM 40 columns. Member 3: use `hog_and_pooled(prepared)` from `src.descriptors.hog.hog_descriptor` with default parameters (8-pixel cells, 9 bins, 2×2 blocks, stride 1). Export TRAIN/VAL/TEST separately for HOG and pooled HOG, with matching IDs, labels, dictionary, config and timings. Existing baseline gradient CLI is TRAIN/VAL only and not appropriate for C21; use the shared callable in the final export loop. HOG lengths 1764 (C21), 4356 (C07); pooled 36 each. Member 4: keep transformer/SIFT-specific preprocessing as prescribed. Member 5: follow FINAL_COLOR_FEATURES_HANDOVER.md and FAMILY_BALANCING.md.

Manifest counts 2944/736/3669; verify IDs and labels in order, not just shapes. Report extraction timings with clearly stated boundaries. Do not overwrite baseline caches. Primary combined handcrafted widths [88,50,40,1764,36] = 1978; extended [88,50,40,4356,36] = 4570. Both are unstandardized; do not apply weighting to saved raw features.
