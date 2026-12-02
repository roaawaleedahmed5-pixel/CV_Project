# Regenerated 128 × 128 baseline

The final baseline evaluation uses all 7,349 manifest images from the
checksum-verified Oxford-IIIT Pet ZIP archived on Zenodo. The ZIP MD5 was
`7f61d2a52733bce84d505617dd7e780a`. A byte comparison with 38 JPGs recovered
from the partial Oxford archive found exact matches for all 38.

TRAIN, VAL and TEST were regenerated together with the repository's shared RGB
loader and 128 × 128 bicubic stretch. All files were matched by image ID to the
unchanged split manifests. On TRAIN and VAL, the regenerated colour, LBP and
GLCM rows matched the published caches within `rtol=1e-5`, `atol=1e-6`. HOG
and pooled HOG each differed on 70 TRAIN and 13 VAL rows at those tolerances.
The final baseline metrics therefore use the regenerated blocks on every split.
The earlier `results/member5_baseline_val_grid.csv` records the original
published-cache run.

[Oxford dataset page](https://www.robots.ox.ac.uk/~vgg/data/pets/)
and [Zenodo archive](https://zenodo.org/records/8067751).
