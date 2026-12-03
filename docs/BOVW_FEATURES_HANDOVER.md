# SIFT Bag of Visual Words handoff (Method 3)

## Scope and shared inputs

This is Member 4's BoVW feature block for Milestone 1. It reuses `src.data_loader.load_rgb`, `src.preprocessing.resize.resize_rgb`, the fixed `data/manifests/{train,val,test}.csv` and `*_ids.txt` lists, `label_mapping.json`, and Member 5's `src.classifiers.evaluate_1nn.evaluate_1nn`. The original Oxford-IIIT Pet photographs stay under `data/raw/images/`; no raw image or split is changed. TRAIN has 2,944 photographs, VAL 736, and TEST 3,669. The first two splits are used for vocabulary development, and TEST is encoded only after choosing a vocabulary on VAL.

## From one photograph to one vector

1. Load original RGB `uint8` pixels. Apply the existing Pillow bicubic resize to **224 × 224**, with `stretch` aspect-ratio policy. Convert resized RGB to grayscale with `cv2.COLOR_RGB2GRAY`. There is no other filter, contrast enhancement or intensity normalisation. This is separate from the handcrafted C21/C07 recipes and Swin ImageNet tensors.
2. `cv2.SIFT_create(nfeatures=0, nOctaveLayers=3, contrastThreshold=0.04, edgeThreshold=10, sigma=1.6)` detects the normal set of keypoints and returns one 128-value float32 descriptor per keypoint. OpenCV 5.1.0 was used. A local descriptor describes gradient structure around a keypoint; it is not a pet-breed label.
3. For fitting only, a NumPy generator seeded with **42** samples at most **200 descriptors per TRAIN photograph**. This produced **545,355** per-image samples. A second seeded uniform TRAIN-only subsample kept **30,000** descriptors, shared by all three vocabularies. Breed labels played no role. The 200 limit does **not** restrict the descriptors counted in final image histograms.
4. Ordinary `cv2.kmeans` fits separate 100-, 200- and 500-centre matrices from that same pool, using OpenCV k-means++ initialisation, 2 attempts, and termination at 20 iterations or epsilon 0.1. `cv2.setRNGSeed(42)` is called before each fit. Each float32 centre has 128 coordinates. Saved `vocabulary.npy` files are the fitted centres, and VAL/TEST never update them.
5. For each image, all detected descriptors are assigned to their closest saved centre by Euclidean distance. The implementation uses bounded descriptor chunks and a matrix product, without an `N × K × 128` array. `argmin` chooses the first centre on an exact tie. Counts include unused bins and are divided by the descriptor count. The saved float32 histogram is nonnegative and sums approximately to one; an image with no descriptors gets an all-zero vector. No scaling or weighting is applied to saved columns.

The centre itself is an average descriptor, not a literal patch or a named pet part. Column `bovw_word_000` means the proportion of local descriptors assigned to row 0 of the saved centre matrix.

## Packages and selection

| Vocabulary | TRAIN shape | VAL shape | TEST shape | VAL 1-NN accuracy | Selected |
| ---: | ---: | ---: | ---: | ---: | :---: |
| 100 | `(2944, 100)` | `(736, 100)` | `(3669, 100)` | 6.9293% (51/736) | Yes |
| 200 | `(2944, 200)` | `(736, 200)` | Not encoded | 6.9293% (51/736) | No |
| 500 | `(2944, 500)` | `(736, 500)` | Not encoded | 5.7065% (42/736) | No |

The selection uses `evaluate_1nn` in memory: each candidate's TRAIN means and population standard deviations standardise its TRAIN and VAL matrices, followed by Euclidean 1-NN. The 100- and 200-word candidates tied exactly, so the specified smaller-vocabulary tie rule selected **100**. This is only the initial BoVW vocabulary selection; Member 5's later K-NN grid search and final classifier evaluation remain separate. TEST accuracy was not calculated.

The candidate folders are `features/bovw/vocab_100/`, `vocab_200/` and `vocab_500/`. Each contains `vocabulary.npy`, `train_features.npy`, `val_features.npy`, `train_labels.npy`, `val_labels.npy`, `train_ids.npy`, `val_ids.npy`, `feature_dictionary.json`, `config.json`, `timing.csv` and `extraction_summary.json`. Only `vocab_100/` also contains `test_features.npy`, `test_labels.npy` and `test_ids.npy`. Labels are int64, IDs are Unicode arrays loadable with `allow_pickle=False`, and their rows match the manifests exactly. The 100-, 200- and 500-word matrices are separate candidates, not one concatenated representation.

`feature_dictionary.json` defines every column with index, name, method, computation, preprocessing and resolution. `config.json` records the fixed recipe, SIFT/k-means/sampling settings and split sources. `timing.csv` has per-image preparation, SIFT and histogram-assignment times. `extraction_summary.json` gives shape, descriptor-count, zero-histogram, validation, version, hardware and memory details. The concise selection table is `results/bovw_descriptor/vocabulary_selection.csv`.

## Measured costs and checks

The full run used Windows, Python 3.11.9, OpenCV 5.1.0, NumPy 2.4.6, Pillow 13.0.0, eight logical CPUs and 17,054,613,504 bytes of installed RAM. The process RSS recorded at summary creation was approximately 399 MB; process peak memory was not measured. The shared 30,000-descriptor fitting pool occupied **15,360,000 bytes**. Centre arrays occupied **51,200**, **102,400** and **256,000 bytes** for 100, 200 and 500 words.

| Cost | 100 words | 200 words | 500 words |
| --- | ---: | ---: | ---: |
| K-means fit (s) | 1.476 | 3.639 | 7.800 |
| TRAIN+VAL preparation (s, shared) | 9.771 | 9.771 | 9.771 |
| TRAIN+VAL SIFT (s, shared) | 95.840 | 95.840 | 95.840 |
| TRAIN+VAL assignment (s) | 4.797 | 6.102 | 16.621 |
| Standalone TRAIN+VAL algorithm total (s) | 110.408 | 111.713 | 122.232 |

TRAIN SIFT/preparation happened during fitting-pool collection and those descriptors were reused for TRAIN encoding. Per-image sampling plus the final TRAIN-only pool draw took **0.580 s in a separate replay** of the same photographs, seed and limits; this measurement was added after the initial full run and is labelled as a replay in each summary. A fresh exporter run records sampling time directly. The 100-word TEST encoding took **105.477 s**: preparation 11.032 s, SIFT 89.463 s and histogram assignment 4.982 s. Timing starts after file loading and excludes saving, validation and 1-NN evaluation. Do not add the three candidates' shared preparation/SIFT times together. The full TRAIN and VAL had zero empty histograms for all three candidates; the selected TEST package also had zero.

The TRAIN feature-array payloads are 1,177,600 / 2,355,200 / 5,888,000 bytes for 100 / 200 / 500 words. VAL payloads are 294,400 / 588,800 / 1,472,000 bytes. Selected TEST is 1,467,600 bytes. These exclude `.npy` headers and metadata.

All arrays were reopened without pickle and checked against manifest IDs and labels, shapes, dtypes, finiteness, nonnegativity and L1-or-zero behaviour. Four focused tests passed, the full repository suite passed **93 tests**, and a real TRAIN-photo SIFT smoke plus a small end-to-end smoke export passed. The notebook executed and its two figures were inspected: `bovw_keypoints.png` shows three TRAIN breeds with local neighbourhoods; `bovw_histograms.png` shows their actual selected-vocabulary histograms.

## Reproduce

From the repository root, use the local `.venv` with NumPy, Pillow, OpenCV, Matplotlib, psutil, nbformat, nbclient and ipykernel installed. `--raw-root` overrides `PET_RAW_ROOT`, which overrides `data/raw/`. The root must contain `images/` and `annotations/`.

```powershell
.\.venv\Scripts\python.exe -B -m unittest tests.test_bovw_descriptor -v
.\.venv\Scripts\python.exe -B -m unittest discover -s tests
.\.venv\Scripts\python.exe -B -m src.descriptors.bovw.extract_bovw_features --smoke
.\.venv\Scripts\python.exe -B -m src.descriptors.bovw.extract_bovw_features
```

Smoke writes separate ignored `*_smoke/` packages, uses only eight TRAIN and eight VAL images, and is not a meaningful accuracy result. The full CLI refuses to overwrite existing packages. To run it again, use a fresh checkout or remove only the explicitly identified BoVW packages and selection CSV. If a full run finished selection but was interrupted during TEST export, `--encode-test features/bovw/vocab_100` encodes TEST from that saved centre matrix, provided no TEST arrays already exist.

To run the notebook with the registered project kernel:

```powershell
.\.venv\Scripts\python.exe -c "from pathlib import Path; import nbformat; from nbclient import NotebookClient; p=Path('notebooks/06_bovw_descriptor.ipynb'); n=nbformat.read(p,as_version=4); n=NotebookClient(n,timeout=600,kernel_name='cv_project_venv',resources={'metadata':{'path':str(Path.cwd())}}).execute(); nbformat.write(n,p)"
```

Member 5 should load the selected `features/bovw/vocab_100/{train,val,test}_{features,labels,ids}.npy`, verify IDs and labels when joining other blocks, fit downstream transforms only on TRAIN, use VAL for classifier settings, and reserve TEST scores for frozen final reporting. The selected raw histograms contain no classifier or feature-selection result.
