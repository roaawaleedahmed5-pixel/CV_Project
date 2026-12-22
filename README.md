# Oxford-IIIT Pet Breed Classification

**CSE482 Computer Vision**

| Team member | Student ID |
| --- | --- |
| Ainour Hesham Elshamy | 23P0111 |
| Mariam Mohamed Hashem | 23P0195 |
| Nour Alaaeldin Radwan | 23P0229 |
| Roaa Waleed Ahmed | 2300124 |
| Zeina Hany Saber | 23P0076 |

This project studies classification of the 37 Oxford-IIIT Pet breeds. Milestone 1 compares three handcrafted descriptors (colour, texture and HOG), a frozen Swin-Tiny backbone, and SIFT Bag of Visual Words (BoVW). Classification experiments use 1-NN and tuned K-NN; the handcrafted feature study also uses mRMR feature selection. The [final report](report/CSE480_Milestone_1_Final_Report.pdf) contains the full methods and results. Milestone 2 classification training infrastructure and Swin-Tiny integration are now available; see the [training protocol](docs/MILESTONE2_TRAINING_PROTOCOL.md). For semantic segmentation, see [Member 2 results and Table 2.2](docs/MEMBER2_SEMANTIC.md). For Mask R-CNN and the paired TEST comparison, start with the [Member 3 prompt](docs/MEMBER3_PROMPT.md). The semantic predictions are included in this branch.

## Project map

| Location | Contents |
| --- | --- |
| `data/manifests/` | Saved TRAIN, VAL and TEST lists, IDs and breed mapping. |
| `data/raw/` | Local extracted dataset (`images/` and `annotations/`); ignored by Git. |
| `data/downloads/` | Optional local dataset archives; ignored by Git. |
| `src/preprocessing/` | Image preparation and preprocessing comparisons. |
| `src/descriptors/` | Separate `color/`, `texture/`, `hog/`, `backbone/` and `bovw/` extractors. |
| `src/classifiers/` | Nearest-neighbour evaluation, feature selection and result exports. |
| `src/deep_classification/` | Shared Milestone 2 classifier trainer and Swin-Tiny model. |
| `src/experiments/` | Descriptor comparisons and integrated experiment scripts. |
| `notebooks/` | Seven numbered notebooks, from preprocessing through the validation demo. |
| `features/` and `results/` | Saved feature matrices and experiment outputs. Some large caches are ignored by Git. |
| `milestone_gui/` | Offline visual walkthrough of the methods and results. |
| `report/` | [Milestone 1 report](report/CSE480_Milestone_1_Final_Report.pdf) and editable Word version. |
| `docs/` and `tests/` | Handover notes and automated checks. |
| `requirements.txt` | Python packages needed for the scripts, notebooks, experiments and optional report builder. |

## Open the GUI

Open [milestone_gui/index.html](milestone_gui/index.html) by double-clicking it in File Explorer. From PowerShell in the repository root, the equivalent is:

```powershell
Start-Process .\milestone_gui\index.html
```

The GUI uses bundled images and results, so it opens offline without installing Python packages. Keep the entire `milestone_gui/` folder together.

## Install Python requirements

Use Python 3.11. From the repository root in PowerShell, create a virtual environment and install [requirements.txt](requirements.txt):

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The requirements file installs image processing, data analysis, PyTorch, feature selection and Jupyter packages used across the project. The offline GUI does **not** need this installation. The first Swin-Tiny feature extraction may download pretrained weights, so that step needs an internet connection.

## Add the dataset

Download the official Oxford-IIIT Pet [`images.tar.gz` and `annotations.tar.gz`](https://www.robots.ox.ac.uk/~vgg/data/pets/). You can keep the archives in `data/downloads/`. Extract them so the folders look like this:

```text
data/raw/
├── images/       # pet photographs
└── annotations/  # official split lists and segmentation masks
```

The raw dataset and archives are ignored by Git. If you store the extracted folders elsewhere, set `PET_RAW_ROOT` to their parent directory. **Use the saved manifests** in `data/manifests/` for this project's TRAIN (2,944), VAL (736) and TEST (3,669) splits; preserve their image order when exporting feature matrices. See [the data handover](docs/DATA_HANDOVER.md) for the split details.

## Explore the notebooks and results

Start JupyterLab from the repository root:

```powershell
.\.venv\Scripts\python.exe -m jupyterlab
```

Open the numbered notebooks in `notebooks/`: preprocessing, colour, texture, HOG, backbone, BoVW, then validation demo. The notebooks and extraction scripts use the local dataset; some evaluation steps also use saved matrices in `features/`. Measured tables, plots and predictions are under `results/`. Large feature caches may need to be generated locally because some are ignored by Git.

## Run checks

To run the repository checks from its root:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Milestone 2 submission package

- [Integrated report PDF](report/CSE480_Milestone_2_Report.pdf) and [release checklist](docs/MILESTONE2_RELEASE_CHECKLIST.md).
- [Classifier comparison](docs/MILESTONE2_CLASSIFIER_COMPARISON.md) and [Member 5 evaluation](docs/MILESTONE2_MEMBER5_CONVNEXT.md).
- [Table 2.1 demonstration notebook](notebooks/09_milestone2_table_2_1_demo.ipynb) and [offline Milestone 2 walkthrough](milestone_gui/milestone2.html).
- [ConvNeXt-Tiny and classifier evaluation report](report/CSE480_Milestone_2_ConvNeXt_and_Evaluation.pdf).
- [Discussion preparation guide](docs/CSE480_Milestone_2_Discussion_Guide.pdf).
- Build the report from saved evidence with `python report/build_milestone2.py` and ReportLab installed.

The checklist records the official instance results and paired comparison still needed for the team release.
