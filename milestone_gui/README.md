# Pet Breed Study visual walkthrough

Open `index.html` in a browser. The walkthrough uses bundled photos, figures
and result data. It works offline and can be moved or shared as a complete folder.

- **Dataset** explains the three splits and the shared image IDs and labels.
- **Preprocessing** compares a real TRAIN photograph and its histograms before
  and after preparation. The full 23-recipe study appears below.
- **Feature extraction** shows all seven descriptors with real feature values.
- **Classifier demo** shows 12 official TEST photos and compares the frozen
  Swin-Tiny K-NN prediction and its five votes with Euclidean 1-NN.
- **Results** compares C21 and the 128 × 128 baseline, with VAL and TEST scores,
  the validation grid, macro-F1 and confusion matrices for both recipes.
- **Selection & costs** compares mRMR subset sizes, extraction, storage and
  classifier runtime.

The demo reads the frozen project results and nearest-neighbour comparisons
generated from the cached Swin-Tiny embeddings. The browser loads the bundled
examples and metrics. It takes no model downloads or Python environment to use.

To rebuild the assets from this repository, run
`python milestone_gui/build_assets.py` from the project root in an environment
with NumPy, Pillow and Matplotlib. This needs the original photographs under
`data/raw/images/`, the descriptor caches and the 128 × 128 result commit
`2c36d3e` on `member5-without-c21`.

The bundled pet photographs are from the [Oxford-IIIT Pet dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/).
The dataset is available under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
The original image copyrights remain with their owners. The walkthrough
includes cropped, resized and filtered examples under the same licence.

## Milestone 2

Open `milestone2.html` directly or choose **Milestone 2** in the original walkthrough.
The offline view includes the Table 2.1 comparison and confusion matrices, the
12 ConvNeXt tuning trials, six illustrated official TEST predictions, and the
verified U-Net results. The instance section tracks the pending Mask R-CNN TEST
evaluation and paired comparison.

Regenerate these assets from the repository root with
`python milestone_gui/build_milestone2_assets.py`. The build uses the saved
classifier and segmentation results, the original TEST photos, and Pillow.
