# Handcrafted experiment integration

Run `python -m src.experiment_integration` from the repository root to verify the eight existing colour configurations. No extraction is repeated, and no existing feature files are changed.

Member 2 and 3: provide an adapter `descriptor(prepared_rgb)` accepting already preprocessed RGB uint8, returning a fixed-length finite 1D float32 NumPy vector. If the descriptor uses a config parameter, bind its fixed settings in a wrapper. Do not resize again. Ensure dimensions are constant across images and splits within each configuration; different resolutions may require separate feature dimensions, especially for HOG. Return a feature dictionary for each configuration. Do not fit any learned transformation on VAL or TEST.

`extract_descriptor_matrix(split, raw_root, config, descriptor, limit=None)` is a reusable extraction adapter returning `(X, y, ids)` in manifest order. Use `limit=10` for initial tests. Full saving and dictionary generation for teammates' descriptors will be integrated after their interfaces and feature definitions are available.

Member 5: expose `evaluate_1nn(X_train, y_train, X_val, y_val)` returning a scalar accuracy fraction in [0,1]. Fit feature standardisation and classifier on TRAIN only, separately for each configuration; use the same distance, tie-breaking and settings across configurations. No feature selection or tuning within the comparison. Example invocation once the actual module exists: `python -m src.experiment_integration --evaluator src.classifier:evaluate_1nn`. This writes a new `results/color_descriptor/val_accuracy.json` and refuses to overwrite an existing result.

## C06 decision pending

The existing z-score image operation returns signed float32. Standard HSV conversion and RGB histogram domains in the colour descriptor assume bounded nonnegative RGB. Clipping or per-image min-max remapping would introduce a different transformation; reversing the z-score would cancel the experiment. Do not silently substitute these. Ask the TA whether a documented descriptor-specific incompatibility is acceptable, or whether a fixed mapping of z-scores into [0,1] (with a predeclared clipping range) may be used as a separate combined configuration. That mapping is lossy and not pure z-score. Other descriptors may accept signed input with explicitly documented semantics; verify each separately. Feature standardisation by Member 5 is a different operation and does not replace image intensity normalisation. Keep TEST untouched until configuration selection is finished.
