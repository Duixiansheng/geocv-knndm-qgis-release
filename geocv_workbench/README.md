# GeoCV Workbench 0.4.0 development build

Install the ZIP in QGIS 3.44 and open **Processing Toolbox → GeoCV Workbench → Paper algorithms → kNNDM spatial folds (native Ward)**. It runs locally with SciPy in QGIS Python.

Extract the example CSVs in `examples/` and load them as point layers using `x`, `y`, and EPSG:32648. Select three folds, a maximum fold fraction of 0.5, and the default seed. The example should return 24 points, five intermediate Ward clusters, and a Wasserstein distance of approximately 181.335 m.

The native tool adds `knndm_fold` and `knndm_cv_m` to the training layer. Each observation is held out exactly once. The test distance for a point is its distance to the nearest training point in a different fold. W measures the match between the distributions of validation and prediction distances. It is not a prediction error metric.

Use training and prediction point layers in the same projected metre CRS. The development tool supports up to 5,000 training points and 100,000 prediction points. It uses Ward clustering or a seeded balanced random assignment when the one-sided KS test does not detect clustering. CAST defaults and random assignments can differ between implementations. The separate CAST tool is available for reference runs with R, sf and CAST 1.2.0.

# GeoCV Workbench 0.1.0 pilot

Install from ZIP into QGIS 3.44 and open Processing Toolbox → GeoCV Workbench →
Spatial grid folds. Supply one point per feature in an appropriate projected
metre CRS. Output retains the source fields and adds tf_block and tf_fold.

This is a simple original baseline motivated by spatial blocking, not a
reproduction of blockCV, NNDM or kNNDM. It does not impose a minimum
train–test distance or stratify classes. Windows and macOS are untested.

0.1.1 also adds **Nearest training point by held-out fold** to report the exact
Euclidean distance to another fold per sample, and nearest training feature ID.
Zero may reveal identical coordinates across folds. This audit measures gap
distance and does not optimize folds to reproduce NNDM/kNNDM.

## Paper algorithm mode (development 0.2.0)

**kNNDM spatial folds** is an adapter calling the authors' CAST implementation
directly, not the earlier distance-only diagnostic. Install R, sf, and
CAST 1.2.0 (author commit 5501963e7372089cee40615248be4400e52afcdc) separately.
In QGIS supply the path to that installation's Rscript plus training and
prediction point layers in the same projected metre CRS. The algorithm returns
each training sample's test fold and the selected W statistic. No packages
are installed by the plugin. Linux only verified when the test log says PASS.

Paper: Linnenbrink et al. (2024), doi:10.5194/gmd-17-5897-2024. The paper
reports CAST 0.7.2; 1.2.0 is an author-maintained later implementation, not
a claim of exact numerical reproduction of the paper's simulations. The
regression baseline uses direct CAST 1.2.0 on the same inputs and seed.

## Diagnostics after creating folds (0.2.1)

- **Prediction vs validation distance match** takes the folds and a prediction
  point layer in the same projected metre CRS. It compares distances from
  prediction points to the full training set with distances from held-out
  points to their own fold's training complement. It outputs a table with
  dist_m, cv_cdf, pred_cdf, and area_next, and reports W1_M
  (sum of area_next), N_CV and N_TARGET. Smaller W1 means a better
  match between these two *distance distributions*, not better model accuracy.
  Each input point receives equal weight within its own distribution; use a
  target sample that represents the prediction area or demand of interest.
  Use the CDF values as a step plot, not straight lines between knots.
- **Fold separation summary** takes the output of **Nearest training point by
  held-out fold** and summarizes each fold's count, share, minimum, median,
  p90, and percentage strictly below a user-selected distance threshold.
  It does not change fold memberships.
- **Repeated-group leakage audit** checks an existing fold design for independent
  units (for example field plots with multiple samples) occurring in more than
  one fold. It reports the group and the number of that group's samples on each
  side of a given split. Zero flagged groups does not rule out spatial proximity
  or other sources of leakage.

## Classification, reproducibility, and comparators (0.2.2)

- **Class representation by fold** takes a text or integer class label and an
  existing fold field. It reports every fold–class combination, even with
  zero test or training rows. If a class exists only in the test fold, the
  chosen split cannot teach it to the classifier. The result is an audit,
  not a fix and not an estimate of classification accuracy.
- **Training and test split manifest** writes a plain table (for example as a
  GeoPackage) with sample_id, split_fold, held_fold and role. Connect your
  observations by the unique sample ID, then for each split use the explicit
  train and test roles in R, Python or another modeling environment. Use a
  real ID field; row numbers or changing feature IDs are unsuitable.
- **Seeded random fold baseline** generates a non-spatial comparator using
  stable IDs and a seed, with optional class stratification. Total fold
  sizes and each class' fold counts differ by no more than one. This intentionally
  does not constrain the spatial distance or keep repeat groups intact.
  For a scientifically useful comparison, apply the same modeling pipeline
  to both designs without preprocessing or tuning on held-out observations.

## Reporting out-of-fold performance (0.2.3)

First build folds and export their manifest. Train the model independently
within each split, fitting any feature selection, transformations and
hyperparameters using only training data. Bring back one prediction per
held-out sample with its unique sample ID, observed target, held-out fold,
and score/prediction. The plugin does not train models or certify that the
input predictions are actually out-of-fold.

- **Out-of-fold binary ranking report** produces AP and ROC AUC by fold plus
  one pooled row. Higher scores must indicate the selected positive class.
  Ties are treated as one decision threshold; one-class folds are shown
  with null metrics. Use pooled ranking only if scores are comparable
  across folds. AP is not trapezoidal PR AUC.
- **Out-of-fold regression error report** reports MAE, RMSE, signed mean
  error (prediction minus observed), and R². A constant or one-sample
  fold has null R². Pooled scores use all observations, not a mean of
  independent fold scores.
- **Paired regression error comparison** joins two sets of predictions by
  stable sample IDs and requires the same observations. It reports where
  B improves or worsens absolute error and summarizes B−A MAE and RMSE.
  This is not a significance test.

## Spatial inputs and distance buffers (0.2.4)

- **Sample prediction points from valid raster cells** produces a seedable
  sample of pixel centres from a local GeoTIFF band without replacement.
  Validity combines the source mask, native NoData, and finiteness. Output
  coordinates use the native affine transform, and rows and columns are
  zero-based. Sample IDs are unique within that raster. Sampling is uniform
  across cells, not across physical land area in a geographic raster.
- **Assign sample groups from polygons** writes a group ID only when one
  polygon feature covers the point. It distinguishes interior, shared
  coverage, single-feature boundary and outside. Inspect overlap and
  outside rows before using the group as a validation unit.
- **Buffer training sets around held-out points** exports every candidate
  train/test membership with its role after exclusion. It excludes training
  candidates strictly closer than the chosen planar radius to a held-out
  point, and reports splits with no training rows left. It does not refit
  kNNDM or change the held-out fold. Feed only the train/test roles to a
  model; excluded rows belong to neither subset for that split.

## Alternate validation designs (0.2.5)

- **Group-constrained spatial folds** assigns whole user-provided groups
  to folds, putting larger groups first and using a seeded tie-break.
  With one fold per group this gives leave-one-group-out. Balanced counts
  are approximate, and groups must describe meaningful independent units.
- **Nested validation manifest** restricts each inner design to that
  split's outer training IDs. The outer test rows are marked test with no
  inner-fold ID. Select a group to keep geographic units intact. Without
  one the inner design is random by sample and not spatially independent.
  For each outer split, carry out tuning on inner folds only; retrain on
  all of its outer training data before evaluating outer test samples.
- **Compare fold designs on one prediction domain** takes 2–10 candidate
  fold fields on the same samples and computes W1, maximum CDF gap and
  median distance on the same target points. The CDF gap is descriptive,
  not the p-value of a KS test. Neither diagnostic measures model accuracy.

## Reproduce the modeling workflow (0.3.0)

- **Fold-local ridge regression baseline** fits one model per supplied
  split and writes the held-out predictions. Predictor centering and
  scaling are fitted only on the training rows; constant training
  predictors are omitted for that split. Alpha is supplied, not tuned.
- **Map held-out regression residuals** matches predictions to spatial
  samples by stable ID. It checks for matching IDs before mapping
  signed error (prediction minus observed) and absolute error.
- **Fingerprint spatial validation inputs** returns a SHA-256 receipt
  over the selected two-dimensional sample geometry, attributes, CRS
  and user-supplied JSON settings. Include fold, label and any modeled
  variables when you intend to verify them. It does not cover omitted
  fields or dependent tables.
