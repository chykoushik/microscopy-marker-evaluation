# Microscopy marker evaluation

How much information about an unobserved fluorescence marker can be recovered from the channels already measured? Nuclear size can predict absolute spot counts simply because larger nuclei offer more area for spots. An observed structural channel can also reproduce much of a localization score. This project tests what richer features and image reconstruction add beyond those baselines.

## Scientific questions and measurements

### Nuclear morphology and γH2AX spots

The analysis links CellH5 objects by acquisition, well, object label and registered position. Nuclear area uses primary DAPI roisize in stored units. The count endpoint uses Cy3 spotfeatures_count. Historical marker-high labels require more than 19 spots for MDA-MB-231 and more than 21 for MDA-MB-468.

The archived area diagnostic uses log-transformed area, balanced logistic regression and control calibration. Separate raw-feature comparisons use an area-only fit for each learner. Feature families include geometry, nuclear intensity, texture and secondary-channel measurements. Excluding explicit area, removing direct size descriptors and residualizing features against quadratic log area probe different sources of size information. Indirect size cues can remain. The conditional analysis splits cells at the training median.

The raw-feature forest uses 150 trees, depth 8 and at least five samples per leaf. Histogram boosting uses 150 iterations, seven leaves and L2 regularization of 1. Logistic regression uses balanced classes and C = 0.3. Preprocessing uses training medians and training standardization. The masked-channel models use a separate representation with channel PCA. Masks 10, 01 and 11 denote DAPI alone, structural input alone and both channels.

Quantitative models compare a constant rate per unit exposure, log area as a covariate and expanded Poisson regressions. Exposure is area divided by its training weighted mean. Count error measures absolute prediction quality. A separate density endpoint thresholds count divided by area at the training 95th percentile. It depends mathematically on the area measurement.

### Matched fluorescence and transfer

The 1,646 matched observations allow comparison of spot counts and normalized mean nuclear γH2AX fluorescence. Fluorescence-high uses the training-control 95th percentile. Endpoint-specific analyses retain wells containing both marker states for that endpoint. Common comparisons require mixed wells for both endpoints. Direct area, forest and boosting scores are evaluated alongside reconstruction readouts on aligned observations.

Transfer runs in both directions between MDA-MB-231 and MDA-MB-468. Fitting and calibration use the source line. The source-cut analysis applies its threshold to the target. Historical target-specific cutoffs answer a retrospective question. Acquisition plate and cell line coincide, so held-line performance cannot isolate biological transfer from acquisition effects.

### NF-κB and γH2AX reconstruction

NF-κB localization uses a log nuclear-to-cytoplasmic intensity ratio. Copying the observed structural channel and selecting a nearest structural example provide baselines for a full U-Net and single-channel networks. Foreground mean absolute error and structural similarity measure pixel fidelity. Within-well AUROC and average precision measure marker ranking. Only three experimental groups support the NF-κB ranges, which are descriptive.

The original γH2AX objective weights absolute pixel error by 1 plus twice the cell mask. One control averages error over foreground pixels per crop. The nuclear-consistency control adds the absolute error of mean nuclear intensity to the original loss with coefficient 1. Controls use Adam, learning rate 0.001, batch size 32, 24 epochs and seeds 200 and 201. Each seed uses the lowest validation whole-image MAE before averaging outputs.

The original ordinary-test γH2AX AUROC was 0.369. Nuclear consistency improved ranking, but the ensemble outputs remained below the marker-high threshold. Checkpoint tables retain the collapsed seed 201 runs. The cause of collapse remains unresolved.

### Corruption and segmentation

Clean and corrupted comparisons include augmented conventional models, channel weighting, RGME with and without stability, and crop descriptors. Blur, dropout, saturation, occlusion and mask dilation each have two severity levels. Fixed masks isolate changes in the observed channels. Recalculated masks use Gaussian smoothing with sigma 1, Otsu thresholding and the connected component at the registered DAPI crop center. Components smaller than 30 pixels fail measurement. Coverage and Dice agreement describe the crop procedure separately from downstream prediction.

## Repository layout

| Path | Contents |
| --- | --- |
| `scripts/` | Analysis commands, CSV consolidation, figure rendering and validation |
| `src/` | Loading, feature extraction, models, paired statistics and plotting |
| `configs/analysis.json` | Asset patterns, model settings, feature sets and resampling |
| `configs/microscopy.json` | Reconstruction losses, selection and corruption settings |
| `configs/estimands.json` | Endpoint, eligibility and aggregation definitions |
| `configs/figures.json` | Figure inputs, cohort definitions, example selection and display settings |
| `results/` | Source estimates, comparisons and aggregate diagnostics |
| `results/tables/` | Consolidated CSVs with source identifiers and full-precision values |
| `figures/` | Permitted vector PDF and 600-DPI PNG exports |

## Data sources and rights

The TNBC measurements derive from [Boyd et al. widefield microscopy](https://zenodo.org/records/2677923) and the [processed CellH5 collection](https://github.com/jcboyd/multi-cell-line/tree/3933b62281e27d1de55961fa40f98dbce40c70c4). NF-κB data come from [Sero et al.](https://doi.org/10.15252/msb.20145644) via [Image Data Resource IDR0019](https://idr.openmicroscopy.org/study/idr0019/).

The raw sources are attributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Separate rights for processed features, supplied implementations, weights and prediction archives remain unverified. [LICENSE](LICENSE) records the software rights notice and grants no public software licence. See [ATTRIBUTION.md](ATTRIBUTION.md) for provenance and reuse conditions. Restricted microscopy panels, raw data, individual records and fitted weights remain outside version control.

## Statistical interpretation

The analyses are retrospective and conditional on fitted models. Spot and count analyses average wells within groups and then weight groups equally. Reconstruction and corruption use well averages. Paired resampling keeps recorded clusters intact. Seed 719 is used for the indexed 10,000-draw and multinomial 200,000-draw calculations. Use the source and draw count to distinguish historical estimates from later comparisons. Ordinary limits cover 95%. Adjusted limits use Bonferroni tails within the documented families. Insufficient support can leave limits empty. A zero-crossing interval does not establish equivalence.

## Environment and inputs

Use Python 3.12.10 and the versions in `requirements.txt`. The recorded PyTorch build was 2.6.0+cu124. Figure generation needs no GPU. NumPy, SciPy, scikit-learn and h5py support tabular analysis and CellH5 access. PyTorch, scikit-image, Pillow and Matplotlib support reconstruction, image measurements and figures. Run from the repository root with an activated Python environment.

```sh
python -m pip install -r requirements.txt
python -B scripts/scientific_tables.py
python -B scripts/scientific_figures.py
python -B src/numerical_validation.py
python -B scripts/validate_results.py
```

Set `MICROSCOPY_ROOT` to a trusted asset collection, or configure `external_root` relative to the repository. Patterns in `configs/analysis.json` and `configs/microscopy.json` must resolve uniquely. No external Python source is required. Only deserialize trusted checkpoints.

* Under `outputs/results`, the marker directory supplies manifests, diagnostic estimators, ablations, predictions and stress models. The image directory supplies CONFIG.json, NF and GAMMA cells JSON, images and RECONSTRUCTIONS NPZ, scores and checkpoints. Calibration supplies 06_CORRECTION_RESULTS and PAIRED CSVs. Corruption supplies CONFIG.json, PER_WELL, SUMMARY, GATE_WEIGHTS and COUNTERFACTUAL records.
* For object validation and feature extraction, retain the acquisition ledger and `.cache/downloads` CellH5 tree with MDA231 and MDA468 subdirectories.
* Preserve the local `results` hierarchy including individual prediction CSVs, matched_cells.csv, image_scores.csv, spatial_errors.csv, crop_scores.csv and loss_reconstructions.npz. The saved summaries alone cannot regenerate all panels. See [attribution](ATTRIBUTION.md) for access and distribution limits.

The table and figure scripts regenerate only consolidated CSVs under `results/tables`, PDF and PNG pairs under `figures` and their provenance in `configs/figures.json`. The checks use the saved results. Original corruption checkpoints are unavailable. Historical comparisons use saved per-well records. Segmentation panels replay the archived seed and crop operator. Occlusions start at row and column 16 with widths 16 and 32. Recalculated masks use registered crops. Failed measurements retain training-median imputation.

## Historical assets and saved results

The aggregate CSVs can be read directly without loading a model. The raw archives linked above do not provide the exact evaluation splits, trained models or prediction files. Full regeneration requires authorized access to the listed assets. Checkpoint metadata record validation performance and selected epochs where available. Empty epoch fields reflect missing training history. Checkpoint inference also needs the original weights and corresponding validation data.

## Analysis commands

The following commands replace the corresponding derived results. Use a working copy for recomputation. Marker analysis also recovers the historical reconstruction comparisons. Reconstruction uses the saved NF morphology scores. Checkpoint evaluation runs inference.

```sh
python -B scripts/marker_prediction.py marker
python -B scripts/marker_prediction.py matched
python -B scripts/marker_prediction.py statistics
python -B scripts/microscopy_evaluation.py reconstruction
python -B scripts/microscopy_evaluation.py corruption
python -B scripts/microscopy_evaluation.py checkpoints
```

### Optional fitting commands

These operations require training inputs and write fitted or derived outputs. They are unnecessary when rendering from complete saved records.

```sh
python -B scripts/marker_prediction.py fit-morphology
python -B scripts/marker_prediction.py fit-transfer
python -B scripts/microscopy_evaluation.py fit-losses
python -B scripts/microscopy_evaluation.py fit-crops
```

Fitting is separate. The marker script accepts `fit-morphology` for raw features, counts and raw transfer, or `fit-transfer` for the masked models. The microscopy script accepts `fit-losses` and `fit-crops`. The optional NF logistic fit uses `python -B src/reconstruction.py --fit-morphology`. None is needed for tables or figures.

For paired estimates use the named reference, subset, source and draw count together. Marker metrics weight recorded groups equally. Reconstruction and corruption metrics weight eligible wells equally. Empty limits indicate missing information. An interval crossing zero leaves the direction uncertain.

Add the following section to the README.md:

## Citation

If you use this repository, its methods, or experimental results in your research, please cite:

```bibtex
@misc{Chowdhury2026Microscopy,
  author = {Chowdhury, Koushik},
  title = {Microscopy Marker Evaluation},
  year = {2026},
  howpublished = {GitHub},
  url = {https://github.com/chykoushik/microscopy-marker-evaluation}
}
```

Retain the existing LICENSE and ATTRIBUTION.md. Do not modify any other files.

Commit and push using the commit message "Add citation information".
