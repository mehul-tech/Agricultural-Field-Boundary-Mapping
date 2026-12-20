# Agricultural Field Boundary Mapping

Comparative evaluation of deep-learning architectures for agricultural field extent and boundary segmentation using multi-temporal Sentinel-2 imagery.

This ELEC 576 project uses the Netherlands subset of [AI4Boundaries](https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/DRLL/AI4BOUNDARIES/). Six models share one data pipeline, two-target loss, training protocol, and evaluation framework.

**Prediction targets**
- **Field extent:** pixels belonging to agricultural fields.
- **Field boundary:** pixels belonging to parcel boundaries.

## Project Questions

1. Do seasonal observations improve segmentation compared with a single June image?
2. Does ConvLSTM temporal aggregation improve on direct multi-date channel stacking?
3. Do Squeeze-and-Excitation (SE) or CBAM attention modules improve segmentation?
4. Does a Vision Transformer (ViT) provide useful global spatial context?

## Dataset

We use the Netherlands (NL) subset of AI4Boundaries: 256 × 256 chips at 10 m resolution, covering approximately 2.56 × 2.56 km each. Each chip contains six monthly Sentinel-2 surface-reflectance composites from March–August 2019.

**Input bands:** B4 (red), B3 (green), B2 (blue), and B8 (near-infrared). NDVI is not used as an input. The two binary reference masks are rasterized from Geospatial Aid Application (GSAA) parcel records.

### Official split and filtering

The official JRC train/validation/test assignments are retained. Chips with less than 1% agricultural extent or more than 10% non-finite spectral values are excluded.

| Split | Before filtering | Retained |
|---|---:|---:|
| Train | 806 | 741 |
| Validation | 163 | 150 |
| Test | 188 | 174 |
| **Total** | **1,157** | **1,065** |

All 92 exclusions were due to low agricultural extent; none exceeded the invalid-value threshold. The retained chips contained no NaN/Inf values. The split is not spatially blocked, so nearby chips may remain spatially autocorrelated.

## Data Preparation

Run the preparation script from the repository root:

```bash
python -m utils.prepare_data \
    --region NL --crop-size 256 \
    --max-train 0 --max-val 0 --max-test 0 \
    --out-dir data/subset_NL_256
```

The script downloads the official split index if needed, selects chips by region and official split, downloads NetCDF imagery and GeoTIFF masks, validates dimensions and invalid values, creates binary extent/boundary targets, and writes compressed `.npz` samples. A value of `0` for a `--max-*` option means use all chips in that split.

For the reported experiment, `--crop-size 256` keeps each original chip as one sample. `--crop-size 128` instead creates four non-overlapping 128 × 128 crops per original chip and therefore changes the sample count.

The script writes:
- `train/`, `val/`, `test/`: compressed samples (`image` and `mask` arrays).
- `manifest.csv`: sample IDs, split, chip ID, offsets, and metadata.
- `split_summary.json`: split counts, filtering information, and chip-overlap audit.
- `normalization_stats.json`: training-only band statistics.

Each image has shape `(6, 4, H, W)` and each target mask has shape `(2, H, W)`, with channel 0 for extent and channel 1 for boundary. Per-band mean and standard deviation are computed using training data only and shared across months and splits. The reported statistics for B4, B3, B2, and B8 are:

```text
Mean: [663.1, 768.9, 568.3, 3021.9]
Std:  [418.1, 324.9, 311.6, 1376.2]
```

Training augmentation uses synchronized reflections and rotations by multiples of 90° (D4 transformations) across all months and both masks. Validation and test samples are not augmented.

**Data download requires internet access.** The `--synthetic` option creates an offline synthetic dataset for pipeline smoke tests only; it cannot reproduce the reported metrics.

## Models

All models output two aligned logit maps: extent and boundary.

| Model ID | Architecture | Input | Description |
|---|---|---|---|
| `unet_single` | Single-date U-Net | June, 4 channels | Four-stage U-Net baseline using the June composite (month index 3; highest mean NDVI among the six months). |
| `unet_multidate` | Multi-date U-Net | 24 channels | Concatenates six months × four bands; learns seasonal features through channel stacking. |
| `unet_se` | U-Net + SE | 24 channels | Adds channel-wise feature recalibration using global average pooling; reduction ratio 8. |
| `unet_cbam` | U-Net + CBAM | 24 channels | Adds channel and spatial attention; spatial attention uses average/max pooling and a 7 × 7 convolution. |
| `cnn_convlstm` | CNN–ConvLSTM | Six ordered monthly inputs | Shared CNN encoder per month; 3 × 3 ConvLSTM cells aggregate features at four scales (256, 128, 64, 32) before U-Net decoding. |
| `vit_seg` | ViT segmentation | 24 channels | 8 × 8 patch projection, 1,024 tokens for 256 × 256 input, 192-D embeddings, six Transformer blocks, six attention heads, and a progressive decoder with a shallow convolutional stem. Trained from scratch. |

The U-Net-style models use a four-stage encoder-decoder with skip connections. The common convolutional base width is 32 and dropout is 0.1. SE and CBAM modules are inserted into the multi-date U-Net feature pipeline.

## Training Methodology

The main six-model comparison uses the following shared setup:

| Setting | Value |
|---|---|
| Optimizer | AdamW |
| Initial learning rate | 1e-3 |
| Weight decay | 1e-4 |
| Learning-rate schedule | Cosine annealing |
| Maximum epochs | 50 |
| Batch size | 16 |
| Early-stopping patience | 10 epochs |
| Gradient clipping | Maximum L2 norm 1.0 |
| Seed | 42 |
| Main hardware | NVIDIA L40S GPUs on Rice University HPC |

### Multi-task loss

For each target, the loss is an equal combination of weighted binary cross-entropy (WBCE) and soft Dice loss:

```text
L_k = 0.5 * L_WBCE,k + 0.5 * L_Dice,k
L_total = L_extent + 1.5 * L_boundary
```

Positive-class weights are 1.0 for extent and 2.5 for boundaries. The boundary loss receives an additional 1.5 multiplier to emphasize parcel interfaces.

### Model selection

The checkpoint is selected using the validation score:

```text
Validation score = 0.5 * (Extent IoU + Boundary F1 at 20 m)
```

A 20 m tolerance corresponds to two Sentinel-2 pixels. The test split is reserved for final evaluation.

## Evaluation

The primary comparison thresholds sigmoid probabilities at 0.50.

- **Extent:** micro-averaged IoU, Dice, and average precision (AP).
- **Boundary:** precision, recall, exact F1 (0 m), tolerance-based F1 at 10 m and 20 m, and AP.
- **Statistical comparison:** paired, two-sided Wilcoxon signed-rank tests on per-chip extent IoU and exact boundary F1 across the 174 test chips.
- **Threshold analysis:** model- and target-specific thresholds are also selected on validation data, never on the test split.

Tolerance-based boundary metrics count a predicted boundary pixel as matched when it lies within the specified Euclidean distance of a reference boundary pixel. Precision and recall are combined using their harmonic mean.

## Main Results

Held-out test results for 174 chips. Scores are percentages; parameter count, training time, and inference time are shown in their respective units.

| Model | Params (M) | Train (s) | Infer (ms/chip) | Extent IoU | Extent Dice | Boundary P | Boundary R | Boundary F1 (0 m) | F1 (10 m) | F1 (20 m) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Single-date U-Net | 1.949 | 683.9 | 0.75 | 79.39 | 88.51 | 56.51 | 84.10 | 67.60 | 82.30 | 88.93 |
| Multi-date U-Net | 1.954 | 721.0 | 0.77 | 83.05 | 90.74 | 64.35 | 85.71 | 73.51 | 87.92 | 93.16 |
| U-Net + SE | 1.983 | 687.2 | 0.85 | 82.91 | 90.66 | 64.85 | 85.36 | 73.70 | 88.04 | 93.17 |
| U-Net + CBAM | 1.983 | 653.6 | 2.16 | 82.99 | 90.70 | 64.73 | 85.23 | 73.58 | 87.92 | 93.10 |
| CNN–ConvLSTM | 8.217 | 1,504.2 | 8.50 | **83.39** | **90.94** | **66.64** | 85.57 | **74.93** | **89.16** | **93.96** |
| ViT segmentation | 3.636 | 695.0 | 1.38 | 82.27 | 90.27 | 62.91 | 82.94 | 71.55 | 86.14 | 91.69 |

### Findings

- Multi-date channel stacking improves extent IoU by **3.66 percentage points** and exact boundary F1 by **5.91 points** over the June-only U-Net, primarily by improving boundary precision.
- CNN–ConvLSTM obtains the highest scores (83.39% extent IoU; 74.93% exact boundary F1), but has about 4.2× the parameters and 11× the inference time per chip of the multi-date U-Net.
- SE and CBAM produce negligible exact boundary F1 changes and slightly lower extent IoU than the multi-date U-Net.
- The evaluated small ViT, trained from scratch, outperforms the June-only baseline but trails the multi-date U-Net. This does not establish that ViTs generally underperform for this task.

## Temporal Ablation and Observation-Order Experiments

A separate ablation compares stacked U-Net, per-month CNN encoding with temporal mean aggregation, and per-month CNN encoding with ConvLSTM aggregation. These runs were performed on a Google Colab NVIDIA T4 with batch size 8 and seed 0, so they are **not directly comparable** to the main L40S results above.

| Ablation model | Params (M) | Extent IoU | Boundary F1 (0 m) | F1 (10 m) | F1 (20 m) |
|---|---:|---:|---:|---:|---:|
| Stacked U-Net | 1.95 | 83.26% | 74.33% | 88.52% | 93.47% |
| Per-month encoder + temporal mean | 1.95 | 82.90% | 74.29% | 88.58% | 93.52% |
| Per-month encoder + ConvLSTM | 8.22 | 83.29% | 75.08% | 89.18% | 93.84% |

Temporal mean aggregation performs similarly to channel stacking. ConvLSTM improves boundary F1 in this separate run, but its larger capacity and the different training setup prevent attributing the entire difference to recurrence.

In the main experiments, reversing or shuffling the months degrades both stacked U-Net and ConvLSTM. Thus, both approaches are order-sensitive; this diagnostic alone does not prove that recurrent phenological learning explains the ConvLSTM advantage.

## Qualitative Failure Cases and Limitations

The most difficult examples include:
- Isolated clearings, where agricultural and surrounding non-agricultural vegetation have similar spectral signatures.
- Small, fragmented parcels near urban areas.
- Narrow linear strips approximately 10–30 m wide, where mixed pixels make boundary localization difficult.

Important limitations:
- Results cover one country, one season, and the filtered official random chip split.
- The split is not spatially blocked. A 4 km nearest-training-chip distance does not eliminate spatial autocorrelation or establish geographic transferability.
- The main model comparison uses one run per model; multi-seed variability is not measured.
- ConvLSTM has substantially more parameters than stacked U-Net, so the independent effect of recurrence is unresolved.
- No pixel-level validity/label mask was used. Pixels without positive reference labels, including potentially omitted parcels, are treated as negatives.
- Tolerance-based boundary F1 measures spatial proximity, not parcel closure or topology.

Future work should prioritize spatially blocked evaluation, masked supervision, capacity-matched multi-seed experiments, and parcel-level assessment.

## Environment Setup

Install dependencies from the repository root:

```bash
git clone https://github.com/hg77-rice/ELEC576-field-boundary-detn.git
cd ELEC576-field-boundary-detn

python -m venv .venv
source .venv/bin/activate        # Linux/macOS
# Windows PowerShell: .venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install -r requirements.txt
```

The requirements include PyTorch 2.1+, torchvision 0.16+, NumPy, SciPy, pandas, h5py, tifffile, matplotlib, Pillow, tqdm, PyYAML, scikit-learn, and MLflow. For GPU training, install a PyTorch build compatible with your system's CUDA driver/runtime, then verify:

```bash
python -c "import torch; print(torch.__version__); print('CUDA available:', torch.cuda.is_available())"
```

## Reproducing the Experiments

Run all commands from the repository root.

### 1. Prepare and verify data

```bash
python -m utils.prepare_data \
    --region NL --crop-size 256 \
    --max-train 0 --max-val 0 --max-test 0 \
    --out-dir data/subset_NL_256

python -m utils.verify_dataset --data-dir data/subset_NL_256
```

Check `split_summary.json` and `manifest.csv`; the reported retained counts are 741/150/174 for train/validation/test.

For an offline pipeline smoke test, add `--synthetic` and use a separate output directory. Synthetic data is only for checking that the code runs, not for reproducing model performance.

### 2. Run a dry-run check

```bash
python train.py \
    --model unet_multidate \
    --data-dir data/subset_NL_256 \
    --crop-size 256 \
    --dry-run
```

### 3. Train one model

```bash
python train.py \
    --model unet_se \
    --data-dir data/subset_NL_256 \
    --crop-size 256 \
    --epochs 50 --batch-size 16 \
    --lr 1e-3 --weight-decay 1e-4 \
    --patience 10 --seed 42 --device cuda
```

Choose any model ID from:

```text
unet_single  unet_multidate  unet_se
unet_cbam    cnn_convlstm    vit_seg
```

Use `--device cpu` if CUDA is unavailable; training will be much slower.

### 4. Train all six models locally

This Bash loop applies the main experiment settings to every model:

```bash
for model in unet_single unet_multidate unet_se unet_cbam cnn_convlstm vit_seg
do
    python train.py \
        --model "$model" \
        --data-dir data/subset_NL_256 \
        --crop-size 256 \
        --epochs 50 --batch-size 16 \
        --lr 1e-3 --weight-decay 1e-4 \
        --patience 10 --seed 42 --device cuda
done
```

Training outputs are written under `outputs/` by default. Use `--output-root` to change this location.

### Convenience runner

`run_all.py` trains the registered models sequentially and invokes the comparison/report utilities:

```bash
python run_all.py \
    --data-dir data/subset_NL_256 \
    --epochs 50 --batch-size 16 --seed 42 --device cuda
```

**Note:** the current `run_all.py` convenience runner defaults to 30 epochs, and the shared training configuration defaults to patience 8. The command above sets epochs and batch size, but not patience. For the paper's 50-epoch/patience-10 setup, use the explicit Bash loop or the SLURM workflow below.

After training, the comparison and report utilities can also be run directly:

```bash
python -m utils.compare_results --output-root outputs

python -m utils.poster_report_artifacts \
    --data-dir data/subset_NL_256 \
    --output-root outputs --device cuda
```

## Running on SLURM

The scripts in `slurm_sample/` prepare the data, submit one GPU job per model, and run a summary job after all six models finish.

Before submission, edit/uncomment the account and partition directives in the relevant `.sbatch` files for your cluster. Set `PY` if your Python executable is not named `python`.

```bash
bash slurm_sample/submit_all.sh
```

If data is already prepared:

```bash
SKIP_PREP=1 bash slurm_sample/submit_all.sh
```

The workflow defaults to 256 × 256 inputs, 50 epochs, patience 10, batch size 16, and seed 42. Settings such as `DATA_DIR`, `OUTPUT_ROOT`, `EPOCHS`, `PATIENCE`, `BATCH_SIZE`, `SEED`, and `PY` can be overridden through the environment. GPU, memory, time, account, and partition requests are cluster-specific.

## Using a Model in Your Own Code

```python
import torch
from models import MODELS, MultiDateUNetCBAM

# Six months × four bands = 24 input channels
model = MultiDateUNetCBAM(in_channels=24)

x = torch.randn(1, 24, 256, 256)
logits = model(x)

# Output channel 0: field extent; channel 1: field boundary
extent_logits = logits[:, 0:1]
boundary_logits = logits[:, 1:2]

print(MODELS.keys())  # registered model IDs
```

The model implementations depend on PyTorch; the complete pipeline also uses the project utilities and dependencies in `requirements.txt`.

## Repository Structure

```text
ELEC576-field-boundary-detn/
├── ablations/          # Temporal aggregation and observation-order experiments
├── data/metadata/      # AI4Boundaries split-index metadata
├── models/             # U-Net, attention, ConvLSTM, and ViT architectures
├── slurm_sample/       # SLURM preparation, training, and summary scripts
├── utils/              # Data I/O, preparation, training, evaluation, reporting
├── requirements.txt
├── train.py            # Train/evaluate one selected model
├── run_all.py          # Sequential multi-model runner
└── LICENSE
```

Raw downloads, prepared data, checkpoints, MLflow files, metrics, and generated figures are created at runtime.

## References

1. R. d’Andrimont et al., “AI4Boundaries: An open AI-ready dataset to map field boundaries with Sentinel-2 and aerial photography,” *Earth System Science Data*, vol. 15, no. 1, pp. 317–329, 2023. [AI4Boundaries dataset portal](https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/DRLL/AI4BOUNDARIES/).
2. O. Ronneberger, P. Fischer, and T. Brox, “U-Net: Convolutional Networks for Biomedical Image Segmentation,” *Proc. MICCAI*, 2015.
3. X. Shi et al., “Convolutional LSTM Network: A Machine Learning Approach for Precipitation Nowcasting,” *Advances in Neural Information Processing Systems*, vol. 28, 2015.
4. J. Hu, L. Shen, and G. Sun, “Squeeze-and-Excitation Networks,” *Proc. IEEE/CVF CVPR*, 2018.
5. S. Woo et al., “CBAM: Convolutional Block Attention Module,” *Proc. ECCV*, 2018.
6. A. Dosovitskiy et al., “An Image is Worth 16×16 Words: Transformers for Image Recognition at Scale,” *Proc. ICLR*, 2021.

## License

MIT License. See [`LICENSE`](LICENSE).
