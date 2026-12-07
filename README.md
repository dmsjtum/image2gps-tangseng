# Image2GPS · Tangseng · CIS 5190

Image2GPS predicts GPS coordinates from a phone photo taken on Penn's campus between 33rd and 34th Streets and Walnut and Spruce Streets. The final submission scored **26.05 m** mean error against the **63.41 m** leaderboard baseline and took **7.68 s** of total CPU inference for **120 photos**.

## Model at a glance

The model has a training path and an inference path.

![Model overview: solid arrows are inference, dashed boxes are training only](figures/F12_overview.png)

The photo and map in this overview are illustrations. A detailed diagram with a real validation photo is [F12_architecture.png](figures/F12_architecture.png) ([vector PDF](figures/F12_architecture.pdf)): photo `img_1611` (row 181), shown with the prediction of the same ensemble trained on the training split only (1,172 walkway points), which never saw this photo; its prediction is 9.7 m from the label. That diagram uses the code's terms: a *node* is a walkway point, and the *posterior* is the predicted probability over the points.

- **Inference.** A photo goes through two pretrained backbones, ConvNeXt-T and DINOv2 ViT-S/14. Each has a linear head that scores 1,375 points on and near the campus walkways, so the model classifies among walkway points instead of regressing coordinates; we call it the walkway-point classifier. The two probability vectors are averaged, and the predicted location is the probability-weighted mean of the point positions.
- **Training.** Each backbone is trained on its own with the energy score, ES(P, y) = E‖X − y‖ − ½ E‖X − X′‖, a proper scoring rule computed in metres. The training photos get synthetic light and weather changes.

## Training

Each step names the code that implements it. Paths are relative to this folder.

1. **Data and split.** 1,989 of our own photos. Model selection uses the team split on 20 m cells: train 1,303, val 351, buffer 335. Buffer photos are close to val photos, so they are kept out of training and used only to choose the softmax temperature. The final members are refit on all 1,989 photos.
2. **Walkway points.** OSM walkway points at least 3 m apart, plus 5 m grid points within 12 m of a training photo. Grid points within 3 m of a walkway point are dropped. This gives 1,172 points for the train split and 1,375 for all photos, in a local metric frame (x east, y north). The code calls them nodes. Code: `src/geo.py`, `build_nodes` (line 30), called from `src/prepare.py`.
3. **Augmentation.** Images are cached at 256 × 256, and each training image is randomly cropped to 224 × 224 (scale 0.6–1.0). Then, in order:
   - colour jitter (p 0.8) and a rotation of up to 5°;
   - fog (p 0.15);
   - brightness 0.3–1.2× with gamma 0.7–1.8 (p 0.5);
   - colour temperature ±15% (p 0.5);
   - Gaussian blur (p 0.2);
   - noise on darkened images;
   - JPEG quality 30–95 (p 0.3);
   - greyscale (p 0.05);
   - ImageNet normalisation;
   - random erasing (p 0.25).

   Code: `src/train_lib.py`, `light_transform` (line 37) and `StrongAug` (line 57).
4. **Network, one per member.** A linear head maps the backbone's 768-d feature to one logit per walkway point. Code: `src/train_lib.py`, `Net` (line 138), and `submission/model.py`, `ViTS14` (line 42).
   - ConvNeXt-T is ImageNet-pretrained and gives a 768-d feature.
   - DINOv2 ViT-S/14 is self-supervised pretrained. We re-implemented it (384-d tokens, 12 blocks, 6 heads, 14-pixel patches) so the submission needs no network access. Its feature is the CLS token concatenated with the mean patch token, 768-d. The official weights are loaded into it, and its output matches the official model exactly (maximum difference 0).
5. **Loss.** The energy score of the softmax distribution p over the walkway points cᵢ, against the true position y: ES(p, y) = Σᵢ pᵢ‖cᵢ − y‖ − ½ Σᵢⱼ pᵢpⱼ‖cᵢ − cⱼ‖. It is computed in metres and divided by the spread of the training positions. Code: `src/train_lib.py`, `make_loss` (line 214; energy score at lines 236–240).
6. **Optimisation.** AdamW, batch 32, 16 epochs, weight decay 0.05.
   - Learning rates: 2e-5 for early layers; 1e-4 for the last stage (ConvNeXt-T) or the last three blocks (ViT); 1e-3 for the head.
   - The learning rate is multiplied by 0.3 after epochs 8 and 12. Gradients are clipped at norm 5.
   - An exponential moving average of the weights (decay 0.99) is what gets evaluated and saved.

   Code: `src/train_lib.py`, `param_groups` (line 182) and `ema_update` (line 206); `src/run_round2.py` (line 38 and lines 105–170).

   ![Training loss and validation error by epoch](figures/F13_training_curves.png)

   Left: training loss (energy score, m) of the two submitted members on all 1,989 photos. Right: validation error on the training split, three seeds (mean and range), monitored with the EMA weights and median decoding at T = 1, so end values differ slightly from the validation table.
7. **Model selection.** Configurations were compared on val by mean error over three seeds, on clean photos and averaged over five fixed synthetic shifts (night, dusk, fog, blur + JPEG, overcast). Temperatures were chosen on the buffer. This is how the two members and T = 0.7 were picked; see [Validation results](#validation-results) and [results and provenance](docs/RESULTS.md).
8. **Final fit.** Each member (seed 42) is refit on all 1,989 photos with the 1,375 walkway points, and its EMA weights are saved. Code: `src/run_round2.py --fit all`.

## Inference

The leaderboard runs these steps on each test photo, using the code in `submission/`.

1. **Preprocess.** Read the CSV, then for each image:
   - apply its EXIF orientation and convert it to RGB;
   - resize it to 224 × 224 (bilinear);
   - apply ImageNet normalisation.

   No row is skipped or reordered. Code: `submission/preprocess.py`, `prepare_data` (line 18).
2. **Score the walkway points.** Each member (ConvNeXt-T or DINOv2 ViT-S/14, with its linear head) gives 1,375 logits. Code: `submission/model.py`, `Member` (line 64).
3. **Combine.** Each member's logits are divided by T = 0.7 and passed through a softmax in float64. The two probability vectors are averaged with equal weights.
4. **Decode.** The prediction is the probability-weighted mean ŷ = Σᵢ p̄ᵢ cᵢ of the point positions, in the local metric frame. It is converted to float64 latitude and longitude with the stored frame constants. Code: `submission/model.py`, `Model.forward` (lines 126–135) and `predict` (line 137).

   With mean decoding, the ensemble prediction is the midpoint of the two members' predictions. So in the local metric frame its error on any photo is at most the average of the two members' errors.
5. **Package.** The package is `model.py`, `preprocess.py` and `model.pt`. Code: `src/make_submission.py`.
   - `model.pt` holds both members' weights, the walkway-point positions, T, the decoder flag and the frame constants.
   - It is not in this release; see [checkpoint information](submission/WEIGHTS.md).
6. **Speed.** 7.68 s in total for the 120 leaderboard photos on the course CPU backend, and 644 s for all 1,989 photos on 2 CPU cores of the Colab VM.

## Validation results

Errors are mean Haversine distances in metres on the 20 m spatial holdout. Learned rows average three seeds or three same-seed model pairs. Clean uses the validation photos as taken. Shift is the mean error over five synthetic versions of the same photos (night, dusk, fog, blur + JPEG, overcast): the course states that its hidden test includes distribution shifts, and all our photos were taken in daylight.

| Configuration | Clean (m) | Shift (m) |
| --- | ---: | ---: |
| Predict campus centre | 85.7 | 85.7 |
| Regression, ResNet-18 | 39.6 | 52.9 |
| Walkway-point classifier, ResNet-18 | 36.1 | 49.1 |
| + ConvNeXt-T | 32.0 | 43.1 |
| + strong augmentation | 32.8 | 35.8 |
| + weighted-mean decoding | 31.1 | 34.1 |
| + DINOv2 ensemble (final) | 28.65 | 30.70 |

Rows 3–5 use top-64 geometric-median decoding. The weighted-mean decoding row uses T = 1. At T = 0.7, chosen on the buffer, its results are 31.11 m clean and 33.98 m under shift. See [results and provenance](docs/RESULTS.md).

![Validation error by design step, clean and shifted](figures/F7_results.png)

## Layout

| Path | Contents |
| --- | --- |
| `src/` | Training: data preparation, training, analysis and packaging code, and the sampled walkway points |
| `submission/` | Inference: final model and preprocessing source, with [checkpoint information](submission/WEIGHTS.md) |
| `scripts/colab/` | Original Colab scripts for the single-model refit and ensemble run |
| `analysis/` | Label audit and cross-date experiments |
| `results/` | Screening, multi-seed evaluation, backbones, ensemble tests and learning curve |
| `figures/` | Figures used in the project presentation |

## Reproduction

The historical VM environment was PyTorch `2.14.1+cu130`, torchvision `0.29.1+cu130` and NumPy `2.4.6`. The commands below retain the historical Colab paths and arguments. Use the contents of `src/` as the working tree at `/content/walkgeo`.

### 1. Prepare the data (training)

Use `dataset/` from the team repository at commit `dfb8feb04b58d035044c6377f0b90ad0e5115c9b`, or the Hugging Face release [dataset link]. The historical commands expect images and the `train.csv`, `val.csv` and `buffer.csv` manifests under `/content/repo/dataset`, and the team helpers under `/content/repo/project_a`. Hugging Face layout compatibility is (not verified).

From [ens_chain.sh](scripts/colab/ens_chain.sh#L47):

```bash
cd /content/walkgeo && python prepare.py --repo /content/repo --prep /content/prep
```

### 2. Train the members (training)

Run from `/content/walkgeo` on the Colab GPU. The ConvNeXt-T member was taken from an existing full-data package at `/content/old_pkg`. That package came from the fourth T4 session: its refit and single-model packing commands are in [t4_chain4.sh](scripts/colab/t4_chain4.sh#L22-L24) and are the same as in the earlier [t4_chain3.sh](scripts/colab/t4_chain3.sh#L17-L24). Retraining reproduces the recipe, not bit-identical weights.

```bash
log() { echo "$(date -u +%H:%M:%S) $*" >> /content/chain.log; }
NP=$(nproc); W=$(( NP > 6 ? 6 : NP ))
F=/content/final; SUB=$F/submission_walkgeo; mkdir -p $F
python run_round2.py --fit all --out /content/r2all --groups f --seeds 42 --workers $W > /content/r2all.log 2>&1 || { log FAIL_RETRAIN; exit 1; }
python make_submission.py --members f:42 --T 1.0 --decoder mean --out $SUB > $F/make_submission.out 2>&1 || { log FAIL_PACKAGE; exit 1; }
```

Place the earlier package's `model.pt` and `preprocess.py` at `/content/old_pkg` as expected by the ensemble script.

The DINOv2 refit command is from [ens_chain.sh](scripts/colab/ens_chain.sh#L66-L77):

```bash
python run_round2.py --fit all --out /content/r2all --groups dinov2s --seeds 42 --save-weights dinov2s --workers $W \
    > /content/r2all.log 2>&1 || { log FAIL_RETRAIN; exit 1; }
```

### 3. Package the ensemble (inference)

The original [ens_chain.sh](scripts/colab/ens_chain.sh#L83-L91) defines `mk` and invokes it for the ensemble. These commands use the refit weights in `/content/r2_weights` and the original single-model package in `/content/old_pkg`.

```bash
SHA=dfb8feb04b58d035044c6377f0b90ad0e5115c9b; OLD=/content/old_pkg; F=/content/final; E=$F/ensemble
mk() {   # mk <name> <members> <T> [--from-package ...] -> $F/<name>/submission_<name>
  local n=$1 m=$2 t=$3; shift 3
  mkdir -p $F/$n && python -B make_submission.py --members $m "$@" --T $t --decoder mean \
    --preprocess $OLD/preprocess.py --out $F/$n/submission_$n > $F/$n/make_submission.out 2>&1
}
FP="--from-package f:42=$OLD/model.pt:0"
mk ensemble f:42,dinov2s:42 0.7 $FP
```

For the submitted package, download `model.pt` from the [v1.0 release](https://github.com/dmsjtum/image2gps-tangseng/releases/tag/v1.0) and place it alongside the source in `submission/`.

### 4. Test the package (inference)

The retained T1–T3 checks are in [ens_chain.sh](scripts/colab/ens_chain.sh#L92-L132). They require the original single-member packages and the ensemble; results are in [tests.txt](results/ensemble/tests.txt). The course CPU command for T4 is from [ens_chain.sh](scripts/colab/ens_chain.sh#L133-L145):

```bash
SUB=$E/submission_ensemble; P=$E/parts
mkdir -p /content/tscheck/cache && cp /content/repo/project_a/test_submission.py /content/repo/project_a/common.py /content/tscheck/
cd /content/tscheck && t0=$(date +%s.%N)
taskset -c 0,1 python -B test_submission.py --submission $SUB --dataset /content/repo/dataset --all-images \
  > $F/test_submission_vm.txt 2>&1
```

Here `E` is `/content/final/ensemble`, as defined in the script. The archived outputs describe the historical VM run. End-to-end execution from this release is (not verified).

## Team members and contributions

[team members and contributions]

## AI use

[same disclosure as the report]

## Links

- Team repository [CIS5190_Tangseng_project](https://github.com/xkaiyue/CIS5190_Tangseng_project)
- Hugging Face dataset [dataset link]
- Checkpoint [`model.pt`, v1.0 release](https://github.com/dmsjtum/image2gps-tangseng/releases/download/v1.0/model.pt)
