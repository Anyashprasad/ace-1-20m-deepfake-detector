# ACE Edge

**A compact face-manipulation detector that runs on a laptop CPU.** 3.0 M parameters, 12 MB of learned weights, no GPU required.

[![CI](https://github.com/Anyashprasad/ACE-deepfake-detector/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Anyashprasad/ACE-deepfake-detector/actions/workflows/ci.yml)
[![Release](https://img.shields.io/badge/weights-v1.0.0-2563eb)](https://github.com/Anyashprasad/ACE-deepfake-detector/releases/tag/ace-edge-v1.0.0)
![Python 3.11](https://img.shields.io/badge/python-3.11-3776ab)
![TensorFlow 2.20](https://img.shields.io/badge/TensorFlow-2.20-ff6f00)
![Inference: CPU](https://img.shields.io/badge/inference-CPU-14b8a6)
![Research only](https://img.shields.io/badge/use-research%20only-475569)

| 0.994 AUROC | 0.904 F1 | 1.84× speedup | ~0.25 s per image |
| :---: | :---: | :---: | :---: |
| face manipulation, validation | precision 0.935, recall 0.875 | training throughput, two T4s vs. one | laptop CPU, including decode |

[Quickstart](#quickstart) · [Results](#results) · [Architecture](#architecture) · [Limitations](#limitations) · [Model card](ace-edge/MODEL_CARD.md)

## Quickstart

You need Python 3.11. The weights are a 60 MB download.

```bash
# Skip the ~500 MB of historical LFS models; ACE Edge does not use them
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/Anyashprasad/ACE-deepfake-detector.git
cd ACE-deepfake-detector/ace-edge

python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements-inference.txt

curl -LO https://github.com/Anyashprasad/ACE-deepfake-detector/releases/download/ace-edge-v1.0.0/ace-edge-v1.weights.h5
python -m ace_edge.inference --image /path/to/face.jpg
```

The command prints JSON. This is the real output for an image of random noise:

```json
{
  "predicted_class": "ai_generated",
  "probabilities": {
    "likely_real": 0.3873,
    "ai_generated": 0.5960,
    "face_manipulated": 0.0168
  }
}
```

That example is also a warning: the model always picks one of three classes, even for input that is not a face.

The CLI checks the weights against their published SHA-256 before loading, and hides any GPU from TensorFlow unless you set `CUDA_VISIBLE_DEVICES` yourself. The [ACE Edge guide](ace-edge/README.md) covers the Python API and local face crops.

## Results

Release v1.0.0, `face_manipulated` class, on a validation partition of 4,864 samples (720 manipulated):

| Precision | Recall | F1 | AUROC | PR-AUC |
| ---: | ---: | ---: | ---: | ---: |
| 0.9347 | 0.8750 | **0.9039** | **0.99394** | 0.95671 |

<p align="center">
  <img src="assets/ace-edge-face-metrics.svg" alt="Bar chart of ACE Edge face-manipulation metrics on the validation partition" width="720">
</p>

Training on two T4 GPUs ran **1.8437×** faster than on one (95% CI 1.8396–1.8458, 10 fresh-process, counterbalanced repetitions), above the 1.35× gate set beforehand. This measures training throughput on synthetic inputs, not inference.

<p align="center">
  <img src="assets/ace-edge-t4-benchmark.svg" alt="Dual-T4 training speedup of 1.84 times against a 1.35 times gate" width="720">
</p>

**How to read these numbers.** FaceForensics++ source families are kept disjoint from training, but the same validation partition also selected the best checkpoint, so expect somewhat lower scores on new data. The manifests and per-sample predictions are not published, so the metrics cannot be recomputed from this repository alone.

## Architecture

```mermaid
flowchart LR
    G["Full image<br/>224 × 224"] --> B["Shared MobileNetV3-Large"]
    L["Face crop (optional)<br/>224 × 224"] --> B
    B --> GF["Global features<br/>960"]
    B --> LF["Local features<br/>960"]
    V["local_valid<br/>0 or 1"] --> X(("×"))
    LF --> X
    GF --> C["Concat + dropout"]
    X --> C
    C --> S["Softmax"]
    S --> R["likely_real"]
    S --> A["ai_generated"]
    S --> F["face_manipulated"]
```

- **One backbone, two views.** The full image and the face crop share weights, so the second view adds no backbone parameters.
- **Explicit missing evidence.** Without a crop, `local_valid = 0` removes the local branch entirely.
- **Leakage checks that stop the run.** Training refuses to start if a source family, an exact file, or a near-duplicate (perceptual hash within 4 bits) appears in two splits.
- **Held-out generators.** Stable Diffusion 1.5, Midjourney and VQDM are never used for fitting or calibration.

## Limitations

- **Research only.** Scores are not proof that media is authentic or fake. Do not use them for identity verification, enforcement or criminal attribution.
- **Not a general AI-image detector.** The `ai_generated` class is exploratory and transfers unevenly to unseen generators, with VQDM the weakest.
- **No external benchmark yet.** This repository does not report an ACE Edge result on SDFVD, the dataset reserved for external testing.
- **No face detector and no abstention.** Supply your own crop if you want the local branch.

The predecessor, ACE 2.4, scored near 99% in development and then **50% balanced accuracy with 0% fake recall** on SDFVD. ACE Edge's split and leakage rules exist because of that failure.

## Tests

The suite runs on CPU in a few seconds and needs no weights or network access:

```bash
cd ace-edge
pip install -r requirements-dev.txt
python -m pytest tests review/tests
```

It covers preprocessing, model structure, weight loading, CLI errors, metrics, split-leakage checks and the release review. CI does not install TensorFlow, so the model tests are skipped there; run them locally.

## Repository layout

```text
ace-edge/            Current model
  ace_edge/          Inference, model, data checks, metrics, training
  tests/             CPU unit tests
  review/            Independent release checks and frozen gates
  tools/             Dataset manifest builders
  configs/           Kaggle dual-T4 training config
  MODEL_CARD.md      Intended use, evidence, limits
ace-backend/         ACE 2.4 FastAPI service (historical)
ace-frontend/        ACE 2.4 Next.js demo (historical)
models/              Historical weights (Git LFS)
assets/              README figures
```

## Licence

The v1.0.0 weights are released for research and non-commercial use under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/); keep attribution to ACE Edge, FaceForensics++ and GenImage. The source code does not have a licence file yet.

## Further reading

- [Model card](ace-edge/MODEL_CARD.md)
- [Training and Python API](ace-edge/README.md)
- [Dataset notices](ace-edge/DATASET_NOTICES.md)
- [Release review](ace-edge/review/README.md)
