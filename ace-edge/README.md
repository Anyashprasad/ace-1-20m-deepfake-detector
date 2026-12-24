# ACE Edge guide

How to use the released model from Python and how training is set up. For results and limits, see the [project README](../README.md) and the [model card](MODEL_CARD.md). Run every command from this directory.

## Inference

Install and download the weights as shown in the [quickstart](../README.md#quickstart), then:

```bash
python -m ace_edge.inference --image photo.jpg
python -m ace_edge.inference --image photo.jpg --local-image face_crop.jpg
```

| Option | Purpose |
| --- | --- |
| `--image` | Full image or face crop. JPEG, PNG, BMP or GIF (first frame). |
| `--local-image` | Optional face crop from your own detector. |
| `--weights` | Weights path. Default: `./ace-edge-v1.weights.h5`. |
| `--no-checksum` | Load weights that are not the v1.0.0 release file. |

Expected SHA-256 of the release file:

```text
cc88d6e5a5a744a7e51645787a34f5c3c077c1d7e7ea6f53a532bdf2f02052fa
```

### Python API

Load the model once and reuse it:

```python
import tensorflow as tf
from ace_edge.inference import load_release_model, predict_image

model = load_release_model(tf, "ace-edge-v1.weights.h5")
print(predict_image(tf, model, "photo.jpg"))
```

Images are resized to 224 × 224 RGB and scaled to `[-1, 1]`, as in training. Without a local crop, `local_valid=0` switches the local branch off.

The learned classes are `likely_real`, `ai_generated` and `face_manipulated`. `inconclusive` is reserved for a future abstention policy and is never returned.

## Training

Training is built for Kaggle and refuses to run on anything except exactly two NVIDIA T4 GPUs. The datasets, manifests and ImageNet starting weights are not in Git; read [DATASET_NOTICES.md](DATASET_NOTICES.md) first.

1. Install `requirements-kaggle.txt`.
2. List the mounted datasets: `python -m ace_edge.discover --root /kaggle/input --output /kaggle/working/input_inventory.json`
3. Build the frozen manifests with `tools/build_manifests.py`. The required columns are in `ace_edge/data.py`.
4. Run `kaggle_entry.py`. It resolves the mounted paths, runs the one-versus-two-GPU benchmark, then starts training.

Do not call `ace_edge.train` directly with `configs/kaggle_dual_t4.json`: it needs the benchmark report path that `kaggle_entry.py` adds.

Training stops if the benchmark's lower confidence bound is below 1.35×, any file differs from its manifest, any validation prediction is missing or duplicated, or the output exceeds 2 GiB.

The separate release checks are in [`review/`](review/README.md). Failing one allows a negative research report, not deployment.
