# DeepGuard AI — Trained Model Checkpoints & Evaluation Metrics

This directory holds trained PyTorch checkpoints (`models/checkpoints/`) and held-out test set evaluation reports (`models/evaluation_metrics.json`).

---

## Registered Architectures

| Model ID | Architecture | Modality | Checkpoint Path | Description |
| :--- | :--- | :--- | :--- | :--- |
| `efficientnet_b0_v1` | `DeepfakeEfficientNetB0` | Image & Video | `models/checkpoints/efficientnet_b0_best.pt` | EfficientNet-B0 CNN fused with an 8-D physical forensic vector (ELA, 2D DCT, boundary seam anomaly, chromatic gradient mismatch, noise residual). |
| `resnet50_v1` | `DeepfakeResNet50` | Image & Video | `models/checkpoints/resnet50_best.pt` | ResNet50 CNN fused with the 8-D forensic artifact branch for comparative visual benchmarking. |
| `speccnn_2d_v1` | `SpecCNN2D` | Audio | `models/checkpoints/speccnn_2d_best.pt` | 2D Convolutional Neural Network over `(1, 64, 251)` Log-Mel Spectrograms fused with 10-D ASVspoof prosodic & vocoder features. |
| `audioresnet_1d_v1` | `AudioResNet1D` | Audio | `models/checkpoints/audioresnet_1d_best.pt` | 1D Residual Temporal Convolutional Network over spectral band trajectories fused with 10-D acoustic features. |

---

## Re-Training & Benchmarking Commands

```bash
# Train and evaluate all 4 models and regenerate models/evaluation_metrics.json
python -m ml.evaluation.run_full_benchmark

# Or train individual models:
python -m ml.image.train --arch efficientnet_b0 --epochs 10
python -m ml.image.train --arch resnet50 --epochs 10
python -m ml.audio.train --arch speccnn_2d --epochs 12
python -m ml.audio.train --arch audioresnet_1d --epochs 12
```

