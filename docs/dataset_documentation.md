# DeepGuard AI — Dataset Preparation & Anti-Leakage Methodology

**Authors:** Amine Genin & Aymane Bensaadoun (Group 9)

---

## 1. Research Datasets Addressed

1. **FaceForensics++ (`https://github.com/ondyari/FaceForensics`):**
   - Focuses on four facial manipulation techniques: Deepfakes (autoencoder face swap), Face2Face (facial reenactment), FaceSwap (graphics-based swap), and NeuralTextures (GAN-rendered facial expressions).
   - Key artifacts: perimeter blending boundaries, inner-face resolution degradation, and double JPEG compression residuals.
2. **Deepfake Detection Challenge — DFDC (`https://ai.meta.com/datasets/dfdc/`):**
   - Introduces temporal frame flicker, varying compression bitrates, and illumination mismatches across video frames.
3. **ASVspoof (`https://www.asvspoof.org/`):**
   - Logical Access (LA) partition addressing Text-to-Speech (TTS) and Voice Conversion (VC) spoofing attacks against Automatic Speaker Verification systems.
   - Key artifacts: over-smoothed higher-order MFCC trajectories, rigid pitch contours, and neural vocoder phase/high-frequency anomalies above 5.5 kHz.

---

## 2. Identity-Disjoint Splitting Protocol

A common pitfall in deepfake detection research is **identity leakage**: placing different frames from the same video or different utterances from the same speaker into both the training set and the test set. This causes the CNN to memorize speaker identity rather than manipulation artifacts.

In `ml/image/dataset.py` (`split_by_identity`), DeepGuard AI groups all records by `identity_id` first, shuffles the unique identity list with a fixed cryptographic seed (`seed=42`), and assigns:
- **70% of identities** to `train`
- **15% of identities** to `val`
- **15% of identities** to `test`

Automated unit test `test_identity_disjoint_splitting_has_zero_leakage` in `tests/test_ml_pipeline.py` verifies `train_ids.isdisjoint(val_ids)`, `train_ids.isdisjoint(test_ids)`, and `val_ids.isdisjoint(test_ids)`.

