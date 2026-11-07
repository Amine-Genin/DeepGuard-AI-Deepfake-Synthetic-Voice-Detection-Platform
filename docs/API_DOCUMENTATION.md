# DeepGuard AI — REST API Documentation

**Base URL:** `http://127.0.0.1:8000/api/v1`  
**Interactive Swagger UI:** `http://127.0.0.1:8000/docs`

---

## 1. Detection Endpoints

### `POST /api/v1/detection/image`
- **Content-Type:** `multipart/form-data`
- **Parameters:**
  - `file` (required): Image file (`.png`, `.jpg`, `.jpeg`, `.webp`, `.bmp`, max `15 MB`).
  - `model` (optional query): `efficientnet_b0` | `resnet50`.
  - `mock` (optional query, boolean): Run in Development Mode (simulated inference).
- **Responses:**
  - `201 Created`: Returns `AnalysisResponse` with `prediction_label` (`REAL` | `FAKE` | `UNCERTAIN`), `suspicion_score`, `confidence`, `ela_heatmap_base64`, `detected_face_base64`, and `forensic_metrics`.
  - `400 Bad Request`: Invalid extension or magic-byte signature violation.
  - `503 Service Unavailable`: Returned in Production Mode when `models/image/best_model.pth` is not trained/loaded yet.

### `POST /api/v1/detection/video`
- **Content-Type:** `multipart/form-data`
- **Parameters:**
  - `file` (required): Video file (`.mp4`, `.avi`, `.mov`, max `100 MB`).
  - `model` (optional query): `efficientnet_b0` | `resnet50`.
  - `mock` (optional query, boolean): Run in Development Mode.
- **Responses:**
  - `201 Created`: Returns `AnalysisResponse` with `frame_predictions`, `suspicious_timestamps`, `analyzed_frames_count`, and overall `suspicion_score`.
  - `503 Service Unavailable`: Returned in Production Mode when `models/video/best_model.pth` is not trained/loaded yet.

### `POST /api/v1/detection/audio`
- **Content-Type:** `multipart/form-data`
- **Parameters:**
  - `file` (required): Audio file (`.wav`, `.mp3`, `.flac`, `.ogg`, max `30 MB`).
  - `model` (optional query): `speccnn_2d` | `audioresnet_1d`.
  - `mock` (optional query, boolean): Run in Development Mode.
- **Responses:**
  - `201 Created`: Returns `AnalysisResponse` with `prediction_label` (`REAL VOICE` | `SYNTHETIC VOICE` | `UNCERTAIN`), `spectrogram_base64`, `spectral_profile`, and `acoustic_metrics`.
  - `503 Service Unavailable`: Returned in Production Mode when `models/audio/best_model.pth` is not trained/loaded yet.

---

## 2. Model Status & Evaluation Endpoints

### `GET /api/v1/models/status`
Returns training status (`Trained` / `Not trained`), checkpoint availability, expected checkpoint path, model version, compute device (`cpu` / `cuda`), and operating mode (`production_real_inference` vs `development_simulated`).

### `GET /api/v1/models/evaluation`
Returns test-set evaluation metrics loaded from `models/{image,video,audio}/evaluation_metrics.json`. If models have not been evaluated yet, returns `"evaluation_ready": false` and `"models": []`.

---

## 3. History, Dashboard, Settings & Health Endpoints

- `GET /api/v1/analyses`: Paginated, searchable, filterable list of analyses.
- `GET /api/v1/analyses/{analysis_id}`: Full details for a single analysis.
- `DELETE /api/v1/analyses/{analysis_id}`: Delete an analysis record.
- `GET /api/v1/dashboard/stats`: Real-time aggregated dashboard counters and distributions.
- `GET /api/v1/settings` & `PUT /api/v1/settings`: Retrieve or update thresholds, default architectures, and Development Mode.
- `GET /api/v1/health`: System health and checkpoint readiness check.

