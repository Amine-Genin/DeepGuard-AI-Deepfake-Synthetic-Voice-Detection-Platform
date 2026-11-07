export type MediaModality = "image" | "video" | "audio";

export interface FramePrediction {
  sequence_id: number;
  frame_index: number;
  timestamp_sec: number;
  timestamp_formatted: string;
  suspicion_score: number;
  prediction_label: string;
  confidence: number;
  face_detected: boolean;
  boundary_seam_anomaly: number;
  ela_p95: number;
  is_suspicious: boolean;
  thumbnail_base64?: string | null;
}

export interface SuspiciousTimestamp {
  frame_index: number;
  timestamp_sec: number;
  timestamp_formatted: string;
  suspicion_score: number;
  reason: string;
}

export interface AnalysisResponse {
  id: str;
  filename: string;
  media_type: MediaModality;
  mime_type: string;
  file_size_bytes: number;
  file_sha256: string;
  prediction_label: "REAL" | "FAKE" | "UNCERTAIN" | "REAL VOICE" | "SYNTHETIC VOICE";
  suspicion_score: number;
  confidence: number;
  uncertainty_threshold_low: number;
  uncertainty_threshold_high: number;
  model_id: string;
  inference_mode: string;
  processing_duration_ms: number;
  created_at: string;
  probabilistic_disclaimer: string;
  details: {
    is_simulated?: boolean;
    face_detected?: boolean;
    num_faces?: number;
    bbox?: { x: number; y: number; width: number; height: number };
    resolution?: string;
    forensic_metrics?: Record<string, number>;
    acoustic_metrics?: Record<string, number>;
    findings?: string[];
    analyzed_image_base64?: string;
    detected_face_base64?: string;
    ela_heatmap_base64?: string;
    spectrogram_base64?: string;
    spectral_profile?: Array<{ mel_band: number; approx_freq_hz: number; energy_db_norm: number }>;
    audio_metadata?: Record<string, number>;
    video_metadata?: Record<string, number | string>;
    analyzed_frames_count?: number;
    faces_detected_count?: number;
    suspicious_frames_count?: number;
    temporal_metrics?: Record<string, number>;
    frame_predictions?: FramePrediction[];
    suspicious_timestamps?: SuspiciousTimestamp[];
    keyframe_preview_base64?: string;
  };
}

type str = string;

export interface AnalysisListItem {
  id: string;
  filename: string;
  media_type: MediaModality;
  file_size_bytes: number;
  file_sha256: string;
  prediction_label: string;
  suspicion_score: number;
  confidence: number;
  model_id: string;
  inference_mode: string;
  processing_duration_ms: number;
  created_at: string;
}

export interface PaginatedAnalysesResponse {
  items: AnalysisListItem[];
  total: number;
  page: number;
  page_size: number;
  total_pages: number;
}

export interface DashboardStatsResponse {
  total_analyses: number;
  real_media_detected: number;
  fake_media_detected: number;
  uncertain_predictions: number;
  average_suspicion_score: number;
  average_processing_ms: number;
  modality_distribution: Array<{ name: string; modality: string; count: number }>;
  verdict_distribution: Array<{ name: string; count: number; color: string }>;
  recent_analyses: AnalysisListItem[];
  model_performance_overview: Array<{
    model_id: string;
    architecture: string;
    modality: string;
    accuracy: number;
    f1_score: number;
    roc_auc: number;
    test_samples: number;
  }>;
}

export interface ModalityModelStatus {
  modality: "image" | "video" | "audio";
  model_name: string;
  architecture: string;
  trained: boolean;
  status_label: "Trained" | "Not trained";
  checkpoint_available: boolean;
  checkpoint_path: string;
  version: string;
  device: string;
  inference_ready: boolean;
  message: string;
}

export interface ModelsStatusResponse {
  operating_mode: "production_real_inference" | "development_simulated";
  development_mode_enabled: boolean;
  all_checkpoints_ready: boolean;
  device_available: string;
  cuda_available: boolean;
  models: ModalityModelStatus[];
  active_settings: RuntimeSettings;
}

export interface ModelEvaluationItem {
  model_id: string;
  architecture: string;
  modality: "image" | "video" | "audio";
  test_samples: number;
  accuracy: number;
  precision: number;
  recall: number;
  f1_score: number;
  roc_auc: number;
  checkpoint_path?: string;
  evaluated_at?: string;
  confusion_matrix: {
    tn: number;
    fp: number;
    fn: number;
    tp: number;
  };
  roc_curve: Array<{ fpr: number; tpr: number }>;
}

export interface EvaluationResponse {
  evaluation_ready: boolean;
  generated_at: string | null;
  message?: string;
  models: ModelEvaluationItem[];
}

export interface RuntimeSettings {
  visual_model: "efficientnet_b0" | "resnet50";
  audio_model: "speccnn_2d" | "audioresnet_1d";
  uncertainty_threshold_low: number;
  uncertainty_threshold_high: number;
  max_video_frames: number;
  allow_mock_inference: boolean;
}
