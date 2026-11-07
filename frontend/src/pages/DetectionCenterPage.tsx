import React, { useEffect, useRef, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import {
  AlertCircle,
  CheckCircle2,
  FileAudio,
  FileImage,
  FileVideo,
  Loader2,
  Shield,
  ShieldAlert,
  Sparkles,
  UploadCloud,
} from "lucide-react";
import { apiService } from "../services/api";
import type { MediaModality, ModalityModelStatus } from "../types/api";
import { formatBytes } from "../utils/cn";
import { createSamplePortraitFile, createSampleWavFile } from "../utils/sampleGenerator";

const MODALITY_CONFIG: Record<
  MediaModality,
  {
    title: string;
    subtitle: string;
    accept: string;
    extensions: string[];
    maxSizeMB: number;
    models: Array<{ id: string; label: string }>;
  }
> = {
  image: {
    title: "Deepfake Image Detection",
    subtitle: "Facial extraction, Error Level Analysis (ELA), 2D DCT frequency & CNN artifact classification",
    accept: ".png,.jpg,.jpeg,.webp,.bmp,image/*",
    extensions: [".png", ".jpg", ".jpeg", ".webp", ".bmp"],
    maxSizeMB: 15,
    models: [
      { id: "efficientnet_b0", label: "EfficientNet-B0 + Forensic Fusion (Recommended)" },
      { id: "resnet50", label: "ResNet50 + Forensic Fusion" },
    ],
  },
  video: {
    title: "Deepfake Video Detection",
    subtitle: "OpenCV multi-frame sampling, facial tracking, temporal flicker & suspicious timestamp detection",
    accept: ".mp4,.avi,.mov,video/*",
    extensions: [".mp4", ".avi", ".mov"],
    maxSizeMB: 100,
    models: [
      { id: "efficientnet_b0", label: "EfficientNet-B0 Temporal Pipeline (Recommended)" },
      { id: "resnet50", label: "ResNet50 Temporal Pipeline" },
    ],
  },
  audio: {
    title: "Synthetic Voice Detection",
    subtitle: "16 kHz standardization, Librosa Log-Mel Spectrogram, MFCC delta flux & ASVspoof neural classification",
    accept: ".wav,.mp3,.flac,.ogg,audio/*",
    extensions: [".wav", ".mp3", ".flac", ".ogg"],
    maxSizeMB: 30,
    models: [
      { id: "speccnn_2d", label: "SpecCNN-2D Log-Mel Classifier (Recommended)" },
      { id: "audioresnet_1d", label: "AudioResNet-1D Spectral Sequence Classifier" },
    ],
  },
};

export const DetectionCenterPage: React.FC = () => {
  const { modalityParam } = useParams<{ modalityParam?: string }>();
  const initialModality: MediaModality =
    modalityParam === "video" || modalityParam === "audio" || modalityParam === "image"
      ? modalityParam
      : "image";

  const [modality, setModality] = useState<MediaModality>(initialModality);
  const [selectedModel, setSelectedModel] = useState<string>(
    MODALITY_CONFIG[initialModality].models[0].id
  );
  const [modelStatus, setModelStatus] = useState<ModalityModelStatus | null>(null);
  const [useDevMock, setUseDevMock] = useState<boolean>(false);
  const [file, setFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [validationError, setValidationError] = useState<string | null>(null);
  const [isAnalyzing, setIsAnalyzing] = useState<boolean>(false);
  const [progressStep, setProgressStep] = useState<string>("");
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const navigate = useNavigate();

  useEffect(() => {
    if (
      modalityParam === "image" ||
      modalityParam === "video" ||
      modalityParam === "audio"
    ) {
      setModality(modalityParam);
      setSelectedModel(MODALITY_CONFIG[modalityParam].models[0].id);
      setFile(null);
      setValidationError(null);
    }
  }, [modalityParam]);

  useEffect(() => {
    apiService
      .getModelsStatus()
      .then((res) => {
        const found = res.models.find((m) => m.modality === modality) || null;
        setModelStatus(found);
        setUseDevMock(res.development_mode_enabled);
      })
      .catch(() => {
        // Ignore in offline unit tests
      });
  }, [modality]);

  const currentConfig = MODALITY_CONFIG[modality];

  const handleModalityChange = (newModality: MediaModality) => {
    setModality(newModality);
    setSelectedModel(MODALITY_CONFIG[newModality].models[0].id);
    setFile(null);
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setPreviewUrl(null);
    setValidationError(null);
    navigate(`/detect/${newModality}`);
  };

  const validateAndSelectFile = (candidate: File) => {
    setValidationError(null);
    const ext = "." + (candidate.name.split(".").pop()?.toLowerCase() || "");
    if (!currentConfig.extensions.includes(ext)) {
      setValidationError(
        `Invalid file extension (${ext}). Allowed for ${modality}: ${currentConfig.extensions.join(", ")}`
      );
      return;
    }
    const maxBytes = currentConfig.maxSizeMB * 1024 * 1024;
    if (candidate.size > maxBytes) {
      setValidationError(
        `File size (${formatBytes(candidate.size)}) exceeds the ${currentConfig.maxSizeMB} MB limit.`
      );
      return;
    }
    if (candidate.size === 0) {
      setValidationError("Selected file is empty (0 bytes).");
      return;
    }

    setFile(candidate);
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setPreviewUrl(URL.createObjectURL(candidate));
  };

  const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      validateAndSelectFile(e.dataTransfer.files[0]);
    }
  };

  const handleLoadQuickSample = async (isFake: boolean) => {
    if (modality === "image") {
      const sample = await createSamplePortraitFile(isFake);
      validateAndSelectFile(sample);
    } else if (modality === "audio") {
      const sample = createSampleWavFile(isFake);
      validateAndSelectFile(sample);
    }
  };

  const handleAnalyze = async () => {
    if (!file) return;
    setIsAnalyzing(true);
    setValidationError(null);
    setProgressStep("Validating binary file signature (magic bytes) & SHA-256 integrity...");

    try {
      const result = await apiService.analyzeMedia(modality, file, {
        model: selectedModel,
        mock: useDevMock,
      });
      navigate(`/results/${result.id}`, { state: { analysis: result } });
    } catch (err) {
      setValidationError(err instanceof Error ? err.message : "Analysis failed");
    } finally {
      setIsAnalyzing(false);
      setProgressStep("");
    }
  };

  return (
    <div className="space-y-8">
      <div>
        <h2 className="text-2xl font-bold text-white tracking-tight">
          Forensic Detection Center
        </h2>
        <p className="text-sm text-slate-400 mt-1">
          Submit images, videos, or voice recordings for neural and signal-level verification
        </p>
      </div>

      {/* Mode Selector Tabs */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        {(["image", "video", "audio"] as MediaModality[]).map((mod) => {
          const active = modality === mod;
          const Icon = mod === "image" ? FileImage : mod === "video" ? FileVideo : FileAudio;
          return (
            <button
              key={mod}
              type="button"
              onClick={() => handleModalityChange(mod)}
              className={`p-4 rounded-xl text-left transition-all border ${
                active
                  ? "bg-gradient-to-br from-cyan-500/20 to-violet-500/10 border-cyan-400/50 shadow-lg shadow-cyan-500/10"
                  : "cyber-card hover:border-slate-700"
              }`}
            >
              <div className="flex items-center justify-between">
                <div className="flex items-center gap-2.5">
                  <Icon className={`w-5 h-5 ${active ? "text-cyan-300" : "text-slate-400"}`} />
                  <span className="font-semibold text-sm text-white capitalize">
                    {mod} Detection
                  </span>
                </div>
                {active && <span className="w-2 h-2 rounded-full bg-cyan-400 animate-pulse" />}
              </div>
              <p className="text-xs text-slate-400 mt-2 line-clamp-2">
                {MODALITY_CONFIG[mod].subtitle}
              </p>
            </button>
          );
        })}
      </div>

      {/* Model Checkpoint Status Banner */}
      {modelStatus && !modelStatus.trained && (
        <div className="p-4 rounded-xl bg-amber-500/10 border border-amber-500/30 flex flex-col sm:flex-row sm:items-center justify-between gap-4 text-xs">
          <div className="flex items-start gap-3">
            <ShieldAlert className="w-5 h-5 text-amber-400 shrink-0 mt-0.5" />
            <div>
              <span className="font-bold text-amber-300 block">
                {modality.toUpperCase()} Model Status: Not Trained Yet ({modelStatus.checkpoint_path})
              </span>
              <span className="text-slate-300">
                Real inference awaits trained weights from Aymane. You can enable{" "}
                <strong>Development Mode (Simulated Inference)</strong> to test the upload &amp; preprocessing workflow now.
              </span>
            </div>
          </div>

          <label className="inline-flex items-center gap-2 px-3.5 py-2 rounded-lg bg-slate-900 border border-amber-500/40 text-amber-200 cursor-pointer shrink-0 font-mono">
            <input
              type="checkbox"
              checked={useDevMock}
              onChange={(e) => setUseDevMock(e.target.checked)}
              className="accent-amber-400"
            />
            Simulate Inference (Dev Mode)
          </label>
        </div>
      )}

      {/* Main Upload & Configuration Card */}
      <div className="cyber-card rounded-2xl p-6 lg:p-8 space-y-6">
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 border-b border-slate-800 pb-5">
          <div>
            <h3 className="text-lg font-bold text-white">{currentConfig.title}</h3>
            <p className="text-xs text-slate-400 mt-0.5">
              Supported formats: {currentConfig.extensions.join(", ")} &bull; Max size: {currentConfig.maxSizeMB} MB
            </p>
          </div>

          <div className="flex items-center gap-3">
            <label htmlFor="model-select" className="text-xs font-mono text-slate-400">
              Model Architecture:
            </label>
            <select
              id="model-select"
              value={selectedModel}
              onChange={(e) => setSelectedModel(e.target.value)}
              className="bg-slate-900 border border-slate-700 rounded-lg px-3 py-2 text-xs text-slate-100 font-mono focus:outline-none focus:border-cyan-400"
            >
              {currentConfig.models.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.label}
                </option>
              ))}
            </select>
          </div>
        </div>

        {(modality === "image" || modality === "audio") && (
          <div className="flex flex-wrap items-center gap-2.5 bg-slate-900/70 p-3.5 rounded-xl border border-slate-800/80">
            <span className="text-xs text-slate-400 flex items-center gap-1.5 mr-2">
              <Sparkles className="w-3.5 h-3.5 text-cyan-400" />
              Test Preprocessing Samples:
            </span>
            <button
              type="button"
              onClick={() => handleLoadQuickSample(false)}
              className="px-3 py-1.5 rounded-lg text-xs font-medium bg-emerald-500/15 hover:bg-emerald-500/25 text-emerald-300 border border-emerald-500/30 transition-all"
            >
              Load Sample {modality === "image" ? "Portrait (PNG)" : "Voice Recording (WAV)"}
            </button>
            <Link
              to="/models-status"
              className="ml-auto text-xs text-cyan-400 hover:underline font-mono"
            >
              Check Model Status &rarr;
            </Link>
          </div>
        )}

        {/* Drag & Drop Zone */}
        <div
          onDragOver={(e) => e.preventDefault()}
          onDrop={handleDrop}
          onClick={() => fileInputRef.current?.click()}
          className="border-2 border-dashed border-slate-700 hover:border-cyan-400/60 rounded-2xl p-8 text-center cursor-pointer transition-all bg-slate-900/40 hover:bg-slate-900/70"
        >
          <input
            ref={fileInputRef}
            type="file"
            accept={currentConfig.accept}
            onChange={(e) => {
              if (e.target.files && e.target.files[0]) {
                validateAndSelectFile(e.target.files[0]);
              }
            }}
            className="hidden"
            data-testid="file-upload-input"
          />
          <div className="w-14 h-14 rounded-2xl bg-cyan-500/10 border border-cyan-500/30 flex items-center justify-center mx-auto mb-4">
            <UploadCloud className="w-7 h-7 text-cyan-400" />
          </div>
          <p className="text-sm font-medium text-slate-200">
            Drag and drop your {modality} file here, or <span className="text-cyan-400 underline">browse disk</span>
          </p>
          <p className="text-xs text-slate-400 mt-1">
            Binary magic-byte signature verification is enforced before processing
          </p>
        </div>

        {/* Validation Error */}
        {validationError && (
          <div
            role="alert"
            className="p-4 rounded-xl bg-red-500/10 border border-red-500/30 text-red-300 text-xs flex items-center gap-2.5"
          >
            <AlertCircle className="w-4 h-4 text-red-400 shrink-0" />
            <span>{validationError}</span>
          </div>
        )}

        {/* Selected File Preview */}
        {file && (
          <div className="p-5 rounded-xl bg-slate-900/90 border border-slate-800 flex flex-col md:flex-row items-center justify-between gap-6">
            <div className="flex items-center gap-4">
              {modality === "image" && previewUrl && (
                <img
                  src={previewUrl}
                  alt="Upload preview"
                  className="w-20 h-20 object-cover rounded-lg border border-slate-700"
                />
              )}
              {modality === "video" && previewUrl && (
                <video
                  src={previewUrl}
                  className="w-28 h-20 object-cover rounded-lg border border-slate-700"
                  muted
                />
              )}
              {modality === "audio" && previewUrl && (
                <audio src={previewUrl} controls className="h-10 max-w-[240px]" />
              )}
              <div>
                <div className="flex items-center gap-2">
                  <CheckCircle2 className="w-4 h-4 text-emerald-400" />
                  <span className="text-sm font-semibold text-white">{file.name}</span>
                </div>
                <p className="text-xs text-slate-400 font-mono mt-1">
                  Size: {formatBytes(file.size)} &bull; Mode: {modality.toUpperCase()} &bull; Model: {selectedModel}
                </p>
              </div>
            </div>

            <button
              type="button"
              disabled={isAnalyzing}
              onClick={handleAnalyze}
              className="w-full md:w-auto px-6 py-3 rounded-xl font-semibold text-sm bg-gradient-to-r from-cyan-500 to-violet-600 hover:from-cyan-400 hover:to-violet-500 text-white shadow-lg shadow-cyan-500/20 flex items-center justify-center gap-2.5 disabled:opacity-50"
            >
              {isAnalyzing ? (
                <>
                  <Loader2 className="w-4 h-4 animate-spin" />
                  Analyzing Media...
                </>
              ) : (
                <>
                  <Shield className="w-4 h-4" />
                  Run Forensic Analysis
                </>
              )}
            </button>
          </div>
        )}

        {isAnalyzing && (
          <div className="p-4 rounded-xl bg-cyan-500/10 border border-cyan-500/30 flex items-center gap-3 text-xs text-cyan-200 font-mono">
            <Loader2 className="w-4 h-4 animate-spin text-cyan-400 shrink-0" />
            <span>{progressStep}</span>
          </div>
        )}
      </div>
    </div>
  );
};
