import React, { useEffect, useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  Cpu,
  FileAudio,
  FileImage,
  FileVideo,
  FolderGit2,
  RefreshCw,
  ShieldAlert,
  Terminal,
  ToggleLeft,
  ToggleRight,
} from "lucide-react";
import { apiService } from "../services/api";
import type { ModelsStatusResponse } from "../types/api";

export const ModelStatusPage: React.FC = () => {
  const [statusData, setStatusData] = useState<ModelsStatusResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [toggling, setToggling] = useState<boolean>(false);

  const loadStatus = async () => {
    setLoading(true);
    try {
      const res = await apiService.getModelsStatus();
      setStatusData(res);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadStatus();
  }, []);

  const handleToggleDevMode = async () => {
    if (!statusData) return;
    setToggling(true);
    try {
      const current = statusData.active_settings;
      await apiService.updateSettings({
        ...current,
        allow_mock_inference: !current.allow_mock_inference,
      });
      await loadStatus();
    } finally {
      setToggling(false);
    }
  };

  const getModalityIcon = (mod: string) => {
    if (mod === "image") return <FileImage className="w-5 h-5 text-cyan-400" />;
    if (mod === "video") return <FileVideo className="w-5 h-5 text-violet-400" />;
    return <FileAudio className="w-5 h-5 text-emerald-400" />;
  };

  return (
    <div className="space-y-8">
      {/* Header */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <h2 className="text-2xl font-bold text-white tracking-tight">
            Model Readiness &amp; Checkpoint Status
          </h2>
          <p className="text-sm text-slate-400 mt-1">
            Live verification of trained PyTorch weights (<code className="text-cyan-300">best_model.pth</code>), device readiness, and operating mode
          </p>
        </div>

        <button
          onClick={loadStatus}
          disabled={loading}
          className="inline-flex items-center gap-2 px-4 py-2 rounded-lg text-xs font-medium bg-slate-800 hover:bg-slate-700 text-slate-200 border border-slate-700"
        >
          <RefreshCw className={`w-3.5 h-3.5 ${loading ? "animate-spin" : ""}`} />
          Re-Check Checkpoints
        </button>
      </div>

      {/* Operating Mode Banner */}
      {statusData && (
        <div
          className={`p-5 rounded-2xl border flex flex-col md:flex-row md:items-center justify-between gap-4 ${
            statusData.development_mode_enabled
              ? "bg-amber-500/10 border-amber-500/30"
              : statusData.all_checkpoints_ready
              ? "bg-emerald-500/10 border-emerald-500/30"
              : "bg-slate-900/90 border-slate-800"
          }`}
        >
          <div className="space-y-1">
            <div className="flex items-center gap-2.5">
              <span
                className={`text-xs font-mono font-bold uppercase px-2.5 py-0.5 rounded-full ${
                  statusData.development_mode_enabled
                    ? "bg-amber-500/20 text-amber-300 border border-amber-500/40"
                    : "bg-cyan-500/20 text-cyan-300 border border-cyan-500/40"
                }`}
              >
                {statusData.development_mode_enabled
                  ? "Development Mode (Simulated Inference Enabled)"
                  : "Production / Real Inference Mode"}
              </span>
              <span className="text-xs font-mono text-slate-400">
                Compute Device: <strong className="text-white uppercase">{statusData.device_available}</strong>
              </span>
            </div>
            <p className="text-xs text-slate-300">
              {statusData.development_mode_enabled
                ? "Uploads run full OpenCV/Librosa preprocessing and return clearly tagged SIMULATED results so you can test the UI before Aymane trains the models."
                : "Strict Production Mode is active. Detection endpoints require trained checkpoints (best_model.pth) and will return HTTP 503 if weights are not yet placed in models/."}
            </p>
          </div>

          <button
            type="button"
            disabled={toggling}
            onClick={handleToggleDevMode}
            className="inline-flex items-center gap-2 px-4 py-2.5 rounded-xl text-xs font-semibold bg-slate-800 hover:bg-slate-700 text-white border border-slate-700 shrink-0"
          >
            {statusData.development_mode_enabled ? (
              <>
                <ToggleRight className="w-4 h-4 text-amber-400" />
                Switch to Production Mode
              </>
            ) : (
              <>
                <ToggleLeft className="w-4 h-4 text-cyan-400" />
                Enable Development Mode (UI Test)
              </>
            )}
          </button>
        </div>
      )}

      {/* Modality Cards */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {statusData?.models.map((m) => (
          <div key={m.modality} className="cyber-card rounded-2xl p-6 space-y-5 flex flex-col justify-between">
            <div className="space-y-4">
              <div className="flex items-center justify-between">
                <div className="flex items-center gap-2.5">
                  {getModalityIcon(m.modality)}
                  <h3 className="text-base font-bold text-white capitalize">
                    {m.modality} Model
                  </h3>
                </div>
                {m.trained ? (
                  <span className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full text-xs font-semibold bg-emerald-500/15 text-emerald-400 border border-emerald-500/30">
                    <CheckCircle2 className="w-3.5 h-3.5" />
                    Trained
                  </span>
                ) : (
                  <span className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full text-xs font-semibold bg-amber-500/15 text-amber-400 border border-amber-500/30">
                    <ShieldAlert className="w-3.5 h-3.5" />
                    Not trained
                  </span>
                )}
              </div>

              <div className="space-y-2.5 text-xs font-mono">
                <div className="flex justify-between py-1.5 border-b border-slate-800/80">
                  <span className="text-slate-400">Architecture</span>
                  <span className="text-cyan-300 font-semibold">{m.architecture}</span>
                </div>
                <div className="flex justify-between py-1.5 border-b border-slate-800/80">
                  <span className="text-slate-400">Checkpoint Available</span>
                  <span className={m.checkpoint_available ? "text-emerald-400 font-bold" : "text-red-400 font-bold"}>
                    {m.checkpoint_available ? "YES" : "NO"}
                  </span>
                </div>
                <div className="flex justify-between py-1.5 border-b border-slate-800/80">
                  <span className="text-slate-400">Model Version</span>
                  <span className="text-slate-200">{m.version}</span>
                </div>
                <div className="flex justify-between py-1.5 border-b border-slate-800/80">
                  <span className="text-slate-400">Device Availability</span>
                  <span className="text-violet-300 uppercase">{m.device}</span>
                </div>
                <div className="flex justify-between py-1.5 border-b border-slate-800/80">
                  <span className="text-slate-400">Inference Readiness</span>
                  <span className={m.inference_ready ? "text-emerald-400 font-bold" : "text-amber-400"}>
                    {m.inference_ready ? "READY (Production)" : "Awaiting Checkpoint"}
                  </span>
                </div>
              </div>

              <div className="p-3 rounded-lg bg-slate-900/90 border border-slate-800 text-xs font-mono">
                <span className="text-slate-400 block text-[10px] uppercase mb-1 flex items-center gap-1">
                  <FolderGit2 className="w-3 h-3 text-cyan-400" /> Expected Checkpoint Path:
                </span>
                <span className="text-slate-200 break-all">{m.checkpoint_path}</span>
              </div>
            </div>

            <div className="mt-4 pt-3 border-t border-slate-800/80 text-xs text-slate-400 flex items-start gap-2">
              {m.trained ? (
                <CheckCircle2 className="w-4 h-4 text-emerald-400 shrink-0 mt-0.5" />
              ) : (
                <AlertTriangle className="w-4 h-4 text-amber-400 shrink-0 mt-0.5" />
              )}
              <span>{m.message}</span>
            </div>
          </div>
        ))}
      </div>

      {/* Handover Instructions Box for Aymane */}
      <div className="cyber-card rounded-2xl p-6 space-y-4">
        <h3 className="text-base font-semibold text-white flex items-center gap-2">
          <Terminal className="w-4 h-4 text-cyan-400" />
          Training &amp; Integration Handover Commands (For Aymane Bensaadoun)
        </h3>
        <p className="text-xs text-slate-400">
          Once Aymane executes the training commands below on his machine and places the resulting{" "}
          <code className="text-cyan-300">best_model.pth</code> files into <code className="text-cyan-300">models/&#123;image,video,audio&#125;/</code>,
          this page will automatically switch to <strong className="text-emerald-400">Trained &amp; Ready</strong> without any code changes.
        </p>
        <pre className="p-4 rounded-xl bg-slate-950 border border-slate-800 text-xs font-mono text-cyan-300 overflow-x-auto">
{`# 1. Prepare datasets
python scripts/prepare_datasets.py --modality all

# 2. Train Image, Video, and Audio models
python ml/image/train.py --config ml/configs/image.yaml
python ml/video/train.py --config ml/configs/video.yaml
python ml/audio/train.py --config ml/configs/audio.yaml

# 3. Evaluate trained checkpoints on held-out test set
python ml/image/evaluate.py --checkpoint models/image/best_model.pth
python ml/video/evaluate.py --checkpoint models/video/best_model.pth
python ml/audio/evaluate.py --checkpoint models/audio/best_model.pth`}
        </pre>
      </div>
    </div>
  );
};

