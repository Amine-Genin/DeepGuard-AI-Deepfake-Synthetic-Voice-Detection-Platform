import React, { useEffect, useState } from "react";
import { Link, useLocation, useParams } from "react-router-dom";
import {
  AlertTriangle,
  ArrowLeft,
  Clock,
  Cpu,
  Download,
  Eye,
  FileCheck,
  Fingerprint,
  Info,
  Layers,
} from "lucide-react";
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { apiService } from "../services/api";
import type { AnalysisResponse } from "../types/api";
import { SuspicionGauge } from "../components/SuspicionGauge";
import { VerdictBadge } from "../components/VerdictBadge";
import { formatBytes } from "../utils/cn";

export const AnalysisResultsPage: React.FC = () => {
  const { id } = useParams<{ id: string }>();
  const location = useLocation();
  const initialData = (location.state as { analysis?: AnalysisResponse } | null)?.analysis || null;

  const [analysis, setAnalysis] = useState<AnalysisResponse | null>(initialData);
  const [loading, setLoading] = useState<boolean>(!initialData);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!id) return;
    if (analysis && analysis.id === id) return;

    setLoading(true);
    apiService
      .getAnalysisById(id)
      .then((res) => setAnalysis(res))
      .catch((err) => setError(err instanceof Error ? err.message : "Failed to load analysis"))
      .finally(() => setLoading(false));
  }, [id, analysis]);

  const handleDownloadJsonReport = () => {
    if (!analysis) return;
    const blob = new Blob([JSON.stringify(analysis, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `deepguard_report_${analysis.id.slice(0, 8)}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  if (loading) {
    return (
      <div className="py-20 text-center text-slate-400 font-mono text-sm">
        Loading forensic analysis report...
      </div>
    );
  }

  if (error || !analysis) {
    return (
      <div className="space-y-4">
        <div className="p-4 rounded-xl bg-red-500/10 border border-red-500/30 text-red-300 text-sm">
          {error || "Analysis report not found."}
        </div>
        <Link to="/detect" className="text-xs text-cyan-400 hover:underline inline-flex items-center gap-1">
          <ArrowLeft className="w-3.5 h-3.5" /> Return to Detection Center
        </Link>
      </div>
    );
  }

  const { details } = analysis;

  return (
    <div className="space-y-8">
      {/* Top Action Bar */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <div className="flex items-center gap-2 text-xs text-slate-400 mb-1">
            <Link to="/detect" className="hover:text-cyan-400 inline-flex items-center gap-1">
              <ArrowLeft className="w-3.5 h-3.5" /> Detection Center
            </Link>
            <span>/</span>
            <span className="font-mono text-slate-300">{analysis.id}</span>
          </div>
          <h2 className="text-2xl font-bold text-white tracking-tight">
            Forensic Analysis Report: <span className="text-cyan-300">{analysis.filename}</span>
          </h2>
        </div>

        <button
          onClick={handleDownloadJsonReport}
          className="inline-flex items-center gap-2 px-4 py-2.5 rounded-xl text-xs font-semibold bg-cyan-500/15 hover:bg-cyan-500/25 text-cyan-300 border border-cyan-500/30 transition-all"
        >
          <Download className="w-4 h-4" />
          Download JSON Report
        </button>
      </div>

      {/* Probabilistic Disclaimer Banner */}
      <div className="p-3.5 rounded-xl bg-slate-900/90 border border-slate-800 flex items-center gap-3 text-xs text-slate-300">
        <Info className="w-4 h-4 text-cyan-400 shrink-0" />
        <span>{analysis.probabilistic_disclaimer}</span>
        {(analysis.inference_mode === "development_simulated" || analysis.details.is_simulated) && (
          <span className="ml-auto px-2.5 py-0.5 rounded bg-amber-500/20 text-amber-300 border border-amber-500/40 font-mono text-[10px]">
            SIMULATED (DEV MODE)
          </span>
        )}
      </div>

      {/* Summary Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* Gauge & Verdict Card */}
        <div className="cyber-card rounded-2xl p-6 flex flex-col items-center justify-center text-center">
          <SuspicionGauge
            score={analysis.suspicion_score}
            lowThreshold={analysis.uncertainty_threshold_low}
            highThreshold={analysis.uncertainty_threshold_high}
          />
          <div className="mt-4">
            <VerdictBadge label={analysis.prediction_label} size="lg" />
          </div>
          <div className="mt-3 text-xs text-slate-400 font-mono">
            Model Confidence: <span className="text-white font-semibold">{analysis.confidence.toFixed(1)}%</span>
          </div>
        </div>

        {/* File & Inference Metadata */}
        <div className="cyber-card rounded-2xl p-6 space-y-4 lg:col-span-2">
          <h3 className="text-base font-semibold text-white flex items-center gap-2">
            <Fingerprint className="w-4 h-4 text-cyan-400" />
            Cryptographic &amp; Model Telemetry
          </h3>

          <div className="grid grid-cols-2 sm:grid-cols-3 gap-4 text-xs">
            <div className="p-3 rounded-lg bg-slate-900/80 border border-slate-800">
              <span className="text-slate-400 block">Modality / MIME</span>
              <span className="text-slate-100 font-mono font-semibold mt-1 block uppercase">
                {analysis.media_type} ({analysis.mime_type})
              </span>
            </div>
            <div className="p-3 rounded-lg bg-slate-900/80 border border-slate-800">
              <span className="text-slate-400 block">File Size</span>
              <span className="text-slate-100 font-mono font-semibold mt-1 block">
                {formatBytes(analysis.file_size_bytes)}
              </span>
            </div>
            <div className="p-3 rounded-lg bg-slate-900/80 border border-slate-800">
              <span className="text-slate-400 block">Processing Duration</span>
              <span className="text-cyan-300 font-mono font-semibold mt-1 flex items-center gap-1">
                <Clock className="w-3.5 h-3.5" /> {analysis.processing_duration_ms.toFixed(1)} ms
              </span>
            </div>
            <div className="p-3 rounded-lg bg-slate-900/80 border border-slate-800">
              <span className="text-slate-400 block">Model Identifier</span>
              <span className="text-violet-300 font-mono font-semibold mt-1 flex items-center gap-1">
                <Cpu className="w-3.5 h-3.5" /> {analysis.model_id}
              </span>
            </div>
            <div className="p-3 rounded-lg bg-slate-900/80 border border-slate-800">
              <span className="text-slate-400 block">Inference Mode</span>
              <span className="text-emerald-400 font-mono font-semibold mt-1 block">
                {analysis.inference_mode}
              </span>
            </div>
            <div className="p-3 rounded-lg bg-slate-900/80 border border-slate-800">
              <span className="text-slate-400 block">Timestamp (UTC)</span>
              <span className="text-slate-200 font-mono mt-1 block">
                {new Date(analysis.created_at).toLocaleString()}
              </span>
            </div>
          </div>

          <div className="p-3 rounded-lg bg-slate-900/80 border border-slate-800 text-xs font-mono">
            <span className="text-slate-400 block mb-1">SHA-256 File Integrity Digest:</span>
            <span className="text-cyan-300 break-all">{analysis.file_sha256}</span>
          </div>

          {/* Forensic Findings List */}
          {details.findings && details.findings.length > 0 && (
            <div className="space-y-2 pt-2">
              <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-400 flex items-center gap-1.5">
                <FileCheck className="w-3.5 h-3.5 text-cyan-400" /> Key Forensic Findings
              </h4>
              <ul className="space-y-1.5 text-xs text-slate-200">
                {details.findings.map((f, i) => (
                  <li key={i} className="flex items-start gap-2">
                    <span className="text-cyan-400 font-bold">&bull;</span>
                    <span>{f}</span>
                  </li>
                ))}
              </ul>
            </div>
          )}
        </div>
      </div>

      {/* Modality-Specific Visual Panels */}
      {analysis.media_type === "image" && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          {/* Visual Inspections */}
          <div className="cyber-card rounded-2xl p-6 space-y-4">
            <h3 className="text-base font-semibold text-white flex items-center gap-2">
              <Eye className="w-4 h-4 text-cyan-400" />
              Facial Localization &amp; Error Level Analysis (ELA)
            </h3>
            <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
              {details.analyzed_image_base64 && (
                <div className="space-y-1.5 text-center">
                  <img
                    src={details.analyzed_image_base64}
                    alt="Analyzed frame"
                    className="w-full h-40 object-cover rounded-lg border border-slate-700"
                  />
                  <span className="text-[11px] text-slate-400 block">Analyzed Image &amp; BBox</span>
                </div>
              )}
              {details.detected_face_base64 && (
                <div className="space-y-1.5 text-center">
                  <img
                    src={details.detected_face_base64}
                    alt="Extracted face"
                    className="w-full h-40 object-cover rounded-lg border border-slate-700"
                  />
                  <span className="text-[11px] text-slate-400 block">Extracted Facial Region</span>
                </div>
              )}
              {details.ela_heatmap_base64 && (
                <div className="space-y-1.5 text-center">
                  <img
                    src={details.ela_heatmap_base64}
                    alt="ELA Heatmap"
                    className="w-full h-40 object-cover rounded-lg border border-slate-700"
                  />
                  <span className="text-[11px] text-slate-400 block">ELA Compression Heatmap</span>
                </div>
              )}
            </div>
          </div>

          {/* Forensic Metrics Breakdown */}
          <div className="cyber-card rounded-2xl p-6 space-y-4">
            <h3 className="text-base font-semibold text-white flex items-center gap-2">
              <Layers className="w-4 h-4 text-violet-400" />
              8-D Physical &amp; Frequency Forensic Metrics
            </h3>
            {details.forensic_metrics && (
              <div className="grid grid-cols-2 gap-3 text-xs font-mono">
                {Object.entries(details.forensic_metrics).map(([k, v]) => (
                  <div key={k} className="p-3 rounded-lg bg-slate-900/80 border border-slate-800">
                    <span className="text-slate-400 block text-[11px]">{k}</span>
                    <span className="text-cyan-300 font-bold text-sm">{Number(v).toFixed(4)}</span>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      )}

      {/* VIDEO ANALYSIS VISUAL TIMELINE & FRAME BREAKDOWN */}
      {analysis.media_type === "video" && (
        <div className="space-y-6">
          <div className="cyber-card rounded-2xl p-6 space-y-4">
            <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
              <div>
                <h3 className="text-base font-semibold text-white">
                  Temporal Frame Suspicion Timeline
                </h3>
                <p className="text-xs text-slate-400">
                  Analyzed {details.analyzed_frames_count} frames &bull; Suspicious frames (&ge;{analysis.uncertainty_threshold_high}%):{" "}
                  <span className="text-red-400 font-mono font-bold">
                    {details.suspicious_frames_count}
                  </span>
                </p>
              </div>
            </div>

            {details.frame_predictions && details.frame_predictions.length > 0 && (
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <AreaChart data={details.frame_predictions}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                    <XAxis dataKey="timestamp_formatted" stroke="#94a3b8" fontSize={11} />
                    <YAxis domain={[0, 100]} stroke="#94a3b8" fontSize={11} />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: "#0f172a",
                        borderColor: "#334155",
                        borderRadius: "8px",
                      }}
                    />
                    <ReferenceLine
                      y={analysis.uncertainty_threshold_high}
                      stroke="#EF4444"
                      strokeDasharray="4 4"
                      label={{ value: "Fake Threshold", fill: "#EF4444", fontSize: 10 }}
                    />
                    <Area
                      type="monotone"
                      dataKey="suspicion_score"
                      stroke="#06B6D4"
                      fill="rgba(6, 182, 212, 0.2)"
                      strokeWidth={2}
                    />
                  </AreaChart>
                </ResponsiveContainer>
              </div>
            )}
          </div>

          {/* Suspicious Timestamps & Frame Cards */}
          {details.suspicious_timestamps && details.suspicious_timestamps.length > 0 && (
            <div className="cyber-card rounded-2xl p-6 space-y-4">
              <h3 className="text-base font-semibold text-red-400 flex items-center gap-2">
                <AlertTriangle className="w-4 h-4" />
                Flagged Suspicious Timestamps
              </h3>
              <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3">
                {details.suspicious_timestamps.map((st, i) => (
                  <div
                    key={i}
                    className="p-3.5 rounded-xl bg-red-500/10 border border-red-500/30 text-xs space-y-1"
                  >
                    <div className="flex items-center justify-between font-mono">
                      <span className="text-red-300 font-bold">
                        @{st.timestamp_formatted} (Frame #{st.frame_index})
                      </span>
                      <span className="px-2 py-0.5 rounded bg-red-500/20 text-red-200 font-bold">
                        {st.suspicion_score.toFixed(1)}%
                      </span>
                    </div>
                    <p className="text-slate-300">{st.reason}</p>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      )}

      {/* AUDIO SPECTROGRAM & ACOUSTIC TELEMETRY */}
      {analysis.media_type === "audio" && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          <div className="cyber-card rounded-2xl p-6 space-y-4">
            <h3 className="text-base font-semibold text-white">
              64-Band Log-Mel Spectrogram Visualization
            </h3>
            <p className="text-xs text-slate-400">
              Time-frequency harmonic structure extracted via Librosa (16 kHz standardized mono)
            </p>
            {details.spectrogram_base64 && (
              <img
                src={details.spectrogram_base64}
                alt="Audio Log-Mel Spectrogram"
                className="w-full h-48 object-fill rounded-xl border border-slate-700"
              />
            )}
            {details.spectral_profile && (
              <div className="h-44 pt-2">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={details.spectral_profile}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                    <XAxis dataKey="approx_freq_hz" stroke="#94a3b8" fontSize={10} />
                    <YAxis stroke="#94a3b8" fontSize={10} />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: "#0f172a",
                        borderColor: "#334155",
                        borderRadius: "8px",
                      }}
                    />
                    <Bar dataKey="energy_db_norm" fill="#8B5CF6" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            )}
          </div>

          <div className="cyber-card rounded-2xl p-6 space-y-4">
            <h3 className="text-base font-semibold text-white">
              10-D Acoustic &amp; Prosodic Spoofing Indicators
            </h3>
            {details.acoustic_metrics && (
              <div className="grid grid-cols-2 gap-3 text-xs font-mono">
                {Object.entries(details.acoustic_metrics).map(([k, v]) => (
                  <div key={k} className="p-3 rounded-lg bg-slate-900/80 border border-slate-800">
                    <span className="text-slate-400 block text-[11px]">{k}</span>
                    <span className="text-violet-300 font-bold text-sm">{Number(v).toFixed(4)}</span>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
};

