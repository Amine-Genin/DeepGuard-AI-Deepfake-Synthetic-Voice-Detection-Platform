import React, { useEffect, useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import {
  Activity,
  AlertTriangle,
  ArrowRight,
  CheckCircle2,
  Cpu,
  FileAudio,
  FileImage,
  FileVideo,
  HelpCircle,
  RefreshCw,
  ShieldAlert,
  Sparkles,
} from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { apiService } from "../services/api";
import type { DashboardStatsResponse } from "../types/api";
import { VerdictBadge } from "../components/VerdictBadge";
import { createSamplePortraitFile, createSampleWavFile } from "../utils/sampleGenerator";

export const DashboardPage: React.FC = () => {
  const [stats, setStats] = useState<DashboardStatsResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [seeding, setSeeding] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const navigate = useNavigate();

  const fetchStats = async () => {
    setLoading(true);
    setError(null);
    try {
      const data = await apiService.getDashboardStats();
      setStats(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load dashboard telemetry");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    fetchStats();
  }, []);

  const handleRunSampleSuite = async () => {
    setSeeding(true);
    setError(null);
    try {
      const realImg = await createSamplePortraitFile(false);
      const fakeImg = await createSamplePortraitFile(true);
      const realWav = createSampleWavFile(false);
      const fakeWav = createSampleWavFile(true);

      await apiService.analyzeMedia("image", realImg, { mock: true });
      await apiService.analyzeMedia("image", fakeImg, { mock: true });
      await apiService.analyzeMedia("audio", realWav, { mock: true });
      await apiService.analyzeMedia("audio", fakeWav, { mock: true });
      await fetchStats();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to run sample verification suite");
    } finally {
      setSeeding(false);
    }
  };

  const modalityIcon = (mod: string) => {
    if (mod === "image") return <FileImage className="w-4 h-4 text-cyan-400" />;
    if (mod === "video") return <FileVideo className="w-4 h-4 text-violet-400" />;
    return <FileAudio className="w-4 h-4 text-emerald-400" />;
  };

  return (
    <div className="space-y-8">
      {/* Header */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <h2 className="text-2xl font-bold text-white tracking-tight">
            Cybersecurity Operations Dashboard
          </h2>
          <p className="text-sm text-slate-400 mt-1">
            Real-time telemetry from DeepGuard AI visual and acoustic forensic engines
          </p>
        </div>
        <div className="flex items-center gap-3">
          <button
            onClick={handleRunSampleSuite}
            disabled={seeding}
            className="inline-flex items-center gap-2 px-4 py-2 rounded-lg text-xs font-semibold bg-violet-600/20 hover:bg-violet-600/30 text-violet-300 border border-violet-500/30 transition-all disabled:opacity-50"
          >
            <Sparkles className={`w-4 h-4 ${seeding ? "animate-spin" : ""}`} />
            {seeding ? "Running Live Inference..." : "Run Live Sample Suite"}
          </button>
          <button
            onClick={fetchStats}
            disabled={loading}
            className="inline-flex items-center gap-2 px-3.5 py-2 rounded-lg text-xs font-medium bg-slate-800/80 hover:bg-slate-700/80 text-slate-200 border border-slate-700 transition-all"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${loading ? "animate-spin" : ""}`} />
            Refresh
          </button>
          <Link
            to="/detect"
            className="inline-flex items-center gap-2 px-4 py-2 rounded-lg text-xs font-semibold bg-cyan-500 hover:bg-cyan-400 text-slate-950 shadow-lg shadow-cyan-500/20 transition-all"
          >
            New Scan <ArrowRight className="w-3.5 h-3.5" />
          </Link>
        </div>
      </div>

      {error && (
        <div className="p-4 rounded-xl bg-red-500/10 border border-red-500/30 text-red-300 text-sm flex items-center gap-3">
          <AlertTriangle className="w-5 h-5 shrink-0 text-red-400" />
          <span>{error}</span>
        </div>
      )}

      {/* KPI Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="cyber-card rounded-xl p-5">
          <div className="flex items-center justify-between text-slate-400 text-xs font-medium uppercase tracking-wider">
            <span>Total Analyses</span>
            <Activity className="w-4 h-4 text-cyan-400" />
          </div>
          <div className="mt-3 text-3xl font-bold font-mono text-white">
            {stats ? stats.total_analyses : "—"}
          </div>
          <div className="mt-2 text-xs text-slate-400">
            Avg latency: <span className="text-cyan-300 font-mono">{stats?.average_processing_ms ?? 0} ms</span>
          </div>
        </div>

        <div className="cyber-card rounded-xl p-5">
          <div className="flex items-center justify-between text-slate-400 text-xs font-medium uppercase tracking-wider">
            <span>Authentic Media</span>
            <CheckCircle2 className="w-4 h-4 text-emerald-400" />
          </div>
          <div className="mt-3 text-3xl font-bold font-mono text-emerald-400">
            {stats ? stats.real_media_detected : "—"}
          </div>
          <div className="mt-2 text-xs text-slate-400">
            Verified REAL / REAL VOICE
          </div>
        </div>

        <div className="cyber-card rounded-xl p-5">
          <div className="flex items-center justify-between text-slate-400 text-xs font-medium uppercase tracking-wider">
            <span>Deepfake / Synthetic</span>
            <ShieldAlert className="w-4 h-4 text-red-400" />
          </div>
          <div className="mt-3 text-3xl font-bold font-mono text-red-400">
            {stats ? stats.fake_media_detected : "—"}
          </div>
          <div className="mt-2 text-xs text-slate-400">
            Flagged FAKE / SYNTHETIC VOICE
          </div>
        </div>

        <div className="cyber-card rounded-xl p-5">
          <div className="flex items-center justify-between text-slate-400 text-xs font-medium uppercase tracking-wider">
            <span>Uncertain Verdicts</span>
            <HelpCircle className="w-4 h-4 text-amber-400" />
          </div>
          <div className="mt-3 text-3xl font-bold font-mono text-amber-400">
            {stats ? stats.uncertain_predictions : "—"}
          </div>
          <div className="mt-2 text-xs text-slate-400">
            Avg suspicion: <span className="text-slate-200 font-mono">{stats?.average_suspicion_score ?? 0}%</span>
          </div>
        </div>
      </div>

      {/* Charts Row */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Modality & Verdict Breakdown */}
        <div className="cyber-card rounded-xl p-6">
          <h3 className="text-base font-semibold text-white mb-1">
            Analysis Distribution by Modality &amp; Verdict
          </h3>
          <p className="text-xs text-slate-400 mb-6">
            Computed from actual database records in SQLite
          </p>
          {stats && stats.total_analyses > 0 ? (
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 h-60">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={stats.modality_distribution}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                  <XAxis dataKey="name" stroke="#94a3b8" fontSize={12} />
                  <YAxis stroke="#94a3b8" fontSize={12} allowDecimals={false} />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: "#0f172a",
                      borderColor: "#334155",
                      borderRadius: "8px",
                    }}
                  />
                  <Bar dataKey="count" fill="#06B6D4" radius={[6, 6, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>

              <ResponsiveContainer width="100%" height="100%">
                <PieChart>
                  <Pie
                    data={stats.verdict_distribution.filter((d) => d.count > 0)}
                    dataKey="count"
                    nameKey="name"
                    cx="50%"
                    cy="50%"
                    innerRadius={45}
                    outerRadius={75}
                    paddingAngle={4}
                  >
                    {stats.verdict_distribution
                      .filter((d) => d.count > 0)
                      .map((entry, idx) => (
                        <Cell key={idx} fill={entry.color} />
                      ))}
                  </Pie>
                  <Tooltip
                    contentStyle={{
                      backgroundColor: "#0f172a",
                      borderColor: "#334155",
                      borderRadius: "8px",
                    }}
                  />
                </PieChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <div className="h-60 flex flex-col items-center justify-center text-center border border-dashed border-slate-800 rounded-lg p-6">
              <p className="text-sm text-slate-400">
                No media analyses recorded yet in the database.
              </p>
              <p className="text-xs text-slate-500 mt-1">
                Click &ldquo;Run Live Sample Suite&rdquo; above or upload a file in the Detection Center to populate real telemetry.
              </p>
            </div>
          )}
        </div>

        {/* Trained Model Performance Overview */}
        <div className="cyber-card rounded-xl p-6">
          <div className="flex items-center justify-between mb-1">
            <h3 className="text-base font-semibold text-white flex items-center gap-2">
              <Cpu className="w-4 h-4 text-violet-400" />
              Trained Model Performance Overview
            </h3>
            <Link to="/evaluation" className="text-xs text-cyan-400 hover:underline">
              Full Benchmarks &rarr;
            </Link>
          </div>
          <p className="text-xs text-slate-400 mb-5">
            Held-out test set evaluation across visual and audio architectures
          </p>

          <div className="space-y-3">
            {stats?.model_performance_overview && stats.model_performance_overview.length > 0 ? (
              stats.model_performance_overview.map((m) => (
                <div
                  key={m.model_id}
                  className="p-3.5 rounded-lg bg-slate-900/80 border border-slate-800 flex flex-col sm:flex-row sm:items-center justify-between gap-2"
                >
                  <div>
                    <div className="flex items-center gap-2">
                      <span className="text-sm font-semibold text-slate-100 font-mono">
                        {m.model_id}
                      </span>
                      <span className="text-[10px] uppercase px-2 py-0.5 rounded bg-slate-800 text-cyan-300 font-mono">
                        {m.modality}
                      </span>
                    </div>
                    <p className="text-xs text-slate-400 mt-0.5">
                      Evaluated on {m.test_samples} held-out identity-disjoint test samples
                    </p>
                  </div>
                  <div className="flex items-center gap-4 text-xs font-mono">
                    <div>
                      <span className="text-slate-400 block text-[10px]">ACCURACY</span>
                      <span className="text-emerald-400 font-bold">
                        {(m.accuracy * 100).toFixed(1)}%
                      </span>
                    </div>
                    <div>
                      <span className="text-slate-400 block text-[10px]">F1-SCORE</span>
                      <span className="text-cyan-300 font-bold">
                        {(m.f1_score * 100).toFixed(1)}%
                      </span>
                    </div>
                    <div>
                      <span className="text-slate-400 block text-[10px]">ROC-AUC</span>
                      <span className="text-violet-300 font-bold">
                        {m.roc_auc.toFixed(3)}
                      </span>
                    </div>
                  </div>
                </div>
              ))
            ) : (
              <div className="p-6 rounded-xl bg-slate-900/80 border border-slate-800 text-center space-y-2">
                <p className="text-xs text-slate-300 font-medium">
                  Models are awaiting training &amp; evaluation by Aymane Bensaadoun.
                </p>
                <p className="text-[11px] text-slate-400">
                  No fabricated metrics are displayed. Check{" "}
                  <Link to="/models-status" className="text-cyan-400 underline">
                    Model Status
                  </Link>{" "}
                  for checkpoint readiness.
                </p>
              </div>
            )}
          </div>
        </div>
      </div>

      {/* Recent Analyses Table */}
      <div className="cyber-card rounded-xl p-6">
        <div className="flex items-center justify-between mb-4">
          <div>
            <h3 className="text-base font-semibold text-white">Recent Forensic Analyses</h3>
            <p className="text-xs text-slate-400">Latest media scans processed by the platform</p>
          </div>
          <Link to="/history" className="text-xs text-cyan-400 hover:underline">
            View All History &rarr;
          </Link>
        </div>

        {stats?.recent_analyses && stats.recent_analyses.length > 0 ? (
          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse text-sm">
              <thead>
                <tr className="border-b border-slate-800 text-xs uppercase text-slate-400 font-mono">
                  <th className="py-3 px-3">Media</th>
                  <th className="py-3 px-3">Verdict</th>
                  <th className="py-3 px-3">Suspicion</th>
                  <th className="py-3 px-3">Confidence</th>
                  <th className="py-3 px-3">Model</th>
                  <th className="py-3 px-3">Latency</th>
                  <th className="py-3 px-3 text-right">Action</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60">
                {stats.recent_analyses.map((item) => (
                  <tr
                    key={item.id}
                    className="hover:bg-slate-800/30 transition-colors cursor-pointer"
                    onClick={() => navigate(`/results/${item.id}`)}
                  >
                    <td className="py-3 px-3 flex items-center gap-2.5">
                      {modalityIcon(item.media_type)}
                      <span className="font-medium text-slate-200 truncate max-w-[200px]">
                        {item.filename}
                      </span>
                    </td>
                    <td className="py-3 px-3">
                      <VerdictBadge label={item.prediction_label} size="sm" />
                    </td>
                    <td className="py-3 px-3 font-mono text-slate-200">
                      {item.suspicion_score.toFixed(1)}%
                    </td>
                    <td className="py-3 px-3 font-mono text-slate-400">
                      {item.confidence.toFixed(1)}%
                    </td>
                    <td className="py-3 px-3 font-mono text-xs text-cyan-300">
                      {item.model_id}
                    </td>
                    <td className="py-3 px-3 font-mono text-xs text-slate-400">
                      {item.processing_duration_ms.toFixed(1)} ms
                    </td>
                    <td className="py-3 px-3 text-right">
                      <span className="text-xs text-cyan-400 hover:underline">Inspect &rarr;</span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <div className="py-8 text-center text-sm text-slate-400">
            No recent analyses yet. Submit an image, video, or voice recording in the Detection Center.
          </div>
        )}
      </div>
    </div>
  );
};

