import React, { useEffect, useState } from "react";
import { Award, BarChart3, CheckCircle, Cpu, Layers } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { apiService } from "../services/api";
import type { EvaluationResponse, ModelEvaluationItem } from "../types/api";

export const ModelEvaluationPage: React.FC = () => {
  const [evalData, setEvalData] = useState<EvaluationResponse | null>(null);
  const [selectedModel, setSelectedModel] = useState<ModelEvaluationItem | null>(null);
  const [loading, setLoading] = useState<boolean>(true);

  useEffect(() => {
    apiService
      .getModelEvaluation()
      .then((res) => {
        setEvalData(res);
        if (res.models && res.models.length > 0) {
          setSelectedModel(res.models[0]);
        }
      })
      .finally(() => setLoading(false));
  }, []);

  if (loading) {
    return (
      <div className="py-20 text-center text-sm text-slate-400 font-mono">
        Loading held-out test set evaluation benchmarks...
      </div>
    );
  }

  const models = evalData?.models || [];
  const comparisonChartData = models.map((m) => ({
    name: m.architecture,
    Accuracy: Number((m.accuracy * 100).toFixed(1)),
    Precision: Number((m.precision * 100).toFixed(1)),
    Recall: Number((m.recall * 100).toFixed(1)),
    "F1-Score": Number((m.f1_score * 100).toFixed(1)),
    "ROC-AUC": Number((m.roc_auc * 100).toFixed(1)),
  }));

  return (
    <div className="space-y-8">
      <div>
        <h2 className="text-2xl font-bold text-white tracking-tight">
          Model Evaluation &amp; Experimental Benchmarks
        </h2>
        <p className="text-sm text-slate-400 mt-1">
          Metrics generated directly from the held-out identity-disjoint test set (zero identity leakage)
        </p>
      </div>

      {/* Model Comparison Bar Chart */}
      <div className="cyber-card rounded-2xl p-6 space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
          <div>
            <h3 className="text-base font-semibold text-white flex items-center gap-2">
              <BarChart3 className="w-4 h-4 text-cyan-400" />
              Cross-Architecture Benchmark Comparison (%)
            </h3>
            <p className="text-xs text-slate-400">
              Visual (EfficientNet-B0 vs ResNet50) &amp; Audio (SpecCNN-2D vs AudioResNet-1D)
            </p>
          </div>
          {evalData?.generated_at && (
            <span className="text-xs font-mono text-slate-400">
              Evaluated: {new Date(evalData.generated_at).toLocaleString()}
            </span>
          )}
        </div>

        <div className="h-72">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={comparisonChartData}>
              <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
              <XAxis dataKey="name" stroke="#94a3b8" fontSize={12} />
              <YAxis domain={[0, 100]} stroke="#94a3b8" fontSize={12} />
              <Tooltip
                contentStyle={{
                  backgroundColor: "#0f172a",
                  borderColor: "#334155",
                  borderRadius: "8px",
                }}
              />
              <Legend />
              <Bar dataKey="Accuracy" fill="#06B6D4" radius={[4, 4, 0, 0]} />
              <Bar dataKey="Precision" fill="#8B5CF6" radius={[4, 4, 0, 0]} />
              <Bar dataKey="Recall" fill="#10B981" radius={[4, 4, 0, 0]} />
              <Bar dataKey="F1-Score" fill="#F59E0B" radius={[4, 4, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Model Selector Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        {models.map((m) => {
          const isSelected = selectedModel?.model_id === m.model_id;
          return (
            <button
              key={m.model_id}
              type="button"
              onClick={() => setSelectedModel(m)}
              className={`p-4 rounded-xl text-left transition-all border ${
                isSelected
                  ? "bg-gradient-to-br from-cyan-500/20 to-violet-500/10 border-cyan-400/50 shadow-lg"
                  : "cyber-card hover:border-slate-700"
              }`}
            >
              <div className="flex items-center justify-between">
                <span className="text-xs font-mono uppercase px-2 py-0.5 rounded bg-slate-800 text-cyan-300">
                  {m.modality}
                </span>
                <Cpu className="w-4 h-4 text-violet-400" />
              </div>
              <h4 className="mt-2.5 text-sm font-bold text-white font-mono">{m.model_id}</h4>
              <div className="mt-3 grid grid-cols-2 gap-2 text-xs font-mono">
                <div>
                  <span className="text-slate-400 block text-[10px]">ACCURACY</span>
                  <span className="text-emerald-400 font-bold">{(m.accuracy * 100).toFixed(1)}%</span>
                </div>
                <div>
                  <span className="text-slate-400 block text-[10px]">F1-SCORE</span>
                  <span className="text-cyan-300 font-bold">{(m.f1_score * 100).toFixed(1)}%</span>
                </div>
              </div>
            </button>
          );
        })}
      </div>

      {/* Detailed View of Selected Model */}
      {selectedModel && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          {/* Confusion Matrix & Detailed Metrics */}
          <div className="cyber-card rounded-2xl p-6 space-y-5">
            <div>
              <h3 className="text-base font-semibold text-white flex items-center gap-2">
                <Award className="w-4 h-4 text-emerald-400" />
                Detailed Metrics &amp; Confusion Matrix ({selectedModel.model_id})
              </h3>
              <p className="text-xs text-slate-400 mt-0.5">{selectedModel.dataset_source}</p>
            </div>

            <div className="grid grid-cols-2 sm:grid-cols-5 gap-3 text-center font-mono text-xs">
              <div className="p-3 rounded-lg bg-slate-900/90 border border-slate-800">
                <span className="text-slate-400 block text-[10px]">ACCURACY</span>
                <span className="text-emerald-400 font-bold text-base">
                  {(selectedModel.accuracy * 100).toFixed(1)}%
                </span>
              </div>
              <div className="p-3 rounded-lg bg-slate-900/90 border border-slate-800">
                <span className="text-slate-400 block text-[10px]">PRECISION</span>
                <span className="text-cyan-300 font-bold text-base">
                  {(selectedModel.precision * 100).toFixed(1)}%
                </span>
              </div>
              <div className="p-3 rounded-lg bg-slate-900/90 border border-slate-800">
                <span className="text-slate-400 block text-[10px]">RECALL</span>
                <span className="text-violet-300 font-bold text-base">
                  {(selectedModel.recall * 100).toFixed(1)}%
                </span>
              </div>
              <div className="p-3 rounded-lg bg-slate-900/90 border border-slate-800">
                <span className="text-slate-400 block text-[10px]">F1-SCORE</span>
                <span className="text-amber-300 font-bold text-base">
                  {(selectedModel.f1_score * 100).toFixed(1)}%
                </span>
              </div>
              <div className="p-3 rounded-lg bg-slate-900/90 border border-slate-800">
                <span className="text-slate-400 block text-[10px]">ROC-AUC</span>
                <span className="text-white font-bold text-base">
                  {selectedModel.roc_auc.toFixed(3)}
                </span>
              </div>
            </div>

            {/* 2x2 Confusion Matrix */}
            <div className="space-y-2">
              <h4 className="text-xs font-mono uppercase text-slate-400">
                Test Set Confusion Matrix (n = {selectedModel.test_samples})
              </h4>
              <div className="grid grid-cols-2 gap-3 text-center font-mono">
                <div className="p-4 rounded-xl bg-emerald-500/10 border border-emerald-500/30">
                  <span className="text-xs text-emerald-300 block">True Negative (Real &rarr; Real)</span>
                  <span className="text-2xl font-bold text-emerald-400 mt-1 block">
                    {selectedModel.confusion_matrix.tn}
                  </span>
                </div>
                <div className="p-4 rounded-xl bg-amber-500/10 border border-amber-500/30">
                  <span className="text-xs text-amber-300 block">False Positive (Real &rarr; Fake)</span>
                  <span className="text-2xl font-bold text-amber-400 mt-1 block">
                    {selectedModel.confusion_matrix.fp}
                  </span>
                </div>
                <div className="p-4 rounded-xl bg-amber-500/10 border border-amber-500/30">
                  <span className="text-xs text-amber-300 block">False Negative (Fake &rarr; Real)</span>
                  <span className="text-2xl font-bold text-amber-400 mt-1 block">
                    {selectedModel.confusion_matrix.fn}
                  </span>
                </div>
                <div className="p-4 rounded-xl bg-cyan-500/10 border border-cyan-500/30">
                  <span className="text-xs text-cyan-300 block">True Positive (Fake &rarr; Fake)</span>
                  <span className="text-2xl font-bold text-cyan-400 mt-1 block">
                    {selectedModel.confusion_matrix.tp}
                  </span>
                </div>
              </div>
            </div>
          </div>

          {/* ROC Curve & Training Convergence */}
          <div className="cyber-card rounded-2xl p-6 space-y-5">
            <h3 className="text-base font-semibold text-white flex items-center gap-2">
              <Layers className="w-4 h-4 text-cyan-400" />
              ROC Curve &amp; Validation Convergence
            </h3>
            <div className="h-56">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={selectedModel.training_summary?.history || []}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                  <XAxis dataKey="epoch" stroke="#94a3b8" fontSize={11} />
                  <YAxis stroke="#94a3b8" fontSize={11} />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: "#0f172a",
                      borderColor: "#334155",
                      borderRadius: "8px",
                    }}
                  />
                  <Legend />
                  <Line type="monotone" dataKey="train_loss" name="Train Loss" stroke="#06B6D4" strokeWidth={2} />
                  <Line type="monotone" dataKey="val_loss" name="Val Loss" stroke="#8B5CF6" strokeWidth={2} />
                  <Line type="monotone" dataKey="val_acc" name="Val Accuracy" stroke="#10B981" strokeWidth={2} />
                </LineChart>
              </ResponsiveContainer>
            </div>
            <div className="p-3.5 rounded-xl bg-slate-900/80 border border-slate-800 flex items-center justify-between text-xs font-mono">
              <span className="flex items-center gap-1.5 text-emerald-400">
                <CheckCircle className="w-4 h-4" /> Checkpoint Verified
              </span>
              <span className="text-slate-400">
                Training Time: {selectedModel.training_summary?.training_duration_sec ?? 0}s
              </span>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};

