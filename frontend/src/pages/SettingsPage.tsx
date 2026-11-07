import React, { useEffect, useState } from "react";
import { CheckCircle2, Cpu, Save, Server, Shield, Sliders } from "lucide-react";
import { apiService } from "../services/api";
import type { RuntimeSettings } from "../types/api";

export const SettingsPage: React.FC = () => {
  const [config, setConfig] = useState<RuntimeSettings>({
    visual_model: "efficientnet_b0",
    audio_model: "speccnn_2d",
    uncertainty_threshold_low: 38.0,
    uncertainty_threshold_high: 62.0,
    max_video_frames: 16,
    allow_mock_inference: false,
  });
  const [systemInfo, setSystemInfo] = useState<Record<string, unknown>>({});
  const [savedBanner, setSavedBanner] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    apiService.getSettings().then((res) => {
      setConfig(res.config);
      setSystemInfo(res.system_info);
    });
  }, []);

  const handleSave = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    setSavedBanner(false);
    try {
      const res = await apiService.updateSettings(config);
      setConfig(res.config);
      setSavedBanner(true);
      setTimeout(() => setSavedBanner(false), 3000);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to update settings");
    }
  };

  return (
    <div className="space-y-8">
      <div>
        <h2 className="text-2xl font-bold text-white tracking-tight">
          Platform Settings &amp; System Telemetry
        </h2>
        <p className="text-sm text-slate-400 mt-1">
          Configure active neural architectures, probabilistic decision thresholds, and inspect hardware runtime
        </p>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* Configuration Form */}
        <form onSubmit={handleSave} className="cyber-card rounded-2xl p-6 space-y-6 lg:col-span-2">
          <h3 className="text-base font-semibold text-white flex items-center gap-2 border-b border-slate-800 pb-3">
            <Sliders className="w-4 h-4 text-cyan-400" />
            Model &amp; Uncertainty Threshold Configuration
          </h3>

          {savedBanner && (
            <div className="p-3.5 rounded-xl bg-emerald-500/15 border border-emerald-500/30 text-emerald-300 text-xs flex items-center gap-2">
              <CheckCircle2 className="w-4 h-4" />
              Configuration saved and applied to active inference pipelines.
            </div>
          )}

          {error && (
            <div className="p-3.5 rounded-xl bg-red-500/15 border border-red-500/30 text-red-300 text-xs">
              {error}
            </div>
          )}

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-5">
            <div>
              <label className="block text-xs font-medium text-slate-300 mb-2">
                Default Visual Model (Image &amp; Video)
              </label>
              <select
                value={config.visual_model}
                onChange={(e) =>
                  setConfig({ ...config, visual_model: e.target.value as RuntimeSettings["visual_model"] })
                }
                className="w-full bg-slate-900 border border-slate-700 rounded-lg px-3.5 py-2.5 text-xs text-white font-mono"
              >
                <option value="efficientnet_b0">EfficientNet-B0 + Forensic Fusion</option>
                <option value="resnet50">ResNet50 + Forensic Fusion</option>
              </select>
            </div>

            <div>
              <label className="block text-xs font-medium text-slate-300 mb-2">
                Default Audio Model (Synthetic Voice)
              </label>
              <select
                value={config.audio_model}
                onChange={(e) =>
                  setConfig({ ...config, audio_model: e.target.value as RuntimeSettings["audio_model"] })
                }
                className="w-full bg-slate-900 border border-slate-700 rounded-lg px-3.5 py-2.5 text-xs text-white font-mono"
              >
                <option value="speccnn_2d">SpecCNN-2D (Log-Mel Spectrogram)</option>
                <option value="audioresnet_1d">AudioResNet-1D (Temporal ResNet)</option>
              </select>
            </div>

            <div>
              <label className="block text-xs font-medium text-slate-300 mb-2">
                Lower Uncertainty Bound (REAL &le; {config.uncertainty_threshold_low}%)
              </label>
              <input
                type="number"
                min={15}
                max={48}
                step={1}
                value={config.uncertainty_threshold_low}
                onChange={(e) =>
                  setConfig({ ...config, uncertainty_threshold_low: Number(e.target.value) })
                }
                className="w-full bg-slate-900 border border-slate-700 rounded-lg px-3.5 py-2 text-xs text-white font-mono"
              />
            </div>

            <div>
              <label className="block text-xs font-medium text-slate-300 mb-2">
                Upper Uncertainty Bound (FAKE &ge; {config.uncertainty_threshold_high}%)
              </label>
              <input
                type="number"
                min={52}
                max={85}
                step={1}
                value={config.uncertainty_threshold_high}
                onChange={(e) =>
                  setConfig({ ...config, uncertainty_threshold_high: Number(e.target.value) })
                }
                className="w-full bg-slate-900 border border-slate-700 rounded-lg px-3.5 py-2 text-xs text-white font-mono"
              />
            </div>

            <div>
              <label className="block text-xs font-medium text-slate-300 mb-2">
                Max Sampled Video Frames ({config.max_video_frames} frames)
              </label>
              <input
                type="number"
                min={4}
                max={48}
                value={config.max_video_frames}
                onChange={(e) =>
                  setConfig({ ...config, max_video_frames: Number(e.target.value) })
                }
                className="w-full bg-slate-900 border border-slate-700 rounded-lg px-3.5 py-2 text-xs text-white font-mono"
              />
            </div>

            <div className="flex items-center gap-3 pt-6">
              <input
                id="mock-toggle"
                type="checkbox"
                checked={config.allow_mock_inference}
                onChange={(e) => setConfig({ ...config, allow_mock_inference: e.target.checked })}
                className="w-4 h-4 rounded accent-cyan-500"
              />
              <label htmlFor="mock-toggle" className="text-xs text-slate-300">
                Use Mock UI Test Mode (Clearly tagged as <code className="text-amber-300">mock_ui_test</code>)
              </label>
            </div>
          </div>

          <div className="pt-2">
            <button
              type="submit"
              className="inline-flex items-center gap-2 px-5 py-2.5 rounded-xl text-xs font-semibold bg-cyan-500 hover:bg-cyan-400 text-slate-950 transition-all"
            >
              <Save className="w-4 h-4" />
              Save Configuration
            </button>
          </div>
        </form>

        {/* System & Security Info */}
        <div className="cyber-card rounded-2xl p-6 space-y-5">
          <h3 className="text-base font-semibold text-white flex items-center gap-2 border-b border-slate-800 pb-3">
            <Server className="w-4 h-4 text-violet-400" />
            System &amp; Security Posture
          </h3>

          <div className="space-y-3 text-xs font-mono">
            {Object.entries(systemInfo).map(([k, v]) => (
              <div key={k} className="flex items-center justify-between py-1.5 border-b border-slate-800/60">
                <span className="text-slate-400">{k}</span>
                <span className="text-cyan-300 font-semibold">{String(v)}</span>
              </div>
            ))}
          </div>

          <div className="p-3.5 rounded-xl bg-slate-900/90 border border-slate-800 space-y-1.5 text-xs">
            <div className="flex items-center gap-1.5 text-emerald-400 font-semibold">
              <Shield className="w-4 h-4" /> Active Security Controls
            </div>
            <p className="text-slate-400 leading-relaxed">
              &bull; Magic-byte binary header validation<br />
              &bull; Ephemeral UUID storage with auto-purge<br />
              &bull; Path traversal &amp; null-byte sanitization<br />
              &bull; Sliding-window IP rate limiting
            </p>
          </div>
        </div>
      </div>
    </div>
  );
};

