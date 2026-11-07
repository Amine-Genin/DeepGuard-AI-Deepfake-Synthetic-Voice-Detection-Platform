import React, { useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";
import {
  ChevronLeft,
  ChevronRight,
  ExternalLink,
  FileAudio,
  FileImage,
  FileVideo,
  Search,
  Trash2,
} from "lucide-react";
import { apiService } from "../services/api";
import type { AnalysisListItem } from "../types/api";
import { VerdictBadge } from "../components/VerdictBadge";
import { formatBytes } from "../utils/cn";

export const AnalysisHistoryPage: React.FC = () => {
  const [items, setItems] = useState<AnalysisListItem[]>([]);
  const [total, setTotal] = useState<number>(0);
  const [page, setPage] = useState<number>(1);
  const [totalPages, setTotalPages] = useState<number>(1);
  const [search, setSearch] = useState<string>("");
  const [mediaType, setMediaType] = useState<string>("all");
  const [verdictFilter, setVerdictFilter] = useState<string>("all");
  const [sortBy, setSortBy] = useState<string>("created_at");
  const [sortOrder, setSortOrder] = useState<"asc" | "desc">("desc");
  const [loading, setLoading] = useState<boolean>(true);
  const navigate = useNavigate();

  const fetchHistory = async () => {
    setLoading(true);
    try {
      const res = await apiService.getAnalyses({
        search: search || undefined,
        media_type: mediaType,
        prediction_label: verdictFilter,
        sort_by: sortBy,
        sort_order: sortOrder,
        page,
        page_size: 10,
      });
      setItems(res.items);
      setTotal(res.total);
      setTotalPages(res.total_pages);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    fetchHistory();
  }, [page, mediaType, verdictFilter, sortBy, sortOrder]);

  const handleSearchSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    setPage(1);
    fetchHistory();
  };

  const handleDelete = async (e: React.MouseEvent, id: string) => {
    e.stopPropagation();
    await apiService.deleteAnalysis(id);
    fetchHistory();
  };

  const modalityIcon = (mod: string) => {
    if (mod === "image") return <FileImage className="w-4 h-4 text-cyan-400" />;
    if (mod === "video") return <FileVideo className="w-4 h-4 text-violet-400" />;
    return <FileAudio className="w-4 h-4 text-emerald-400" />;
  };

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-2xl font-bold text-white tracking-tight">
          Forensic Analysis History &amp; Audit Log
        </h2>
        <p className="text-sm text-slate-400 mt-1">
          Search, filter, inspect, and manage historical media verification records ({total} total records)
        </p>
      </div>

      {/* Filters & Search Bar */}
      <div className="cyber-card rounded-xl p-4 flex flex-col lg:flex-row items-stretch lg:items-center justify-between gap-4">
        <form onSubmit={handleSearchSubmit} className="flex-1 flex items-center gap-2">
          <div className="relative flex-1">
            <Search className="w-4 h-4 text-slate-400 absolute left-3.5 top-1/2 -translate-y-1/2" />
            <input
              type="text"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Search by filename, SHA-256 hash, or model ID..."
              className="w-full bg-slate-900 border border-slate-700 rounded-lg pl-10 pr-4 py-2 text-xs text-slate-100 focus:outline-none focus:border-cyan-400"
            />
          </div>
          <button
            type="submit"
            className="px-4 py-2 rounded-lg text-xs font-semibold bg-cyan-500/20 text-cyan-300 border border-cyan-500/30 hover:bg-cyan-500/30"
          >
            Search
          </button>
        </form>

        <div className="flex flex-wrap items-center gap-2.5 text-xs">
          <select
            value={mediaType}
            onChange={(e) => {
              setMediaType(e.target.value);
              setPage(1);
            }}
            className="bg-slate-900 border border-slate-700 rounded-lg px-3 py-2 text-slate-200"
            aria-label="Filter by media type"
          >
            <option value="all">All Modalities</option>
            <option value="image">Image Only</option>
            <option value="video">Video Only</option>
            <option value="audio">Audio Only</option>
          </select>

          <select
            value={verdictFilter}
            onChange={(e) => {
              setVerdictFilter(e.target.value);
              setPage(1);
            }}
            className="bg-slate-900 border border-slate-700 rounded-lg px-3 py-2 text-slate-200"
            aria-label="Filter by verdict"
          >
            <option value="all">All Verdicts</option>
            <option value="REAL_ANY">Authentic (Real / Real Voice)</option>
            <option value="FAKE_ANY">Manipulated (Fake / Synthetic)</option>
            <option value="UNCERTAIN">Uncertain</option>
          </select>

          <select
            value={`${sortBy}:${sortOrder}`}
            onChange={(e) => {
              const [field, ord] = e.target.value.split(":");
              setSortBy(field);
              setSortOrder(ord as "asc" | "desc");
            }}
            className="bg-slate-900 border border-slate-700 rounded-lg px-3 py-2 text-slate-200 font-mono"
            aria-label="Sort order"
          >
            <option value="created_at:desc">Newest First</option>
            <option value="created_at:asc">Oldest First</option>
            <option value="suspicion_score:desc">Highest Suspicion</option>
            <option value="suspicion_score:asc">Lowest Suspicion</option>
          </select>
        </div>
      </div>

      {/* Table */}
      <div className="cyber-card rounded-xl overflow-hidden">
        {loading ? (
          <div className="py-16 text-center text-sm text-slate-400 font-mono">
            Loading analysis history...
          </div>
        ) : items.length > 0 ? (
          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse text-sm">
              <thead>
                <tr className="border-b border-slate-800 bg-slate-900/60 text-xs uppercase text-slate-400 font-mono">
                  <th className="py-3.5 px-4">Filename</th>
                  <th className="py-3.5 px-4">Modality</th>
                  <th className="py-3.5 px-4">Verdict</th>
                  <th className="py-3.5 px-4">Suspicion</th>
                  <th className="py-3.5 px-4">Confidence</th>
                  <th className="py-3.5 px-4">Model</th>
                  <th className="py-3.5 px-4">Size</th>
                  <th className="py-3.5 px-4">Timestamp</th>
                  <th className="py-3.5 px-4 text-right">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60">
                {items.map((item) => (
                  <tr
                    key={item.id}
                    onClick={() => navigate(`/results/${item.id}`)}
                    className="hover:bg-slate-800/40 transition-colors cursor-pointer"
                  >
                    <td className="py-3.5 px-4 font-medium text-slate-100 flex items-center gap-2.5">
                      {modalityIcon(item.media_type)}
                      <span className="truncate max-w-[200px]">{item.filename}</span>
                    </td>
                    <td className="py-3.5 px-4 uppercase font-mono text-xs text-slate-300">
                      {item.media_type}
                    </td>
                    <td className="py-3.5 px-4">
                      <VerdictBadge label={item.prediction_label} size="sm" />
                    </td>
                    <td className="py-3.5 px-4 font-mono font-semibold text-slate-100">
                      {item.suspicion_score.toFixed(1)}%
                    </td>
                    <td className="py-3.5 px-4 font-mono text-slate-400">
                      {item.confidence.toFixed(1)}%
                    </td>
                    <td className="py-3.5 px-4 font-mono text-xs text-cyan-300">
                      {item.model_id}
                    </td>
                    <td className="py-3.5 px-4 font-mono text-xs text-slate-400">
                      {formatBytes(item.file_size_bytes)}
                    </td>
                    <td className="py-3.5 px-4 font-mono text-xs text-slate-400">
                      {new Date(item.created_at).toLocaleString()}
                    </td>
                    <td className="py-3.5 px-4 text-right">
                      <div className="inline-flex items-center gap-2">
                        <button
                          type="button"
                          onClick={(e) => {
                            e.stopPropagation();
                            navigate(`/results/${item.id}`);
                          }}
                          className="p-1.5 rounded-lg bg-cyan-500/10 hover:bg-cyan-500/20 text-cyan-300"
                          title="Inspect report"
                        >
                          <ExternalLink className="w-3.5 h-3.5" />
                        </button>
                        <button
                          type="button"
                          onClick={(e) => handleDelete(e, item.id)}
                          className="p-1.5 rounded-lg bg-red-500/10 hover:bg-red-500/20 text-red-400"
                          title="Delete entry"
                        >
                          <Trash2 className="w-3.5 h-3.5" />
                        </button>
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <div className="py-16 text-center text-sm text-slate-400">
            No matching analysis records found.
          </div>
        )}

        {/* Pagination Footer */}
        <div className="px-4 py-3 border-t border-slate-800 bg-slate-900/50 flex items-center justify-between text-xs text-slate-400">
          <span>
            Showing page <strong className="text-white">{page}</strong> of{" "}
            <strong className="text-white">{totalPages}</strong> ({total} total)
          </span>
          <div className="flex items-center gap-2">
            <button
              type="button"
              disabled={page <= 1}
              onClick={() => setPage((p) => Math.max(1, p - 1))}
              className="p-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-200 disabled:opacity-40"
            >
              <ChevronLeft className="w-4 h-4" />
            </button>
            <button
              type="button"
              disabled={page >= totalPages}
              onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
              className="p-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-200 disabled:opacity-40"
            >
              <ChevronRight className="w-4 h-4" />
            </button>
          </div>
        </div>
      </div>
    </div>
  );
};

