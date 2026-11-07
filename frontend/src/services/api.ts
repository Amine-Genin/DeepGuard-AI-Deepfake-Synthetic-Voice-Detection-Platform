import type {
  AnalysisResponse,
  DashboardStatsResponse,
  EvaluationResponse,
  MediaModality,
  PaginatedAnalysesResponse,
  RuntimeSettings,
} from "../types/api";

const API_BASE = import.meta.env.VITE_API_BASE_URL || "/api/v1";

async function handleResponse<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let detail = `HTTP Error ${res.status}`;
    try {
      const errJson = await res.json();
      if (errJson.detail) {
        detail = typeof errJson.detail === "string" ? errJson.detail : JSON.stringify(errJson.detail);
      }
    } catch {
      // fallback
    }
    throw new Error(detail);
  }
  return res.json() as Promise<T>;
}

export const apiService = {
  async analyzeMedia(
    modality: MediaModality,
    file: File,
    options?: { model?: string; mock?: boolean }
  ): Promise<AnalysisResponse> {
    const formData = new FormData();
    formData.append("file", file);

    const params = new URLSearchParams();
    if (options?.model) params.set("model", options.model);
    if (options?.mock) params.set("mock", "true");
    const qs = params.toString() ? `?${params.toString()}` : "";

    const res = await fetch(`${API_BASE}/detection/${modality}${qs}`, {
      method: "POST",
      body: formData,
    });
    return handleResponse<AnalysisResponse>(res);
  },

  async getDashboardStats(): Promise<DashboardStatsResponse> {
    const res = await fetch(`${API_BASE}/dashboard/stats`);
    return handleResponse<DashboardStatsResponse>(res);
  },

  async getAnalyses(params: {
    search?: string;
    media_type?: string;
    prediction_label?: string;
    sort_by?: string;
    sort_order?: "asc" | "desc";
    page?: number;
    page_size?: number;
  }): Promise<PaginatedAnalysesResponse> {
    const qs = new URLSearchParams();
    if (params.search) qs.set("search", params.search);
    if (params.media_type && params.media_type !== "all") qs.set("media_type", params.media_type);
    if (params.prediction_label && params.prediction_label !== "all")
      qs.set("prediction_label", params.prediction_label);
    if (params.sort_by) qs.set("sort_by", params.sort_by);
    if (params.sort_order) qs.set("sort_order", params.sort_order);
    qs.set("page", String(params.page || 1));
    qs.set("page_size", String(params.page_size || 10));

    const res = await fetch(`${API_BASE}/analyses?${qs.toString()}`);
    return handleResponse<PaginatedAnalysesResponse>(res);
  },

  async getAnalysisById(id: string): Promise<AnalysisResponse> {
    const res = await fetch(`${API_BASE}/analyses/${id}`);
    return handleResponse<AnalysisResponse>(res);
  },

  async deleteAnalysis(id: string): Promise<{ status: string; id: string }> {
    const res = await fetch(`${API_BASE}/analyses/${id}`, { method: "DELETE" });
    return handleResponse<{ status: string; id: string }>(res);
  },

  async getModelEvaluation(): Promise<EvaluationResponse> {
    const res = await fetch(`${API_BASE}/models/evaluation`);
    return handleResponse<EvaluationResponse>(res);
  },

  async getModelsRegistry(): Promise<{
    models: Array<{
      model_id: string;
      architecture: string;
      name: string;
      modality: string;
      framework: string;
      checkpoint_available: boolean;
      checkpoint_file: string;
      is_active: boolean;
      description: string;
    }>;
    active_settings: RuntimeSettings;
  }> {
    const res = await fetch(`${API_BASE}/models`);
    return handleResponse(res);
  },

  async getSettings(): Promise<{ config: RuntimeSettings; system_info: Record<string, unknown> }> {
    const res = await fetch(`${API_BASE}/settings`);
    return handleResponse(res);
  },

  async updateSettings(payload: RuntimeSettings): Promise<{ status: string; config: RuntimeSettings }> {
    const res = await fetch(`${API_BASE}/settings`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    return handleResponse(res);
  },
};

