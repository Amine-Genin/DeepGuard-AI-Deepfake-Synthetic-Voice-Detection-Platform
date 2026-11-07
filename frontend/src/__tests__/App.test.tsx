import React from "react";
import { render, screen, fireEvent, waitFor } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { describe, it, expect, vi, beforeEach } from "vitest";
import { VerdictBadge } from "../components/VerdictBadge";
import { SuspicionGauge } from "../components/SuspicionGauge";
import { DetectionCenterPage } from "../pages/DetectionCenterPage";
import { ModelStatusPage } from "../pages/ModelStatusPage";
import { apiService } from "../services/api";

vi.mock("../services/api", () => ({
  apiService: {
    analyzeMedia: vi.fn(),
    getDashboardStats: vi.fn(),
    getAnalyses: vi.fn(),
    getAnalysisById: vi.fn(),
    deleteAnalysis: vi.fn(),
    getModelsStatus: vi.fn(),
    getModelEvaluation: vi.fn(),
    getSettings: vi.fn(),
    updateSettings: vi.fn(),
  },
}));

describe("DeepGuard AI Frontend Component & Workflow Tests (Without Trained Weights)", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    (apiService.getModelsStatus as ReturnType<typeof vi.fn>).mockResolvedValue({
      operating_mode: "production_real_inference",
      development_mode_enabled: false,
      all_checkpoints_ready: false,
      device_available: "cpu",
      cuda_available: false,
      active_settings: {
        visual_model: "efficientnet_b0",
        audio_model: "speccnn_2d",
        uncertainty_threshold_low: 38,
        uncertainty_threshold_high: 62,
        max_video_frames: 16,
        allow_mock_inference: false,
      },
      models: [
        {
          modality: "image",
          model_name: "DeepGuard-Image-Classifier",
          architecture: "efficientnet_b0",
          trained: false,
          status_label: "Not trained",
          checkpoint_available: false,
          checkpoint_path: "models/image/best_model.pth",
          version: "1.0.0-untrained",
          device: "cpu",
          inference_ready: false,
          message: "Checkpoint not found at models/image/best_model.pth",
        },
        {
          modality: "video",
          model_name: "DeepGuard-Video-Temporal-Classifier",
          architecture: "efficientnet_b0",
          trained: false,
          status_label: "Not trained",
          checkpoint_available: false,
          checkpoint_path: "models/video/best_model.pth",
          version: "1.0.0-untrained",
          device: "cpu",
          inference_ready: false,
          message: "Checkpoint not found at models/video/best_model.pth",
        },
        {
          modality: "audio",
          model_name: "DeepGuard-Audio-Spoof-Classifier",
          architecture: "speccnn_2d",
          trained: false,
          status_label: "Not trained",
          checkpoint_available: false,
          checkpoint_path: "models/audio/best_model.pth",
          version: "1.0.0-untrained",
          device: "cpu",
          inference_ready: false,
          message: "Checkpoint not found at models/audio/best_model.pth",
        },
      ],
    });
  });

  it("renders VerdictBadge with appropriate classification labels", () => {
    const { rerender } = render(<VerdictBadge label="REAL" />);
    expect(screen.getByText("REAL")).toBeInTheDocument();

    rerender(<VerdictBadge label="FAKE" />);
    expect(screen.getByText("FAKE")).toBeInTheDocument();

    rerender(<VerdictBadge label="SYNTHETIC VOICE" />);
    expect(screen.getByText("SYNTHETIC VOICE")).toBeInTheDocument();
  });

  it("renders SuspicionGauge with formatted percentage", () => {
    render(<SuspicionGauge score={84.6} lowThreshold={38} highThreshold={62} />);
    expect(screen.getByText("84.6%")).toBeInTheDocument();
  });

  it("displays 'Not trained' status for Image, Video, and Audio models on ModelStatusPage", async () => {
    render(
      <MemoryRouter>
        <ModelStatusPage />
      </MemoryRouter>
    );

    await waitFor(() => {
      const badges = screen.getAllByText("Not trained");
      expect(badges.length).toBe(3);
      expect(screen.getByText("models/image/best_model.pth")).toBeInTheDocument();
    });
  });

  it("validates uploaded file extensions in DetectionCenterPage and rejects invalid files", async () => {
    render(
      <MemoryRouter>
        <DetectionCenterPage />
      </MemoryRouter>
    );

    const fileInput = screen.getByTestId("file-upload-input") as HTMLInputElement;
    const badFile = new File(["malicious content"], "exploit.exe", {
      type: "application/octet-stream",
    });

    fireEvent.change(fileInput, { target: { files: [badFile] } });

    await waitFor(() => {
      expect(screen.getByRole("alert")).toHaveTextContent(/Invalid file extension/i);
    });
  });

  it("accepts valid image upload and triggers API analysis workflow", async () => {
    (apiService.analyzeMedia as ReturnType<typeof vi.fn>).mockResolvedValueOnce({
      id: "test-analysis-123",
      filename: "face.png",
      media_type: "image",
      mime_type: "image/png",
      file_size_bytes: 2048,
      file_sha256: "abc123sha256",
      prediction_label: "UNCERTAIN",
      suspicion_score: 50.0,
      confidence: 50.0,
      uncertainty_threshold_low: 38.0,
      uncertainty_threshold_high: 62.0,
      model_id: "efficientnet_b0_dev_simulated",
      inference_mode: "development_simulated",
      processing_duration_ms: 22.5,
      created_at: new Date().toISOString(),
      probabilistic_disclaimer: "Probabilistic result",
      details: { is_simulated: true, findings: ["Simulated"] },
    });

    global.URL.createObjectURL = vi.fn(() => "blob:mock-preview-url");
    global.URL.revokeObjectURL = vi.fn();

    render(
      <MemoryRouter>
        <DetectionCenterPage />
      </MemoryRouter>
    );

    const fileInput = screen.getByTestId("file-upload-input") as HTMLInputElement;
    const validPng = new File(["\x89PNG\r\n\x1a\nvalidimage"], "face.png", {
      type: "image/png",
    });

    fireEvent.change(fileInput, { target: { files: [validPng] } });

    await waitFor(() => {
      expect(screen.getByText("face.png")).toBeInTheDocument();
    });

    const analyzeBtn = screen.getByRole("button", { name: /Run Forensic Analysis/i });
    fireEvent.click(analyzeBtn);

    await waitFor(() => {
      expect(apiService.analyzeMedia).toHaveBeenCalledWith(
        "image",
        validPng,
        expect.objectContaining({ model: "efficientnet_b0" })
      );
    });
  });
});
