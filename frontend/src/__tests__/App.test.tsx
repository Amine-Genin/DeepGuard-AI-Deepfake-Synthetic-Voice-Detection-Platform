import React from "react";
import { render, screen, fireEvent, waitFor } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { describe, it, expect, vi, beforeEach } from "vitest";
import { VerdictBadge } from "../components/VerdictBadge";
import { SuspicionGauge } from "../components/SuspicionGauge";
import { DetectionCenterPage } from "../pages/DetectionCenterPage";
import { apiService } from "../services/api";

vi.mock("../services/api", () => ({
  apiService: {
    analyzeMedia: vi.fn(),
    getDashboardStats: vi.fn(),
    getAnalyses: vi.fn(),
    getAnalysisById: vi.fn(),
    deleteAnalysis: vi.fn(),
    getModelEvaluation: vi.fn(),
    getSettings: vi.fn(),
    updateSettings: vi.fn(),
  },
}));

describe("DeepGuard AI Frontend Component & Workflow Tests", () => {
  beforeEach(() => {
    vi.clearAllMocks();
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

  it("validates uploaded file extensions in DetectionCenterPage and shows error on invalid file", async () => {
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
    const mockAnalysisResponse = {
      id: "test-analysis-123",
      filename: "face.png",
      media_type: "image",
      mime_type: "image/png",
      file_size_bytes: 2048,
      file_sha256: "abc123sha256",
      prediction_label: "FAKE",
      suspicion_score: 88.2,
      confidence: 91.4,
      uncertainty_threshold_low: 38.0,
      uncertainty_threshold_high: 62.0,
      model_id: "efficientnet_b0_v1",
      inference_mode: "trained_checkpoint",
      processing_duration_ms: 42.5,
      created_at: new Date().toISOString(),
      probabilistic_disclaimer: "Probabilistic result",
      details: { findings: ["Detected seam"] },
    };

    (apiService.analyzeMedia as ReturnType<typeof vi.fn>).mockResolvedValueOnce(
      mockAnalysisResponse
    );

    // Mock URL.createObjectURL for jsdom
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

