import React from "react";
import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom";
import { DashboardLayout } from "./layouts/DashboardLayout";
import { DashboardPage } from "./pages/DashboardPage";
import { DetectionCenterPage } from "./pages/DetectionCenterPage";
import { AnalysisResultsPage } from "./pages/AnalysisResultsPage";
import { AnalysisHistoryPage } from "./pages/AnalysisHistoryPage";
import { ModelEvaluationPage } from "./pages/ModelEvaluationPage";
import { ModelStatusPage } from "./pages/ModelStatusPage";
import { SettingsPage } from "./pages/SettingsPage";

export const App: React.FC = () => {
  return (
    <BrowserRouter>
      <Routes>
        <Route path="/" element={<DashboardLayout />}>
          <Route index element={<DashboardPage />} />
          <Route path="detect" element={<DetectionCenterPage />} />
          <Route path="detect/:modalityParam" element={<DetectionCenterPage />} />
          <Route path="results/:id" element={<AnalysisResultsPage />} />
          <Route path="history" element={<AnalysisHistoryPage />} />
          <Route path="evaluation" element={<ModelEvaluationPage />} />
          <Route path="models-status" element={<ModelStatusPage />} />
          <Route path="settings" element={<SettingsPage />} />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Route>
      </Routes>
    </BrowserRouter>
  );
};

export default App;
