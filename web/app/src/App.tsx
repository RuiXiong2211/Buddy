import { useMemo } from "react";
import { HashRouter, Navigate, Route, Routes, useLocation } from "react-router-dom";
import { ApiContext, createDefaultApi, type VoiceAgentApi } from "./api";
import { TopBar } from "./components/TopBar";
import { ModelsProvider } from "./hooks/useModelsStatus";
import { HomePage } from "./pages/HomePage";
import { LiveSystemDesignPage } from "./pages/LiveSystemDesignPage";
import { LiveToastmastersPage } from "./pages/LiveToastmastersPage";
import { ReviewListPage } from "./pages/ReviewListPage";
import { ReviewSystemDesignPage } from "./pages/ReviewSystemDesignPage";
import { ReviewToastmastersPage } from "./pages/ReviewToastmastersPage";

export function AppRoutes() {
  const isLive = useLocation().pathname.startsWith("/live/");
  return (
    <ModelsProvider>
      {!isLive && <TopBar />}
      <Routes>
        <Route path="/" element={<HomePage />} />
        <Route path="/live/system-design" element={<LiveSystemDesignPage />} />
        <Route path="/live/toastmasters" element={<LiveToastmastersPage />} />
        <Route path="/review" element={<ReviewListPage />} />
        <Route path="/review/system-design" element={<ReviewListPage />} />
        <Route path="/review/toastmasters" element={<ReviewListPage />} />
        <Route path="/system-design" element={<ReviewListPage />} />
        <Route path="/toastmasters" element={<ReviewListPage />} />
        <Route path="/review/system-design/:id" element={<ReviewSystemDesignPage />} />
        <Route path="/review/toastmasters/:id" element={<ReviewToastmastersPage />} />
        <Route path="*" element={<Navigate to="/" replace />} />
      </Routes>
    </ModelsProvider>
  );
}

export function App({ api }: { api?: VoiceAgentApi }) {
  const resolvedApi = useMemo(() => api ?? createDefaultApi(), [api]);
  return (
    <ApiContext.Provider value={resolvedApi}>
      <HashRouter>
        <AppRoutes />
      </HashRouter>
    </ApiContext.Provider>
  );
}
