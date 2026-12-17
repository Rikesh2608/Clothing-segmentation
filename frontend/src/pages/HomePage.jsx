import { useEffect, useState } from "react";
import { checkHealth } from "../services/api.js";
import { useAnalyze } from "../hooks/useAnalyze.js";

import ConferenceHeader from "../components/ConferenceHeader.jsx";
import ConferenceHero from "../components/ConferenceHero.jsx";
import DemoWorkspace from "../components/DemoWorkspace.jsx";
import ArchitectureDiagram from "../components/ArchitectureDiagram.jsx";
import EvaluationSection from "../components/EvaluationSection.jsx";
import TaxonomyExplorer from "../components/TaxonomyExplorer.jsx";
import CitationSection from "../components/CitationSection.jsx";

export default function HomePage() {
  const [healthData, setHealthData] = useState(null);
  const {
    status,
    error,
    result,
    selectedCropId,
    setSelectedCropId,
    runAnalysis,
    refreshSimilar,
    reset,
  } = useAnalyze();

  useEffect(() => {
    checkHealth()
      .then((data) => setHealthData(data))
      .catch((err) => console.warn("Health check error:", err));
  }, []);

  return (
    <div className="conf-page-wrapper">
      <ConferenceHeader healthData={healthData} />
      <main className="conf-main-content">
        <ConferenceHero healthData={healthData} />
        <DemoWorkspace
          status={status}
          error={error}
          result={result}
          selectedCropId={selectedCropId}
          setSelectedCropId={setSelectedCropId}
          runAnalysis={runAnalysis}
          refreshSimilar={refreshSimilar}
          reset={reset}
        />
        <ArchitectureDiagram />
        <EvaluationSection />
        <TaxonomyExplorer />
        <CitationSection />
      </main>
    </div>
  );
}
