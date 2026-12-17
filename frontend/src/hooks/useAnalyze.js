import { useCallback, useState } from "react";
import { analyzeImage, retrieveSimilar } from "../services/api.js";
import { DEFAULT_TOP_K } from "../utils/constants.js";

export function useAnalyze() {
  const [status, setStatus] = useState("idle"); // idle | analyzing | done | error
  const [error, setError] = useState(null);
  const [result, setResult] = useState(null); // raw /api/analyze response
  const [selectedCropId, setSelectedCropId] = useState(null);

  const runAnalysis = useCallback(async (file) => {
    setStatus("analyzing");
    setError(null);
    setResult(null);
    setSelectedCropId(null);
    try {
      const data = await analyzeImage(file, { topK: DEFAULT_TOP_K });
      setResult(data);
      setStatus("done");
    } catch (err) {
      setError(err.message || "Analysis failed.");
      setStatus("error");
    }
  }, []);

  const refreshSimilar = useCallback(
    async (cropId, { topK, category } = {}) => {
      if (!result) return;
      try {
        const data = await retrieveSimilar(cropId, { topK, category });
        setResult((prev) => ({
          ...prev,
          detected_clothing: prev.detected_clothing.map((item) =>
            item.crop_id === cropId
              ? { ...item, similar_items: data.results }
              : item
          ),
        }));
      } catch (err) {
        setError(err.message || "Retrieval failed.");
      }
    },
    [result]
  );

  const reset = useCallback(() => {
    setStatus("idle");
    setError(null);
    setResult(null);
    setSelectedCropId(null);
  }, []);

  return {
    status,
    error,
    result,
    selectedCropId,
    setSelectedCropId,
    runAnalysis,
    refreshSimilar,
    reset,
  };
}
