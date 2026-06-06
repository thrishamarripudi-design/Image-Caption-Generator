// frontend/src/hooks/useCaption.js
import { useState, useCallback } from "react";
import { generateCaption } from "../utils/api";

export function useCaption() {
  const [result,  setResult]  = useState(null);
  const [loading, setLoading] = useState(false);
  const [error,   setError]   = useState(null);
  const [preview, setPreview] = useState(null);

  const predict = useCallback(async (file) => {
    setLoading(true); setError(null); setResult(null);
    setPreview(URL.createObjectURL(file));
    try {
      const data = await generateCaption(file);
      setResult(data);
    } catch (e) {
      setError(e?.response?.data?.detail || "Something went wrong. Please try again.");
    } finally {
      setLoading(false);
    }
  }, []);

  const reset = useCallback(() => {
    setResult(null); setError(null); setPreview(null);
  }, []);

  return { result, loading, error, preview, predict, reset };
}
