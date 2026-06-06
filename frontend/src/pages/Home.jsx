// frontend/src/pages/Home.jsx
import { AnimatePresence, motion } from "framer-motion";
import { Sparkles, RotateCcw } from "lucide-react";
import { useCaption } from "../hooks/useCaption";
import ImageDropzone from "../components/ImageDropzone";
import CaptionResult from "../components/CaptionResult";
import Spinner from "../components/Spinner";

export default function Home() {
  const { result, loading, error, preview, predict, reset } = useCaption();

  return (
    <main className="min-h-screen bg-gradient-to-br from-slate-50 via-white to-indigo-50 py-16 px-4">
      <div className="max-w-lg mx-auto space-y-8">

        {/* Header */}
        <div className="text-center space-y-3">
          <div className="inline-flex items-center gap-2 bg-indigo-600 text-white px-4 py-1.5 rounded-full text-sm font-semibold">
            <Sparkles size={14} /> AI-Powered
          </div>
          <h1 className="text-5xl font-extrabold text-slate-900 tracking-tight">
            Caption<span className="text-indigo-600">AI</span>
          </h1>
          <p className="text-slate-500 text-lg">
            Upload any image — get a natural caption with sentiment analysis.
          </p>
        </div>

        {/* Main card */}
        <div className="bg-white rounded-3xl border border-slate-200 shadow-sm p-6 space-y-6">
          <AnimatePresence mode="wait">
            {!result ? (
              <motion.div key="upload" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}>
                <ImageDropzone onFile={predict} disabled={loading} />

                {loading && (
                  <motion.div initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} className="mt-4">
                    {preview && (
                      <img src={preview} alt="preview"
                        className="w-full aspect-video object-cover rounded-xl mb-4 border border-slate-100" />
                    )}
                    <Spinner text="Generating caption…" />
                  </motion.div>
                )}

                {error && (
                  <motion.div initial={{ opacity: 0 }} animate={{ opacity: 1 }}
                    className="mt-4 p-3 rounded-xl bg-rose-50 border border-rose-200 text-rose-600 text-sm text-center">
                    {error}
                  </motion.div>
                )}
              </motion.div>
            ) : (
              <motion.div key="result" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}
                className="space-y-4">
                <CaptionResult result={result} preview={preview} />
                <button
                  onClick={reset}
                  className="w-full flex items-center justify-center gap-2 py-3 rounded-xl
                             border border-slate-200 text-slate-600 hover:bg-slate-50
                             transition-colors text-sm font-medium"
                >
                  <RotateCcw size={14} /> Try another image
                </button>
              </motion.div>
            )}
          </AnimatePresence>
        </div>

        {/* Footer */}
        <p className="text-center text-xs text-slate-400">
          ResNet50 + LSTM · Trained on Flickr8k · BLEU-4 ≥ 0.35
        </p>

      </div>
    </main>
  );
}
