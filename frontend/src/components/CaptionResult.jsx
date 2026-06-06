// frontend/src/components/CaptionResult.jsx
import { useState } from "react";
import { motion } from "framer-motion";
import { Smile, Meh, Frown, Copy, CheckCheck } from "lucide-react";

const SENTIMENT = {
  positive: { icon: Smile, color: "text-emerald-600", bg: "bg-emerald-50 border-emerald-200" },
  neutral:  { icon: Meh,   color: "text-amber-500",  bg: "bg-amber-50 border-amber-200"   },
  negative: { icon: Frown, color: "text-rose-600",   bg: "bg-rose-50 border-rose-200"     },
};

export default function CaptionResult({ result, preview }) {
  const [copied, setCopied] = useState(false);
  const cfg  = SENTIMENT[result.sentiment] || SENTIMENT.neutral;
  const Icon = cfg.icon;

  const copy = async () => {
    await navigator.clipboard.writeText(result.caption);
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  };

  return (
    <motion.div
      initial={{ opacity: 0, y: 16 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.35 }}
      className="rounded-2xl overflow-hidden border border-slate-200 shadow-md bg-white"
    >
      {preview && (
        <div className="w-full aspect-video bg-slate-100 overflow-hidden">
          <img src={preview} alt="Uploaded" className="w-full h-full object-cover" />
        </div>
      )}

      <div className="p-6 space-y-4">
        {/* Caption text */}
        <div className="flex items-start gap-3">
          <p className="flex-1 text-lg font-medium text-slate-800 leading-relaxed">
            "{result.caption}"
          </p>
          <button
            onClick={copy}
            className="shrink-0 p-2 rounded-lg hover:bg-slate-100 transition-colors text-slate-400"
            title="Copy"
          >
            {copied ? <CheckCheck size={16} className="text-emerald-500" /> : <Copy size={16} />}
          </button>
        </div>

        {/* Sentiment badge */}
        <span className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-full border text-sm font-medium ${cfg.bg} ${cfg.color}`}>
          <Icon size={14} />
          {result.sentiment.charAt(0).toUpperCase() + result.sentiment.slice(1)} sentiment
        </span>
      </div>
    </motion.div>
  );
}
