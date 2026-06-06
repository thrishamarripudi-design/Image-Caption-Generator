// frontend/src/components/Spinner.jsx
export default function Spinner({ text = "Processing…" }) {
  return (
    <div className="flex flex-col items-center gap-3 py-6">
      <div className="w-10 h-10 border-4 border-indigo-200 border-t-indigo-600 rounded-full animate-spin" />
      <p className="text-sm text-indigo-600 font-medium">{text}</p>
    </div>
  );
}
