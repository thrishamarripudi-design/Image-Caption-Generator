// frontend/src/components/ImageDropzone.jsx
import { useCallback } from "react";
import { useDropzone } from "react-dropzone";
import { UploadCloud } from "lucide-react";

export default function ImageDropzone({ onFile, disabled }) {
  const onDrop = useCallback((files) => files[0] && onFile(files[0]), [onFile]);

  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    onDrop,
    accept: { "image/jpeg": [], "image/png": [], "image/webp": [] },
    maxFiles: 1,
    disabled,
  });

  return (
    <div
      {...getRootProps()}
      className={`
        flex flex-col items-center justify-center gap-4 rounded-2xl
        border-2 border-dashed p-14 cursor-pointer transition-all duration-200
        ${isDragActive
          ? "border-indigo-500 bg-indigo-50 scale-[1.01]"
          : "border-slate-300 bg-slate-50 hover:border-indigo-400 hover:bg-indigo-50/40"}
        ${disabled ? "opacity-50 cursor-not-allowed" : ""}
      `}
    >
      <input {...getInputProps()} />
      <UploadCloud
        size={48}
        className={isDragActive ? "text-indigo-500" : "text-slate-400"}
      />
      <div className="text-center">
        <p className="font-semibold text-slate-700 text-lg">
          {isDragActive ? "Drop it here!" : "Drag & drop an image"}
        </p>
        <p className="text-sm text-slate-400 mt-1">or click to browse — JPEG, PNG, WebP</p>
      </div>
    </div>
  );
}
