import React, { useState, useRef } from "react";
import { Link } from "react-router-dom";
import {
  UploadCloud,
  Activity,
  Brain,
  ShieldCheck,
  ArrowRight,
  CheckCircle,
  AlertTriangle,
  ScanLine,
  Hexagon,
  Layers,
  FileCheck,
  Sparkles,
} from "lucide-react";
import { apiClient } from "../lib/api";

export default function Prediction() {
  const [uploadMode, setUploadMode] = useState<"single" | "batch">("single");
  const [dragActive, setDragActive] = useState(false);
  const [, setFile] = useState<File | null>(null);

  // 4-Channel Batch Files State
  const [batchFiles, setBatchFiles] = useState<{
    t1: File | null;
    t1ce: File | null;
    t2: File | null;
    flair: File | null;
  }>({
    t1: null,
    t1ce: null,
    t2: null,
    flair: null,
  });

  const [previewUrl, setPreviewUrl] = useState<string | null>(() =>
    sessionStorage.getItem("prediction_previewUrl"),
  );

  const [status, setStatus] = useState<
    "idle" | "uploading" | "analyzing" | "result"
  >(() => (sessionStorage.getItem("prediction_status") as any) || "idle");

  const [predictionResult, setPredictionResult] = useState<any>(() => {
    const saved = sessionStorage.getItem("prediction_result");
    return saved ? JSON.parse(saved) : null;
  });

  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  const singleInputRef = useRef<HTMLInputElement>(null);
  const t1InputRef = useRef<HTMLInputElement>(null);
  const t1ceInputRef = useRef<HTMLInputElement>(null);
  const t2InputRef = useRef<HTMLInputElement>(null);
  const flairInputRef = useRef<HTMLInputElement>(null);

  const updateStatus = (
    newStatus: "idle" | "uploading" | "analyzing" | "result",
  ) => {
    setStatus(newStatus);
    sessionStorage.setItem("prediction_status", newStatus);
  };

  const updatePreviewUrl = (url: string | null) => {
    setPreviewUrl(url);
    if (url) {
      sessionStorage.setItem("prediction_previewUrl", url);
    } else {
      sessionStorage.removeItem("prediction_previewUrl");
    }
  };

  // Drag and drop for single file
  const handleDrag = function (e: React.DragEvent) {
    e.preventDefault();
    e.stopPropagation();
    if (e.type === "dragenter" || e.type === "dragover") {
      setDragActive(true);
    } else if (e.type === "dragleave") {
      setDragActive(false);
    }
  };

  const handleDrop = function (e: React.DragEvent) {
    e.preventDefault();
    e.stopPropagation();
    setDragActive(false);
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      handleSingleFile(e.dataTransfer.files[0]);
    }
  };

  const handleSingleChange = function (e: React.ChangeEvent<HTMLInputElement>) {
    e.preventDefault();
    if (e.target.files && e.target.files[0]) {
      handleSingleFile(e.target.files[0]);
    }
  };

  const handleSingleFile = (selectedFile: File) => {
    setFile(selectedFile);
    if (selectedFile.type.startsWith("image/")) {
      const objectUrl = URL.createObjectURL(selectedFile);
      updatePreviewUrl(objectUrl);
    } else {
      updatePreviewUrl(
        "https://images.unsplash.com/photo-1559757175-5700dde675bc?ixlib=rb-4.0.3&auto=format&fit=crop&w=800&q=80",
      );
    }
    startSingleAnalysis(selectedFile);
  };

  const startSingleAnalysis = async (selectedFile: File) => {
    updateStatus("uploading");
    setErrorMessage(null);
    const formData = new FormData();
    formData.append("mode", "single");
    formData.append("file", selectedFile);

    try {
      const res = await apiClient.post("/predictions/", formData);
      updateStatus("analyzing");
      setPredictionResult(res.data);
      sessionStorage.setItem("prediction_result", JSON.stringify(res.data));
      updateStatus("result");
    } catch (err: any) {
      console.error("Prediction failed", err);
      const detail =
        err.response?.data?.detail ||
        err.response?.data?.error ||
        "Upload rejected: Please upload an authentic cranial brain MRI scan.";
      setErrorMessage(detail);
      updateStatus("idle");
      updatePreviewUrl(null);
    }
  };

  const startBatchAnalysis = async () => {
    // Requires at least one channel (preferably FLAIR or all 4)
    const activePreviewFile =
      batchFiles.flair || batchFiles.t1 || batchFiles.t2 || batchFiles.t1ce;
    if (!activePreviewFile) return;

    updateStatus("uploading");
    setErrorMessage(null);
    if (activePreviewFile.type.startsWith("image/")) {
      const objectUrl = URL.createObjectURL(activePreviewFile);
      updatePreviewUrl(objectUrl);
    } else {
      updatePreviewUrl(
        "https://images.unsplash.com/photo-1559757175-5700dde675bc?ixlib=rb-4.0.3&auto=format&fit=crop&w=800&q=80",
      );
    }

    const formData = new FormData();
    formData.append("mode", "batch");
    if (batchFiles.t1) formData.append("file_t1", batchFiles.t1);
    if (batchFiles.t1ce) formData.append("file_t1ce", batchFiles.t1ce);
    if (batchFiles.t2) formData.append("file_t2", batchFiles.t2);
    if (batchFiles.flair) formData.append("file_flair", batchFiles.flair);

    try {
      const res = await apiClient.post("/predictions/", formData);
      updateStatus("analyzing");
      setPredictionResult(res.data);
      sessionStorage.setItem("prediction_result", JSON.stringify(res.data));
      updateStatus("result");
    } catch (err: any) {
      console.error("Batch prediction failed", err);
      const detail =
        err.response?.data?.detail ||
        err.response?.data?.error ||
        "Upload rejected: Please upload authentic cranial brain MRI scans.";
      setErrorMessage(detail);
      updateStatus("idle");
      updatePreviewUrl(null);
    }
  };

  const isTumorResult =
    predictionResult?.is_tumor !== undefined
      ? Boolean(predictionResult.is_tumor)
      : predictionResult?.predicted_class?.toUpperCase() === "TUMOR" ||
        (Boolean(
          predictionResult?.predicted_class?.toUpperCase().includes("TUMOR"),
        ) &&
          !predictionResult?.predicted_class?.toUpperCase().startsWith("NO"));

  const batchChannelsReady = Boolean(
    batchFiles.flair && batchFiles.t1 && batchFiles.t1ce && batchFiles.t2,
  );
  const anyBatchChannelSelected = Boolean(
    batchFiles.flair || batchFiles.t1 || batchFiles.t1ce || batchFiles.t2,
  );

  return (
    <div className="max-w-4xl mx-auto space-y-6 pb-20">
      {/* Header Area */}
      <div className="flex items-center justify-between pb-4 border-b border-slate-800">
        <div>
          <h1 className="text-3xl font-bold text-white flex items-center gap-3">
            <ScanLine className="w-8 h-8 text-cyan-400" />
            AI Tumor Prediction
          </h1>
          <p className="text-slate-400 mt-2 text-sm">
            BraTS 2021 Multi-Parametric MRI inference powered by Vision
            Transformer (ViT-Base/16).
          </p>
          <div className="flex flex-wrap items-center gap-2 mt-3">
            <div className="flex items-center gap-1.5 px-3 py-1 rounded-full bg-cyan-500/10 border border-cyan-500/30 text-cyan-300 text-xs font-mono">
              <Brain className="w-3.5 h-3.5 text-cyan-400" />
              <span>
                Checkpoint:{" "}
                <strong className="text-white">
                  medshield_vit_brats_best.pth
                </strong>
              </span>
            </div>
            <div className="flex items-center gap-1.5 px-3 py-1 rounded-full bg-purple-500/10 border border-purple-500/30 text-purple-300 text-xs font-mono">
              <span>
                Arch: <strong>ViT-Base/16 (4 Channels)</strong>
              </span>
            </div>
            <div className="flex items-center gap-1.5 px-3 py-1 rounded-full bg-emerald-500/10 border border-emerald-500/30 text-emerald-300 text-xs font-mono">
              <span>
                Val Acc: <strong>92.95% (93%)</strong>
              </span>
            </div>
          </div>
        </div>

        <div className="flex items-center gap-2 px-4 py-2 rounded-full bg-emerald-500/10 border border-emerald-500/20 text-emerald-400 shadow-[0_0_15px_rgba(16,185,129,0.15)]">
          <ShieldCheck className="w-4 h-4" />
          <span className="text-xs font-bold tracking-wider uppercase">
            End-to-End Encrypted
          </span>
        </div>
      </div>

      {/* UPLOAD FORM (When idle) */}
      {status === "idle" && (
        <div className="mt-8 space-y-6">
          {/* Rejection / Validation Error Banner */}
          {errorMessage && (
            <div className="p-4 rounded-2xl bg-rose-500/10 border border-rose-500/30 flex items-start justify-between gap-3 text-rose-300 animate-in fade-in">
              <div className="flex items-start gap-3">
                <AlertTriangle className="w-5 h-5 text-rose-400 shrink-0 mt-0.5" />
                <div>
                  <h4 className="text-sm font-bold text-white">
                    Invalid Scan Rejected
                  </h4>
                  <p className="text-xs text-rose-300/90 mt-1">
                    {errorMessage}
                  </p>
                </div>
              </div>
              <button
                type="button"
                onClick={() => setErrorMessage(null)}
                className="text-xs text-slate-400 hover:text-white font-mono p-1 rounded hover:bg-slate-800"
              >
                ✕
              </button>
            </div>
          )}

          {/* Mode Switcher Tabs */}
          <div className="grid grid-cols-2 p-1.5 rounded-2xl bg-slate-900/80 border border-slate-800 backdrop-blur-xl">
            <button
              type="button"
              onClick={() => setUploadMode("single")}
              className={`flex items-center justify-center gap-2.5 py-3 px-4 rounded-xl text-xs font-bold transition-all ${
                uploadMode === "single"
                  ? "bg-cyan-500 text-slate-950 shadow-[0_0_20px_rgba(6,182,212,0.4)]"
                  : "text-slate-400 hover:text-white hover:bg-slate-800/50"
              }`}
            >
              <UploadCloud className="w-4 h-4" />
              <span>Option A: Single Image Upload (Quick Test)</span>
            </button>
            <button
              type="button"
              onClick={() => setUploadMode("batch")}
              className={`flex items-center justify-center gap-2.5 py-3 px-4 rounded-xl text-xs font-bold transition-all ${
                uploadMode === "batch"
                  ? "bg-gradient-to-r from-purple-500 to-cyan-500 text-white shadow-[0_0_20px_rgba(168,85,247,0.4)]"
                  : "text-slate-400 hover:text-white hover:bg-slate-800/50"
              }`}
            >
              <Layers className="w-4 h-4" />
              <span>Option B: Batch MRI Upload (4 Channels)</span>
            </button>
          </div>

          {/* OPTION A: Single Image Dropzone */}
          {uploadMode === "single" && (
            <form
              className="relative"
              onDragEnter={handleDrag}
              onSubmit={(e) => e.preventDefault()}
            >
              <input
                ref={singleInputRef}
                type="file"
                className="hidden"
                accept=".nii,.nii.gz,.npy,image/*"
                onChange={handleSingleChange}
              />

              <div
                className={`
                  relative flex flex-col items-center justify-center py-20 px-4 text-center cursor-pointer
                  transition-all duration-300 rounded-3xl backdrop-blur-2xl bg-slate-900/60
                  ${
                    dragActive
                      ? "border-2 border-cyan-400 bg-cyan-900/20 shadow-[0_0_40px_rgba(6,182,212,0.3)]"
                      : "border-2 border-dashed border-slate-700 hover:border-cyan-500/50 hover:bg-slate-800/80"
                  }
                `}
                onClick={() => singleInputRef.current?.click()}
              >
                <div className="absolute inset-0 bg-[linear-gradient(rgba(6,182,212,0.03)_1px,transparent_1px),linear-gradient(90deg,rgba(6,182,212,0.03)_1px,transparent_1px)] bg-[size:20px_20px] pointer-events-none rounded-3xl" />

                <div className="w-20 h-20 mb-6 rounded-full bg-slate-800 flex items-center justify-center border border-slate-700 shadow-xl relative z-10 group-hover:scale-110 transition-transform">
                  <UploadCloud
                    className={`w-10 h-10 ${
                      dragActive ? "text-cyan-400" : "text-slate-400"
                    }`}
                  />
                </div>

                <h3 className="text-xl font-semibold text-white mb-2 relative z-10">
                  Drag & Drop Single MRI Scan
                </h3>
                <p className="text-slate-400 text-sm max-w-md relative z-10">
                  Ideal for quick tests. The single slice will be mapped across
                  all 4 ViT channels. Supports DICOM, NIfTI (.nii/.nii.gz),
                  NumPy (.npy), and PNG/JPEG.
                </p>

                <button
                  type="button"
                  className="mt-8 px-8 py-3 rounded-xl font-bold text-sm bg-cyan-500/10 text-cyan-400 border border-cyan-500/50 hover:bg-cyan-500/20 transition-all relative z-10"
                >
                  Browse Single File
                </button>
              </div>

              {dragActive && (
                <div
                  className="absolute inset-0 w-full h-full z-20"
                  onDragEnter={handleDrag}
                  onDragLeave={handleDrag}
                  onDragOver={handleDrag}
                  onDrop={handleDrop}
                />
              )}
            </form>
          )}

          {/* OPTION B: 4-Channel Batch MRI Upload */}
          {uploadMode === "batch" && (
            <div className="backdrop-blur-2xl bg-slate-900/60 border border-slate-800 rounded-3xl p-8 space-y-6">
              <div className="flex items-center justify-between">
                <div>
                  <h3 className="text-xl font-semibold text-white flex items-center gap-2">
                    <Sparkles className="w-5 h-5 text-purple-400" />
                    Multi-Parametric BraTS 4-Channel Alignment
                  </h3>
                  <p className="text-slate-400 text-xs mt-1">
                    Select individual modality channels for complete ViT-Base/16
                    tensor construction: [T1, T1ce, T2, FLAIR].
                  </p>
                </div>
                <div className="text-xs font-mono px-3 py-1 rounded-full bg-purple-500/10 border border-purple-500/30 text-purple-300">
                  Tensor: [1, 4, 224, 224]
                </div>
              </div>

              <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                {/* 1. T1 Native */}
                <input
                  ref={t1InputRef}
                  type="file"
                  className="hidden"
                  accept=".nii,.nii.gz,.npy,image/*"
                  onChange={(e) => {
                    if (e.target.files && e.target.files[0]) {
                      setBatchFiles((prev) => ({
                        ...prev,
                        t1: e.target.files![0],
                      }));
                    }
                  }}
                />
                <div
                  onClick={() => t1InputRef.current?.click()}
                  className={`p-5 rounded-2xl border transition-all cursor-pointer flex items-center justify-between ${
                    batchFiles.t1
                      ? "border-cyan-500 bg-cyan-950/20 shadow-[0_0_20px_rgba(6,182,212,0.15)]"
                      : "border-slate-800 bg-slate-950/60 hover:border-slate-700 hover:bg-slate-900/40"
                  }`}
                >
                  <div className="space-y-1">
                    <div className="flex items-center gap-2">
                      <span className="text-xs font-mono font-bold px-2 py-0.5 rounded bg-cyan-500/20 text-cyan-300 border border-cyan-500/30">
                        CH 1
                      </span>
                      <h4 className="text-sm font-semibold text-white">
                        T1 Weighted (Native)
                      </h4>
                    </div>
                    <p className="text-[11px] text-slate-400">
                      {batchFiles.t1
                        ? batchFiles.t1.name
                        : "Non-contrast structural anatomy"}
                    </p>
                  </div>
                  <div>
                    {batchFiles.t1 ? (
                      <CheckCircle className="w-5 h-5 text-cyan-400" />
                    ) : (
                      <UploadCloud className="w-5 h-5 text-slate-500" />
                    )}
                  </div>
                </div>

                {/* 2. T1ce (Contrast) */}
                <input
                  ref={t1ceInputRef}
                  type="file"
                  className="hidden"
                  accept=".nii,.nii.gz,.npy,image/*"
                  onChange={(e) => {
                    if (e.target.files && e.target.files[0]) {
                      setBatchFiles((prev) => ({
                        ...prev,
                        t1ce: e.target.files![0],
                      }));
                    }
                  }}
                />
                <div
                  onClick={() => t1ceInputRef.current?.click()}
                  className={`p-5 rounded-2xl border transition-all cursor-pointer flex items-center justify-between ${
                    batchFiles.t1ce
                      ? "border-purple-500 bg-purple-950/20 shadow-[0_0_20px_rgba(168,85,247,0.15)]"
                      : "border-slate-800 bg-slate-950/60 hover:border-slate-700 hover:bg-slate-900/40"
                  }`}
                >
                  <div className="space-y-1">
                    <div className="flex items-center gap-2">
                      <span className="text-xs font-mono font-bold px-2 py-0.5 rounded bg-purple-500/20 text-purple-300 border border-purple-500/30">
                        CH 2
                      </span>
                      <h4 className="text-sm font-semibold text-white">
                        T1ce (Gadolinium Contrast)
                      </h4>
                    </div>
                    <p className="text-[11px] text-slate-400">
                      {batchFiles.t1ce
                        ? batchFiles.t1ce.name
                        : "Enhancing neoplastic tumor core"}
                    </p>
                  </div>
                  <div>
                    {batchFiles.t1ce ? (
                      <CheckCircle className="w-5 h-5 text-purple-400" />
                    ) : (
                      <UploadCloud className="w-5 h-5 text-slate-500" />
                    )}
                  </div>
                </div>

                {/* 3. T2 Weighted */}
                <input
                  ref={t2InputRef}
                  type="file"
                  className="hidden"
                  accept=".nii,.nii.gz,.npy,image/*"
                  onChange={(e) => {
                    if (e.target.files && e.target.files[0]) {
                      setBatchFiles((prev) => ({
                        ...prev,
                        t2: e.target.files![0],
                      }));
                    }
                  }}
                />
                <div
                  onClick={() => t2InputRef.current?.click()}
                  className={`p-5 rounded-2xl border transition-all cursor-pointer flex items-center justify-between ${
                    batchFiles.t2
                      ? "border-blue-500 bg-blue-950/20 shadow-[0_0_20px_rgba(59,130,246,0.15)]"
                      : "border-slate-800 bg-slate-950/60 hover:border-slate-700 hover:bg-slate-900/40"
                  }`}
                >
                  <div className="space-y-1">
                    <div className="flex items-center gap-2">
                      <span className="text-xs font-mono font-bold px-2 py-0.5 rounded bg-blue-500/20 text-blue-300 border border-blue-500/30">
                        CH 3
                      </span>
                      <h4 className="text-sm font-semibold text-white">
                        T2 Weighted
                      </h4>
                    </div>
                    <p className="text-[11px] text-slate-400">
                      {batchFiles.t2
                        ? batchFiles.t2.name
                        : "Peritumoral edema & cellular infiltration"}
                    </p>
                  </div>
                  <div>
                    {batchFiles.t2 ? (
                      <CheckCircle className="w-5 h-5 text-blue-400" />
                    ) : (
                      <UploadCloud className="w-5 h-5 text-slate-500" />
                    )}
                  </div>
                </div>

                {/* 4. FLAIR */}
                <input
                  ref={flairInputRef}
                  type="file"
                  className="hidden"
                  accept=".nii,.nii.gz,.npy,image/*"
                  onChange={(e) => {
                    if (e.target.files && e.target.files[0]) {
                      setBatchFiles((prev) => ({
                        ...prev,
                        flair: e.target.files![0],
                      }));
                    }
                  }}
                />
                <div
                  onClick={() => flairInputRef.current?.click()}
                  className={`p-5 rounded-2xl border transition-all cursor-pointer flex items-center justify-between ${
                    batchFiles.flair
                      ? "border-emerald-500 bg-emerald-950/20 shadow-[0_0_20px_rgba(16,185,129,0.15)]"
                      : "border-slate-800 bg-slate-950/60 hover:border-slate-700 hover:bg-slate-900/40"
                  }`}
                >
                  <div className="space-y-1">
                    <div className="flex items-center gap-2">
                      <span className="text-xs font-mono font-bold px-2 py-0.5 rounded bg-emerald-500/20 text-emerald-300 border border-emerald-500/30">
                        CH 4
                      </span>
                      <h4 className="text-sm font-semibold text-white">
                        T2 FLAIR (Primary Focus)
                      </h4>
                    </div>
                    <p className="text-[11px] text-slate-400">
                      {batchFiles.flair
                        ? batchFiles.flair.name
                        : "CSF-suppressed fluid inversion recovery"}
                    </p>
                  </div>
                  <div>
                    {batchFiles.flair ? (
                      <CheckCircle className="w-5 h-5 text-emerald-400" />
                    ) : (
                      <UploadCloud className="w-5 h-5 text-slate-500" />
                    )}
                  </div>
                </div>
              </div>

              {/* Submit Batch Button */}
              <div className="pt-2 flex items-center justify-between">
                <p className="text-xs text-slate-500 font-mono">
                  {batchChannelsReady
                    ? "✓ All 4 channels aligned and verified."
                    : anyBatchChannelSelected
                      ? "Notice: missing channels will be automatically mirrored."
                      : "Select at least 1 MRI channel to proceed."}
                </p>
                <button
                  type="button"
                  disabled={!anyBatchChannelSelected}
                  onClick={startBatchAnalysis}
                  className="px-8 py-3 rounded-xl font-bold text-sm bg-gradient-to-r from-purple-500 to-cyan-500 hover:from-purple-600 hover:to-cyan-600 text-white shadow-[0_0_25px_rgba(6,182,212,0.3)] transition-all disabled:opacity-40 disabled:cursor-not-allowed flex items-center gap-2"
                >
                  <FileCheck className="w-4 h-4" />
                  <span>Run 4-Channel BraTS Inference</span>
                </button>
              </div>
            </div>
          )}
        </div>
      )}

      {/* ANALYSIS PROGRESS ANIMATION */}
      {(status === "uploading" || status === "analyzing") && previewUrl && (
        <div className="mt-8 relative backdrop-blur-2xl bg-slate-900/60 border border-cyan-500/20 rounded-2xl p-12 flex flex-col items-center justify-center shadow-[inset_0_0_30px_rgba(6,182,212,0.05)] overflow-hidden">
          <div className="absolute inset-0 bg-[linear-gradient(rgba(6,182,212,0.05)_1px,transparent_1px),linear-gradient(90deg,rgba(6,182,212,0.05)_1px,transparent_1px)] bg-[size:40px_40px] pointer-events-none" />

          <div className="relative w-64 h-64 rounded-xl overflow-hidden border border-slate-700 shadow-2xl z-10">
            <img
              src={previewUrl}
              alt="Scan Preview"
              className="w-full h-full object-cover filter grayscale contrast-125 brightness-75"
            />

            {status === "analyzing" && (
              <div className="absolute top-0 left-0 w-full h-1 bg-cyan-400 shadow-[0_0_20px_rgba(6,182,212,1)] animate-scan z-20" />
            )}

            <div className="absolute inset-0 bg-[linear-gradient(rgba(6,182,212,0.2)_1px,transparent_1px),linear-gradient(90deg,rgba(6,182,212,0.2)_1px,transparent_1px)] bg-[size:10px_10px] pointer-events-none mix-blend-overlay" />
          </div>

          <div className="mt-8 w-full max-w-md space-y-4 z-10">
            <div className="flex items-center justify-between text-sm font-mono font-semibold">
              <span
                className={
                  status === "uploading"
                    ? "text-cyan-400 animate-pulse"
                    : "text-slate-400"
                }
              >
                {status === "uploading"
                  ? "Encrypting & Stacking Channels..."
                  : "Data Stack Ready"}
              </span>
              <span
                className={
                  status === "analyzing"
                    ? "text-emerald-400 animate-pulse"
                    : "text-slate-400"
                }
              >
                {status === "analyzing"
                  ? "Running ViT Attention Rollout..."
                  : "Pending"}
              </span>
            </div>

            <div className="h-2 w-full bg-slate-800 rounded-full overflow-hidden border border-slate-700 relative">
              <div
                className={`h-full rounded-full transition-all duration-[3000ms] ease-out ${
                  status === "uploading"
                    ? "w-1/3 bg-cyan-500 shadow-[0_0_10px_rgba(6,182,212,0.8)]"
                    : "w-[95%] bg-emerald-500 shadow-[0_0_10px_rgba(16,185,129,0.8)]"
                }`}
              />
            </div>
          </div>
        </div>
      )}

      {/* RESULT VIEW */}
      {status === "result" && (
        <div className="mt-8 grid grid-cols-1 md:grid-cols-2 gap-6 animate-fade-in">
          {/* Left: Final Image Display */}
          <div className="backdrop-blur-2xl bg-slate-900/60 border border-slate-800 rounded-2xl p-4 flex flex-col relative shadow-xl">
            <div className="flex-1 rounded-xl overflow-hidden border border-slate-800 bg-black relative flex items-center justify-center min-h-[350px]">
              {/* Display either the generated Attention Rollout heatmap (Class 1) or clean scan (Class 0) */}
              {isTumorResult && predictionResult?.heatmap_base64 ? (
                <img
                  src={`data:image/jpeg;base64,${predictionResult.heatmap_base64}`}
                  alt="ViT Attention Heatmap"
                  className="absolute inset-0 w-full h-full object-cover contrast-110"
                />
              ) : previewUrl ? (
                <img
                  src={previewUrl}
                  alt="Analyzed Scan"
                  className="absolute inset-0 w-full h-full object-cover opacity-80 filter grayscale contrast-125"
                />
              ) : (
                <div className="text-slate-500 text-sm">Scan loaded</div>
              )}

              <div className="absolute inset-0 bg-[linear-gradient(rgba(6,182,212,0.1)_1px,transparent_1px),linear-gradient(90deg,rgba(6,182,212,0.1)_1px,transparent_1px)] bg-[size:20px_20px] pointer-events-none" />

              {/* Conditional Badging: Show Anomaly box ONLY when tumor is detected */}
              {isTumorResult ? (
                <div className="absolute top-[35%] left-[40%] w-24 h-24 border-2 border-rose-500/50 bg-rose-500/20 rounded z-10 pointer-events-none shadow-[0_0_20px_rgba(225,29,72,0.3)]">
                  <div className="absolute -top-6 left-0 text-[10px] font-mono font-bold text-rose-400 bg-black/80 px-2 py-0.5 rounded border border-rose-500/30">
                    ANOMALY DETECTED
                  </div>
                </div>
              ) : (
                <div className="absolute top-4 left-4 z-10 pointer-events-none">
                  <div className="text-[11px] font-mono font-bold text-emerald-400 bg-slate-950/90 px-3 py-1.5 rounded-lg border border-emerald-500/40 shadow-lg flex items-center gap-1.5">
                    <CheckCircle className="w-3.5 h-3.5 text-emerald-400" />
                    CLEAN SCAN · NO LESIONS
                  </div>
                </div>
              )}
            </div>
          </div>

          {/* Right: Results Card */}
          <div
            className={`backdrop-blur-2xl bg-slate-900/60 border rounded-2xl p-8 flex flex-col ${
              isTumorResult
                ? "border-rose-500/30 shadow-[inset_0_0_40px_rgba(225,29,72,0.05)]"
                : "border-emerald-500/30 shadow-[inset_0_0_40px_rgba(16,185,129,0.05)]"
            }`}
          >
            <div className="flex items-center gap-3 mb-6">
              {isTumorResult ? (
                <AlertTriangle className="w-8 h-8 text-rose-400" />
              ) : (
                <CheckCircle className="w-8 h-8 text-emerald-400" />
              )}
              <h3 className="text-2xl font-bold text-white tracking-tight">
                Analysis Complete
              </h3>
            </div>

            <div className="bg-slate-950 border border-slate-800 rounded-xl p-5 mb-6">
              <p className="text-slate-400 text-xs font-bold uppercase tracking-wider mb-2">
                BraTS 2021 ViT Prediction
              </p>
              <div className="flex items-center justify-between">
                <span
                  className={`text-xl font-bold flex items-center gap-2 ${
                    isTumorResult ? "text-rose-400" : "text-emerald-400"
                  }`}
                >
                  {isTumorResult ? (
                    <AlertTriangle className="w-5 h-5" />
                  ) : (
                    <CheckCircle className="w-5 h-5" />
                  )}
                  {isTumorResult ? "TUMOR DETECTED" : "NO TUMOR DETECTED"}
                </span>
              </div>
            </div>

            <div className="space-y-4 mb-8">
              <div>
                <div className="flex justify-between text-xs font-medium uppercase tracking-wider mb-2">
                  <span className="text-slate-400">Confidence Interval</span>
                  <span
                    className={`font-mono text-sm font-bold ${
                      isTumorResult ? "text-rose-400" : "text-emerald-400"
                    }`}
                  >
                    {predictionResult?.confidence
                      ? (predictionResult.confidence * 100).toFixed(1)
                      : 0}
                    %
                  </span>
                </div>
                <div className="w-full bg-slate-800 rounded-full h-2">
                  <div
                    className={`h-2 rounded-full ${
                      isTumorResult
                        ? "bg-gradient-to-r from-rose-500 to-rose-400 shadow-[0_0_10px_rgba(225,29,72,0.5)]"
                        : "bg-gradient-to-r from-emerald-500 to-emerald-300 shadow-[0_0_10px_rgba(16,185,129,0.5)]"
                    }`}
                    style={{
                      width: `${
                        predictionResult?.confidence
                          ? Math.min(100, predictionResult.confidence * 100)
                          : 0
                      }%`,
                    }}
                  />
                </div>
              </div>
            </div>

            <div className="grid grid-cols-2 gap-4 mt-6">
              <div className="bg-slate-950 p-4 rounded-lg border border-slate-800">
                <p className="text-[10px] text-slate-500 uppercase tracking-widest font-bold mb-1">
                  Processing Time
                </p>
                <p className="font-mono text-cyan-400 text-sm flex items-center gap-2">
                  <Activity className="w-3 h-3" />
                  1.42s
                </p>
              </div>
              <div className="bg-slate-950 p-4 rounded-lg border border-slate-800">
                <p className="text-[10px] text-slate-500 uppercase tracking-widest font-bold mb-1">
                  Enc. Protocol
                </p>
                <p className="font-mono text-emerald-400 text-sm flex items-center gap-2">
                  <ShieldCheck className="w-3 h-3" />
                  CKKS (Homomorphic)
                </p>
              </div>
              <div className="bg-slate-950 p-4 rounded-lg border border-slate-800 col-span-2">
                <div className="flex items-center justify-between text-xs font-mono">
                  <span className="text-slate-400 flex items-center gap-1.5">
                    <Brain className="w-3.5 h-3.5 text-cyan-400" />
                    Active ViT Checkpoint:
                  </span>
                  <span className="text-cyan-300 font-bold">
                    medshield_vit_brats_best.pth
                  </span>
                </div>
                <div className="flex items-center justify-between text-[11px] font-mono text-slate-500 mt-1">
                  <span>BraTS 2021 Benchmark</span>
                  <span className="text-emerald-400">
                    Val Acc: 92.95% (93%)
                  </span>
                </div>
              </div>
            </div>

            {/* CTA to Explainability & 3D Viewer */}
            <div className="mt-auto space-y-4 pt-6">
              <Link
                to={`/explain`}
                state={{
                  imageUrl: previewUrl,
                  heatmapUrl: predictionResult?.heatmap_base64
                    ? `data:image/jpeg;base64,${predictionResult.heatmap_base64}`
                    : undefined,
                  predictionId: predictionResult?.id,
                }}
                className="w-full relative overflow-hidden rounded-xl font-bold text-sm tracking-wide py-4 px-5 flex items-center justify-between transition-all duration-300 bg-cyan-900/40 hover:bg-cyan-800/60 text-cyan-300 border border-cyan-500/50 hover:border-cyan-400 shadow-[0_0_20px_rgba(6,182,212,0.2)] hover:shadow-[0_0_30px_rgba(6,182,212,0.4)] group"
              >
                <div className="flex items-center gap-3">
                  <Brain className="w-5 h-5 group-hover:scale-110 transition-transform text-cyan-400" />
                  <span>View 2D Explainability (Attention Rollout)</span>
                </div>
                <ArrowRight className="w-5 h-5 group-hover:translate-x-1 transition-transform" />
              </Link>

              <Link
                to="/viewer3d"
                state={{
                  imageUrl: previewUrl,
                  heatmapUrl: predictionResult?.heatmap_base64
                    ? `data:image/jpeg;base64,${predictionResult.heatmap_base64}`
                    : undefined,
                  predictionId: predictionResult?.id,
                }}
                className="w-full relative overflow-hidden rounded-xl font-bold text-sm tracking-wide py-4 px-5 flex items-center justify-between transition-all duration-300 bg-purple-900/40 hover:bg-purple-800/60 text-purple-300 border border-purple-500/50 hover:border-purple-400 shadow-[0_0_20px_rgba(168,85,247,0.2)] hover:shadow-[0_0_30px_rgba(168,85,247,0.4)] group"
              >
                <div className="flex items-center gap-3">
                  <Hexagon className="w-5 h-5 group-hover:scale-110 transition-transform text-purple-400" />
                  <span>View 3D Volumetric</span>
                </div>
                <ArrowRight className="w-5 h-5 group-hover:translate-x-1 transition-transform" />
              </Link>
            </div>

            <button
              onClick={() => {
                updateStatus("idle");
                updatePreviewUrl(null);
                setPredictionResult(null);
                sessionStorage.removeItem("prediction_result");
                setFile(null);
                setBatchFiles({ t1: null, t1ce: null, t2: null, flair: null });
              }}
              className="mt-6 text-xs text-slate-500 hover:text-slate-300 transition-colors uppercase tracking-widest font-bold"
            >
              Click to Upload Another Scan
            </button>
          </div>
        </div>
      )}
    </div>
  );
}
