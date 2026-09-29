import { useState, useEffect } from "react";
import { apiClient } from "../lib/api";
import {
  Stethoscope,
  Activity,
  CheckCircle,
  XCircle,
  SkipForward,
  AlertTriangle,
  Brain,
  List,
} from "lucide-react";

interface QueueItem {
  image_id: string;
  local_image_ref: string;
  uncertainty_score: number;
  model_prediction: string | number;
  image_url?: string;
}

const getQueueItemImageUrl = (item: QueueItem): string => {
  if (item.image_url) {
    if (item.image_url.startsWith("http")) return item.image_url;
    return `${apiClient.defaults.baseURL || ""}${item.image_url}`;
  }
  let cleanRef = item.local_image_ref.replace(/^data\//, "");
  if (!cleanRef.startsWith("uploads/")) {
    cleanRef = `uploads/${cleanRef}`;
  }
  if (cleanRef.endsWith(".npy")) {
    cleanRef = cleanRef.replace(/\.npy$/, "_thumb.png");
  } else if (cleanRef.endsWith(".nii.gz")) {
    cleanRef = cleanRef.replace(/\.nii\.gz$/, "_thumb.png");
  } else if (cleanRef.endsWith(".nii")) {
    cleanRef = cleanRef.replace(/\.nii$/, "_thumb.png");
  }
  return `${apiClient.defaults.baseURL || ""}/static/${cleanRef}`;
};

export default function DoctorQueue() {
  const [queue, setQueue] = useState<QueueItem[]>([]);
  const [activeItem, setActiveItem] = useState<QueueItem | null>(null);
  const [isProcessing, setIsProcessing] = useState(false);
  const [imageError, setImageError] = useState(false);

  useEffect(() => {
    setImageError(false);
  }, [activeItem?.image_id]);

  const fetchQueue = async () => {
    try {
      const res = await apiClient.get("/labelling/queue");
      setQueue(res.data);
      if (res.data.length > 0 && !activeItem) {
        setActiveItem(res.data[0]);
      }
    } catch (err) {
      console.error("Failed to fetch queue", err);
    }
  };

  useEffect(() => {
    fetchQueue();
    const interval = setInterval(fetchQueue, 15000);
    return () => clearInterval(interval);
  }, []);

  const handleAction = async (actionName: string) => {
    if (!activeItem) return;
    setIsProcessing(true);

    try {
      const isTumor =
        activeItem.model_prediction === 1 ||
        activeItem.model_prediction === "1" ||
        String(activeItem.model_prediction).toUpperCase().includes("TUMOR");

      let classLabel = "NO_TUMOR";
      if (actionName === "confirm") {
        classLabel = isTumor ? "TUMOR" : "NO_TUMOR";
      } else if (actionName === "reject") {
        classLabel = isTumor ? "NO_TUMOR" : "TUMOR";
      }

      if (actionName !== "skip") {
        await apiClient.post(`/labelling/${activeItem.image_id}`, {
          class_label: classLabel,
        });
      }

      const newQueue = queue.filter(
        (item) => item.image_id !== activeItem.image_id,
      );
      setQueue(newQueue);
      setActiveItem(newQueue.length > 0 ? newQueue[0] : null);
    } catch (err) {
      console.error("Failed to submit label", err);
    } finally {
      setIsProcessing(false);
    }
  };

  const isTumorHypothesis =
    activeItem &&
    (activeItem.model_prediction === 1 ||
      activeItem.model_prediction === "1" ||
      String(activeItem.model_prediction).toUpperCase().includes("TUMOR"));

  return (
    <div className="max-w-7xl mx-auto space-y-6">
      {/* Header Area */}
      <div className="flex items-center justify-between pb-4 border-b border-slate-800">
        <div>
          <h1 className="text-3xl font-bold text-white flex items-center gap-3">
            <Stethoscope className="w-8 h-8 text-cyan-400" />
            Doctor Labeling Queue - Active Learning
          </h1>
          <p className="text-slate-400 mt-2 text-sm">
            Manual expert review required for uncertain model predictions.
          </p>
        </div>
        <div className="flex items-center gap-2 px-4 py-2 rounded-full bg-cyan-500/10 border border-cyan-500/20 shadow-[0_0_15px_rgba(6,182,212,0.2)]">
          <div className="w-2 h-2 rounded-full bg-cyan-400 animate-pulse" />
          <span className="text-cyan-400 text-sm font-semibold tracking-wide">
            {queue.length} Pending Scans
          </span>
        </div>
      </div>

      {queue.length === 0 ? (
        <div className="flex flex-col items-center justify-center py-20 text-center space-y-4">
          <CheckCircle className="w-16 h-16 text-emerald-500 animate-bounce" />
          <h2 className="text-2xl font-bold text-white">Queue Empty</h2>
          <p className="text-slate-400">
            All uncertain scans have been labeled by experts. The active
            learning pool is up to date.
          </p>
        </div>
      ) : activeItem ? (
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
          {/* Medical Image Viewer (Span 2) */}
          <div className="lg:col-span-2 backdrop-blur-2xl bg-slate-900/60 border border-cyan-500/20 shadow-[inset_0_0_20px_rgba(6,182,212,0.1)] rounded-2xl p-6 flex flex-col relative overflow-hidden group">
            <h3 className="text-lg font-semibold text-white mb-6 flex items-center gap-2 relative z-20">
              <Brain className="w-5 h-5 text-cyan-400" />
              High-Resolution Scan Interface
            </h3>

            <div className="flex-1 w-full relative bg-slate-950 rounded-xl overflow-hidden border border-slate-800 flex items-center justify-center min-h-[420px]">
              {/* Actual Medical Image or Fallback */}
              {!imageError ? (
                <img
                  key={activeItem.image_id}
                  src={getQueueItemImageUrl(activeItem)}
                  alt="Brain MRI Scan"
                  className="absolute inset-0 w-full h-full object-contain filter grayscale contrast-125 z-0"
                  onError={() => setImageError(true)}
                />
              ) : (
                <div className="flex flex-col items-center justify-center text-center p-8 z-10 space-y-3">
                  <div className="w-16 h-16 rounded-full bg-cyan-500/10 border border-cyan-500/30 flex items-center justify-center shadow-[0_0_20px_rgba(6,182,212,0.2)]">
                    <Brain className="w-8 h-8 text-cyan-400 animate-pulse" />
                  </div>
                  <div>
                    <h4 className="text-white font-mono font-semibold text-sm">
                      3D Neuroimaging Volume
                    </h4>
                    <p className="text-slate-400 text-xs mt-1 font-mono">
                      Source: {activeItem.local_image_ref.split("/").pop()}
                    </p>
                  </div>
                  <span className="text-[11px] px-3 py-1 rounded-full bg-cyan-950/80 border border-cyan-500/30 text-cyan-300 font-mono">
                    Direct Slice Rendering Active
                  </span>
                </div>
              )}

              {/* CSS Overlays */}
              {/* Radar Grid */}
              <div className="absolute inset-0 bg-[linear-gradient(rgba(6,182,212,0.08)_1px,transparent_1px),linear-gradient(90deg,rgba(6,182,212,0.08)_1px,transparent_1px)] bg-[size:40px_40px] pointer-events-none z-10" />
              <div className="absolute inset-0 bg-[linear-gradient(rgba(6,182,212,0.03)_1px,transparent_1px),linear-gradient(90deg,rgba(6,182,212,0.03)_1px,transparent_1px)] bg-[size:10px_10px] pointer-events-none z-10" />

              {/* Crosshairs */}
              <div className="absolute top-1/2 left-0 w-full h-[1px] bg-cyan-500/20 pointer-events-none z-10" />
              <div className="absolute top-0 left-1/2 w-[1px] h-full bg-cyan-500/20 pointer-events-none z-10" />
              <div className="absolute top-1/2 left-1/2 -translate-x-1/2 -translate-y-1/2 w-8 h-8 border border-cyan-400/40 rounded-full pointer-events-none z-10" />

              {/* Scanning Line */}
              <div className="absolute top-0 left-0 w-full h-1 bg-cyan-400/80 shadow-[0_0_20px_rgba(6,182,212,1)] animate-scan pointer-events-none z-20" />

              {/* Data Overlays */}
              <div className="absolute top-4 left-4 text-cyan-400 font-mono text-xs z-30 bg-slate-950/80 px-2.5 py-1.5 rounded border border-cyan-500/20">
                <p>ID: {activeItem.image_id.substring(0, 8)}</p>
                <p>PATIENT: PROTECTED</p>
                <p>
                  FORMAT:{" "}
                  {activeItem.local_image_ref.endsWith(".nii")
                    ? "NIfTI (3D)"
                    : activeItem.local_image_ref.endsWith(".npy")
                      ? "NumPy (Tensor)"
                      : "DICOM/PNG"}
                </p>
              </div>
              <div className="absolute bottom-4 right-4 text-emerald-400 font-mono text-xs z-30 bg-slate-950/80 px-2.5 py-1.5 rounded border border-emerald-500/20 text-right">
                <p>ZOOM: 1.0x</p>
                <p>ENHANCEMENT: ON</p>
              </div>

              {/* ROI Box only if Tumor Hypothesis */}
              {isTumorHypothesis && (
                <div className="absolute top-[38%] left-[44%] w-24 h-24 border border-rose-500/50 bg-rose-500/10 rounded pointer-events-none z-20">
                  <div className="absolute -top-5 left-0 text-[10px] font-mono text-rose-400 font-semibold">
                    ROI DETECTED
                  </div>
                </div>
              )}
            </div>
          </div>

          <div className="flex flex-col gap-6">
            {/* AI Uncertainty Metrics */}
            <div className="backdrop-blur-2xl bg-slate-900/60 border border-emerald-500/20 shadow-[inset_0_0_20px_rgba(16,185,129,0.1)] rounded-2xl p-6 relative overflow-hidden">
              <h3 className="text-lg font-semibold text-white mb-6 flex items-center gap-2">
                <Activity className="w-5 h-5 text-emerald-400" />
                Model Uncertainty Metrics
              </h3>

              <div className="space-y-6">
                <div>
                  <p className="text-slate-400 text-xs font-medium uppercase tracking-wider mb-2">
                    Current Hypothesis
                  </p>
                  <div className="bg-slate-950 border border-slate-800 rounded-lg p-4 flex items-center justify-between">
                    <div>
                      <span
                        className={`text-base font-bold ${
                          isTumorHypothesis
                            ? "text-rose-400"
                            : "text-emerald-400"
                        }`}
                      >
                        {isTumorHypothesis
                          ? "Tumor Detected"
                          : "No Tumor (Normal)"}
                      </span>
                      <p className="text-[11px] text-slate-500 font-mono mt-0.5">
                        Predicted Class Index: {isTumorHypothesis ? 1 : 0}
                      </p>
                    </div>
                    {isTumorHypothesis ? (
                      <AlertTriangle className="w-5 h-5 text-rose-400 animate-pulse" />
                    ) : (
                      <CheckCircle className="w-5 h-5 text-emerald-400" />
                    )}
                  </div>
                </div>

                <div>
                  <div className="flex justify-between text-xs font-medium uppercase tracking-wider mb-2">
                    <span className="text-slate-400">Uncertainty Score</span>
                    <span className="text-rose-400 font-bold">
                      {(activeItem.uncertainty_score * 100).toFixed(1)}%
                    </span>
                  </div>
                  <div className="w-full bg-slate-800 rounded-full h-2">
                    <div
                      className="bg-gradient-to-r from-rose-500 to-orange-400 h-2 rounded-full transition-all duration-500"
                      style={{
                        width: `${Math.min(
                          100,
                          activeItem.uncertainty_score * 100,
                        )}%`,
                      }}
                    />
                  </div>
                  <p className="text-[10px] text-slate-500 mt-2 font-mono text-right">
                    Uncertainty Threshold: 80%
                  </p>
                </div>
              </div>

              {/* Labeling Controls */}
              <div className="mt-8 space-y-3 relative">
                {isProcessing && (
                  <div className="absolute inset-0 z-10 flex items-center justify-center bg-slate-900/80 rounded-xl backdrop-blur-sm">
                    <div className="flex flex-col items-center gap-2">
                      <Activity className="w-6 h-6 text-cyan-400 animate-spin" />
                      <span className="text-xs font-mono text-cyan-400">
                        Submitting to Active Learning...
                      </span>
                    </div>
                  </div>
                )}
                <p className="text-slate-400 text-xs font-medium uppercase tracking-wider mb-2">
                  Expert Override Action
                </p>

                <button
                  onClick={() => handleAction("confirm")}
                  disabled={isProcessing}
                  className="w-full relative overflow-hidden rounded-xl font-bold text-sm tracking-wide py-3 px-4 flex items-center justify-center gap-3 transition-all duration-300 bg-emerald-900/40 hover:bg-emerald-800/60 text-emerald-400 border border-emerald-500/50 hover:border-emerald-400 shadow-[0_0_15px_rgba(16,185,129,0.2)] hover:shadow-[0_0_25px_rgba(16,185,129,0.4)] group"
                >
                  <CheckCircle className="w-5 h-5 group-hover:scale-110 transition-transform" />
                  Confirm Hypothesis ({isTumorHypothesis ? "Tumor" : "Normal"})
                </button>

                <button
                  onClick={() => handleAction("reject")}
                  disabled={isProcessing}
                  className="w-full relative overflow-hidden rounded-xl font-bold text-sm tracking-wide py-3 px-4 flex items-center justify-center gap-3 transition-all duration-300 bg-rose-900/40 hover:bg-rose-800/60 text-rose-400 border border-rose-500/50 hover:border-rose-400 shadow-[0_0_15px_rgba(225,29,72,0.2)] hover:shadow-[0_0_25px_rgba(225,29,72,0.4)] group"
                >
                  <XCircle className="w-5 h-5 group-hover:scale-110 transition-transform" />
                  Reject & Relabel as {isTumorHypothesis ? "Normal" : "Tumor"}
                </button>

                <button
                  onClick={() => handleAction("skip")}
                  disabled={isProcessing}
                  className="w-full relative overflow-hidden rounded-xl font-bold text-sm tracking-wide py-3 px-4 flex items-center justify-center gap-3 transition-all duration-300 bg-slate-800 hover:bg-slate-700 text-slate-300 border border-slate-600 hover:border-slate-500 group"
                >
                  <SkipForward className="w-5 h-5 group-hover:translate-x-1 transition-transform" />
                  Skip / Unclear
                </button>
              </div>
            </div>

            {/* Upcoming Queue List */}
            <div className="backdrop-blur-2xl bg-slate-900/60 border border-slate-700/50 shadow-lg rounded-2xl p-6 flex flex-col relative overflow-hidden flex-1">
              <h3 className="text-lg font-semibold text-white mb-4 flex items-center gap-2">
                <List className="w-5 h-5 text-slate-400" />
                Active Queue ({queue.length})
              </h3>
              <div className="flex-1 overflow-y-auto space-y-2 pr-2 scrollbar-thin scrollbar-thumb-slate-700 scrollbar-track-transparent max-h-[300px]">
                {queue.map((item) => (
                  <div
                    key={item.image_id}
                    onClick={() => !isProcessing && setActiveItem(item)}
                    className={`p-2.5 rounded-lg border cursor-pointer transition-all flex items-center justify-between gap-3 ${
                      activeItem.image_id === item.image_id
                        ? "bg-cyan-950/60 border-cyan-500/60 text-cyan-300 shadow-[0_0_10px_rgba(6,182,212,0.15)]"
                        : "bg-slate-950 border-slate-800 text-slate-400 hover:border-slate-700 hover:bg-slate-900"
                    } ${isProcessing ? "opacity-50 cursor-not-allowed" : ""}`}
                  >
                    <div className="flex items-center gap-2.5 min-w-0">
                      <div className="w-8 h-8 rounded bg-slate-900 border border-slate-800 overflow-hidden flex-shrink-0 flex items-center justify-center relative">
                        <img
                          src={getQueueItemImageUrl(item)}
                          alt=""
                          className="w-full h-full object-cover filter contrast-125"
                          onError={(e) => {
                            (e.currentTarget as HTMLElement).style.display =
                              "none";
                          }}
                        />
                        <Brain className="w-3.5 h-3.5 text-cyan-400/50 absolute" />
                      </div>
                      <div className="truncate">
                        <p className="font-mono text-xs font-medium text-slate-200 truncate">
                          {item.image_id.substring(0, 8)}
                        </p>
                        <p className="text-[10px] text-slate-500 truncate">
                          {item.local_image_ref.split("/").pop()}
                        </p>
                      </div>
                    </div>
                    <span className="text-[10px] bg-slate-900 border border-slate-800 px-2 py-0.5 rounded font-mono text-rose-400 flex-shrink-0">
                      {(item.uncertainty_score * 100).toFixed(1)}%
                    </span>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </div>
      ) : null}
    </div>
  );
}
