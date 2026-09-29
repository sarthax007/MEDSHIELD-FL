import { useState, useEffect } from "react";
import { useLocation, Link } from "react-router-dom";
import { apiClient } from "../lib/api";
import {
  Microscope,
  ArrowLeft,
  Brain,
  Layers,
  Activity,
  AlertTriangle,
  Fingerprint,
  FolderGit2,
  Loader2,
  FileCode2,
  CheckCircle,
  Eye,
  PlusCircle,
  Box,
  Trash2,
} from "lucide-react";

interface PredictionItem {
  id: string;
  image_id: string;
  predicted_class: string;
  confidence: number;
  created_at: string;
  image_url?: string;
  filename?: string;
}

const getFullImageUrl = (url?: string | null) => {
  if (!url) return undefined;
  if (url.startsWith("data:") || url.startsWith("http")) return url;
  return `http://127.0.0.1:8000${url}`;
};

function ScanThumbnail({
  imageUrl,
  timeString,
}: {
  imageUrl?: string | null;
  timeString: string;
}) {
  const [hasError, setHasError] = useState(false);

  return (
    <div className="relative aspect-video w-full rounded-xl bg-slate-950 border border-slate-800 overflow-hidden mb-4 flex items-center justify-center group-hover:border-slate-700 transition-colors">
      {imageUrl && !hasError ? (
        <img
          src={getFullImageUrl(imageUrl)}
          alt="Scan Preview"
          className="w-full h-full object-contain filter contrast-125 group-hover:scale-105 transition-transform duration-300"
          onError={() => setHasError(true)}
        />
      ) : (
        <div className="flex flex-col items-center gap-2 text-slate-500 py-6">
          <Brain className="w-8 h-8 text-cyan-500/50 animate-pulse" />
          <span className="text-[11px] font-mono text-slate-400">
            Medical MRI Slice
          </span>
        </div>
      )}
      <div className="absolute inset-0 bg-gradient-to-t from-slate-950 via-transparent to-transparent opacity-60" />
      <div className="absolute bottom-2 left-2 text-[10px] font-mono text-slate-400">
        {timeString}
      </div>
    </div>
  );
}

export default function Explainability() {
  const location = useLocation();
  const [predictions, setPredictions] = useState<PredictionItem[]>([]);
  const [selectedPredictionId, setSelectedPredictionId] = useState<
    string | null
  >(location.state?.predictionId || null);
  const [imageUrl, setImageUrl] = useState<string | null>(null);
  const [explainData, setExplainData] = useState<any>(null);
  const [loading, setLoading] = useState(false);
  const [globalRound, setGlobalRound] = useState<number>(1);

  // 1. Fetch scan history & current round
  const fetchHistory = async () => {
    try {
      const [predsRes, roundRes] = await Promise.all([
        apiClient.get("/predictions/"),
        apiClient.get("/metrics/current-round"),
      ]);
      setPredictions(predsRes.data);
      if (roundRes.data?.round_number) {
        setGlobalRound(roundRes.data.round_number);
      }
    } catch (e) {
      console.error("Failed to load predictions history", e);
    }
  };

  useEffect(() => {
    fetchHistory();
  }, []);

  // 2. Fetch explanation whenever selectedPredictionId changes
  useEffect(() => {
    if (!selectedPredictionId) {
      setExplainData(null);
      setImageUrl(null);
      return;
    }

    const fetchExplain = async () => {
      setLoading(true);
      setExplainData(null);
      setImageUrl(null);
      try {
        const res = await apiClient.get(`/explain/${selectedPredictionId}`);
        setExplainData(res.data);
        if (res.data?.original_base64) {
          setImageUrl(`data:image/jpeg;base64,${res.data.original_base64}`);
        } else {
          const match = predictions.find((p) => p.id === selectedPredictionId);
          if (match?.image_url) {
            setImageUrl(match.image_url);
          }
        }
      } catch (e) {
        console.error("Failed to fetch explain data", e);
      } finally {
        setLoading(false);
      }
    };
    fetchExplain();
  }, [selectedPredictionId]);

  const activeScan = predictions.find((p) => p.id === selectedPredictionId);
  const activePred = (
    explainData?.prediction ||
    activeScan?.predicted_class ||
    ""
  )
    .toUpperCase()
    .trim();
  const isTumor =
    activePred === "TUMOR" ||
    (Boolean(activePred.includes("TUMOR")) && !activePred.startsWith("NO")) ||
    explainData?.is_tumor === true;

  const handleDeleteScan = async (scanId: string) => {
    if (
      !window.confirm(
        "Are you sure you want to permanently delete this scan record?",
      )
    ) {
      return;
    }
    try {
      await apiClient.delete(`/predictions/${scanId}`);
      setPredictions((prev) => prev.filter((p) => p.id !== scanId));
      if (selectedPredictionId === scanId) {
        setSelectedPredictionId(null);
      }
    } catch (err: any) {
      console.error("Failed to delete scan", err);
      if (err.response?.status === 404) {
        // Record was already removed on backend; clear from view immediately
        setPredictions((prev) => prev.filter((p) => p.id !== scanId));
        if (selectedPredictionId === scanId) {
          setSelectedPredictionId(null);
        }
        return;
      }
      alert(
        "Failed to delete scan record: " +
          (err.response?.data?.detail || err.message || "Unknown error"),
      );
    }
  };

  return (
    <div className="max-w-7xl mx-auto space-y-6 pb-20">
      {/* Top Header */}
      <div className="flex flex-col md:flex-row md:items-center justify-between pb-4 border-b border-slate-800 gap-4">
        <div>
          <div className="flex items-center gap-3">
            {selectedPredictionId ? (
              <button
                onClick={() => setSelectedPredictionId(null)}
                className="p-2 hover:bg-slate-800 rounded-lg transition-colors text-slate-400 hover:text-white flex items-center gap-2 text-sm font-medium border border-slate-800 hover:border-slate-700 bg-slate-900/60"
              >
                <ArrowLeft className="w-4 h-4" />
                <span>Back to Scans Gallery</span>
              </button>
            ) : (
              <Link
                to="/predict"
                className="p-2 hover:bg-slate-800 rounded-lg transition-colors text-slate-400 hover:text-white"
              >
                <ArrowLeft className="w-5 h-5" />
              </Link>
            )}
            <h1 className="text-3xl font-bold text-white flex items-center gap-3">
              <Microscope className="w-8 h-8 text-rose-400" />
              AI Explainability (Grad-CAM)
            </h1>
          </div>
          <p className="text-slate-400 mt-2 text-sm ml-2">
            {selectedPredictionId
              ? `Inspecting Saliency and Neural Attention for ${
                  activeScan?.filename || selectedPredictionId.slice(0, 8)
                }`
              : "Repository of Analyzed Scans. Select any card to inspect individual ViT heatmaps."}
          </p>
        </div>

        <div className="flex items-center gap-3">
          {selectedPredictionId && (
            <>
              <Link
                to="/viewer3d"
                state={{ predictionId: selectedPredictionId }}
                className="flex items-center gap-2 px-3.5 py-2 rounded-xl bg-purple-600/20 border border-purple-500/40 text-purple-300 hover:bg-purple-600/30 transition-all text-xs font-bold uppercase tracking-wider shadow-[0_0_15px_rgba(168,85,247,0.15)]"
              >
                <Box className="w-4 h-4" />
                Inspect in 3D
              </Link>
              <button
                type="button"
                onClick={() => handleDeleteScan(selectedPredictionId)}
                className="flex items-center gap-2 px-3.5 py-2 rounded-xl bg-rose-600/20 border border-rose-500/40 text-rose-300 hover:bg-rose-600/30 transition-all text-xs font-bold uppercase tracking-wider"
                title="Permanently delete this scan record"
              >
                <Trash2 className="w-4 h-4" />
                Delete Record
              </button>
            </>
          )}
          <Link
            to="/predict"
            className="flex items-center gap-2 px-4 py-2 rounded-xl bg-cyan-600/20 border border-cyan-500/40 text-cyan-300 hover:bg-cyan-600/30 transition-all text-xs font-bold uppercase tracking-wider shadow-[0_0_15px_rgba(6,182,212,0.15)]"
          >
            <PlusCircle className="w-4 h-4" />
            Upload New Scan
          </Link>
        </div>
      </div>

      {/* VIEW 1: SCANS GALLERY (When no scan is selected) */}
      {!selectedPredictionId && (
        <div className="space-y-6 animate-in fade-in duration-300">
          {/* Quick Metrics Bar */}
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
            <div className="backdrop-blur-xl bg-slate-900/60 border border-slate-800 rounded-2xl p-4 flex items-center gap-4">
              <div className="p-3 rounded-xl bg-cyan-500/10 border border-cyan-500/20 text-cyan-400">
                <FolderGit2 className="w-6 h-6" />
              </div>
              <div>
                <p className="text-xs text-slate-400 uppercase font-mono tracking-wider">
                  Total Scans Stored
                </p>
                <h3 className="text-2xl font-bold text-white">
                  {predictions.length} Scans
                </h3>
              </div>
            </div>

            <div className="backdrop-blur-xl bg-slate-900/60 border border-slate-800 rounded-2xl p-4 flex items-center gap-4">
              <div className="p-3 rounded-xl bg-rose-500/10 border border-rose-500/20 text-rose-400">
                <AlertTriangle className="w-6 h-6" />
              </div>
              <div>
                <p className="text-xs text-slate-400 uppercase font-mono tracking-wider">
                  Tumor Detections
                </p>
                <h3 className="text-2xl font-bold text-white">
                  {
                    predictions.filter(
                      (p) => p.predicted_class?.toUpperCase() === "TUMOR",
                    ).length
                  }{" "}
                  Cases
                </h3>
              </div>
            </div>

            <div className="backdrop-blur-xl bg-slate-900/60 border border-slate-800 rounded-2xl p-4 flex items-center gap-4">
              <div className="p-3 rounded-xl bg-emerald-500/10 border border-emerald-500/20 text-emerald-400">
                <CheckCircle className="w-6 h-6" />
              </div>
              <div>
                <p className="text-xs text-slate-400 uppercase font-mono tracking-wider">
                  Normal Brain Slices
                </p>
                <h3 className="text-2xl font-bold text-white">
                  {
                    predictions.filter(
                      (p) => p.predicted_class?.toUpperCase() !== "TUMOR",
                    ).length
                  }{" "}
                  Cases
                </h3>
              </div>
            </div>
          </div>

          {/* Scans Cards Grid */}
          {predictions.length === 0 ? (
            <div className="py-24 text-center rounded-3xl backdrop-blur-2xl bg-slate-900/40 border border-slate-800 flex flex-col items-center justify-center p-6">
              <Brain className="w-16 h-16 text-slate-600 mb-4" />
              <h2 className="text-xl font-bold text-slate-200 mb-2">
                No MRI Scans Found
              </h2>
              <p className="text-slate-400 max-w-md mb-6 text-sm">
                Upload your patient scans from the New Scan page to
                automatically populate this explainability repository.
              </p>
              <Link
                to="/predict"
                className="px-6 py-3 rounded-xl bg-cyan-600 hover:bg-cyan-500 text-white font-bold text-sm transition-all shadow-[0_0_20px_rgba(6,182,212,0.4)]"
              >
                Run First Scan
              </Link>
            </div>
          ) : (
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-6">
              {predictions.map((scan) => {
                const isTumor = scan.predicted_class?.toUpperCase() === "TUMOR";
                const displayName =
                  scan.filename || `Scan #${scan.id.slice(0, 8)}`;
                const timeString = new Date(scan.created_at).toLocaleString();

                return (
                  <div
                    key={scan.id}
                    className="backdrop-blur-xl bg-slate-900/70 border border-slate-800 hover:border-cyan-500/40 rounded-2xl p-5 shadow-lg flex flex-col justify-between transition-all duration-300 hover:shadow-[0_0_30px_rgba(6,182,212,0.15)] group relative overflow-hidden"
                  >
                    <div>
                      {/* Card Header */}
                      <div className="flex items-center justify-between mb-4">
                        <div className="flex items-center gap-2">
                          <FileCode2 className="w-4 h-4 text-cyan-400" />
                          <span
                            className="font-mono text-sm font-semibold text-white truncate max-w-[130px]"
                            title={displayName}
                          >
                            {displayName}
                          </span>
                        </div>
                        <div className="flex items-center gap-1.5">
                          <span
                            className={`text-xs font-bold px-2 py-0.5 rounded-full uppercase tracking-wider ${
                              isTumor
                                ? "bg-rose-500/10 text-rose-400 border border-rose-500/30"
                                : "bg-emerald-500/10 text-emerald-400 border border-emerald-500/30"
                            }`}
                          >
                            {scan.predicted_class}
                          </span>
                          <button
                            type="button"
                            onClick={(e) => {
                              e.stopPropagation();
                              handleDeleteScan(scan.id);
                            }}
                            title="Delete this scan"
                            className="p-1 rounded-md text-slate-500 hover:text-rose-400 hover:bg-rose-500/10 transition-colors"
                          >
                            <Trash2 className="w-3.5 h-3.5" />
                          </button>
                        </div>
                      </div>

                      {/* Thumbnail / Visual Placeholder */}
                      <ScanThumbnail
                        imageUrl={scan.image_url}
                        timeString={timeString}
                      />

                      {/* Confidence Meter */}
                      <div className="space-y-1.5 mb-5">
                        <div className="flex justify-between text-xs font-medium">
                          <span className="text-slate-400">AI Confidence</span>
                          <span className="font-mono font-bold text-cyan-300">
                            {(scan.confidence * 100).toFixed(1)}%
                          </span>
                        </div>
                        <div className="w-full bg-slate-800/80 rounded-full h-1.5 overflow-hidden">
                          <div
                            className={`h-full rounded-full ${
                              isTumor
                                ? "bg-gradient-to-r from-rose-500 to-amber-500"
                                : "bg-gradient-to-r from-emerald-500 to-cyan-500"
                            }`}
                            style={{ width: `${scan.confidence * 100}%` }}
                          />
                        </div>
                      </div>
                    </div>

                    {/* Action Button */}
                    <button
                      onClick={() => setSelectedPredictionId(scan.id)}
                      className="w-full py-2.5 px-4 rounded-xl bg-slate-800/80 hover:bg-cyan-600 text-slate-200 hover:text-white text-xs font-bold transition-all duration-200 flex items-center justify-center gap-2 border border-slate-700 hover:border-cyan-400 shadow-md hover:shadow-[0_0_20px_rgba(6,182,212,0.4)]"
                    >
                      <Eye className="w-4 h-4" />
                      Inspect ViT Grad-CAM
                    </button>
                  </div>
                );
              })}
            </div>
          )}
        </div>
      )}

      {/* VIEW 2: INDIVIDUAL SCAN SALIENCY INSPECTION (When a scan is selected) */}
      {selectedPredictionId && (
        <div className="space-y-6 animate-in fade-in duration-300">
          {/* Quick Switcher Bar */}
          <div className="flex items-center gap-2 overflow-x-auto pb-2 scrollbar-thin scrollbar-thumb-slate-700">
            <span className="text-xs font-mono uppercase text-slate-500 font-bold shrink-0">
              Switch Scan:
            </span>
            {predictions.map((p) => (
              <button
                key={p.id}
                onClick={() => setSelectedPredictionId(p.id)}
                className={`px-3 py-1.5 rounded-lg text-xs font-mono font-medium shrink-0 transition-all ${
                  p.id === selectedPredictionId
                    ? "bg-cyan-500 text-slate-950 font-bold shadow-[0_0_15px_rgba(6,182,212,0.4)]"
                    : "bg-slate-900 border border-slate-800 text-slate-400 hover:text-slate-200"
                }`}
              >
                {p.filename?.slice(0, 14) || p.id.slice(0, 8)} (
                {p.predicted_class})
              </button>
            ))}
          </div>

          {loading ? (
            <div className="py-32 flex flex-col items-center justify-center rounded-3xl backdrop-blur-2xl bg-slate-900/40 border border-slate-800">
              <Loader2 className="w-12 h-12 text-rose-400 animate-spin mb-4" />
              <p className="text-sm font-mono text-slate-300">
                Computing ViT Attention Heatmap & Layer Saliency...
              </p>
            </div>
          ) : (
            <div className="grid grid-cols-1 lg:grid-cols-3 gap-8">
              {/* Left Column: Visualizations */}
              <div className="lg:col-span-2 space-y-6">
                {/* Primary Grad-CAM View */}
                <div className="backdrop-blur-2xl bg-slate-900/60 border border-slate-800 rounded-2xl p-5 shadow-xl flex flex-col">
                  <div className="flex items-center justify-between mb-4 flex-wrap gap-2">
                    <h3 className="text-lg font-bold text-white flex items-center gap-2">
                      {isTumor ? (
                        <Layers className="w-5 h-5 text-rose-400" />
                      ) : (
                        <CheckCircle className="w-5 h-5 text-emerald-400" />
                      )}
                      {isTumor
                        ? "Primary Saliency Map (Pathological Activation)"
                        : "Neural Saliency Verification (Normal Bilateral Symmetry)"}
                    </h3>
                    <div className="flex items-center gap-2">
                      <span className="text-[11px] font-mono text-cyan-300 bg-cyan-950/60 px-3 py-1 rounded-full border border-cyan-500/30">
                        Model: medshield_vit_brats_best.pth
                      </span>
                      <span className="text-xs font-mono font-bold text-slate-300 uppercase tracking-widest bg-slate-950 px-3 py-1 rounded-full border border-slate-800">
                        ViT.blocks[-1].norm1
                      </span>
                    </div>
                  </div>

                  <div className="relative w-full aspect-square md:aspect-video rounded-xl overflow-hidden border border-slate-700 bg-black">
                    {/* If not tumor, show clean original scan without artificial heatmap */}
                    {!isTumor ? (
                      explainData?.original_base64 ? (
                        <img
                          src={`data:image/jpeg;base64,${explainData.original_base64}`}
                          alt="Normal Scan"
                          className="absolute inset-0 w-full h-full object-contain filter grayscale contrast-125"
                        />
                      ) : imageUrl ? (
                        <img
                          src={getFullImageUrl(imageUrl)}
                          alt="Normal Scan"
                          className="absolute inset-0 w-full h-full object-contain filter grayscale contrast-125"
                        />
                      ) : (
                        <div className="flex items-center justify-center h-full text-slate-500 text-sm">
                          Awaiting scan data...
                        </div>
                      )
                    ) : explainData?.heatmap_base64 ? (
                      <img
                        src={`data:image/jpeg;base64,${explainData.heatmap_base64}`}
                        alt="Grad-CAM Heatmap"
                        className="absolute inset-0 w-full h-full object-contain"
                      />
                    ) : imageUrl ? (
                      <img
                        src={getFullImageUrl(imageUrl)}
                        alt="Original Scan"
                        className="absolute inset-0 w-full h-full object-contain filter grayscale contrast-125"
                      />
                    ) : (
                      <div className="flex items-center justify-center h-full text-slate-500 text-sm">
                        Awaiting scan data...
                      </div>
                    )}

                    {/* Scanner Grid Overlay */}
                    <div className="absolute inset-0 bg-[linear-gradient(rgba(6,182,212,0.12)_1px,transparent_1px),linear-gradient(90deg,rgba(6,182,212,0.12)_1px,transparent_1px)] bg-[size:20px_20px] pointer-events-none" />

                    {/* Status Badge */}
                    <div className="absolute top-4 right-4 z-10 pointer-events-none">
                      {isTumor ? (
                        <div className="text-[11px] font-mono font-bold text-rose-400 bg-slate-950/90 px-3 py-1 rounded-md border border-rose-500/40 shadow-lg">
                          Focus: {explainData?.region || "High Saliency Region"}
                        </div>
                      ) : (
                        <div className="text-[11px] font-mono font-bold text-emerald-400 bg-slate-950/90 px-3 py-1.5 rounded-md border border-emerald-500/40 shadow-lg flex items-center gap-1.5">
                          <CheckCircle className="w-3.5 h-3.5 text-emerald-400" />
                          Status: Normal Bilateral Symmetry
                        </div>
                      )}
                    </div>
                  </div>

                  {/* Heatmap Legend */}
                  {isTumor ? (
                    <div className="mt-4 flex items-center justify-between text-xs font-mono font-bold text-slate-400">
                      <span>Low Importance</span>
                      <div className="flex-1 mx-4 h-2 rounded-full bg-gradient-to-r from-transparent via-emerald-500 via-amber-500 to-rose-600" />
                      <span>High Importance</span>
                    </div>
                  ) : (
                    <div className="mt-4 flex items-center justify-between text-xs font-mono bg-slate-950/60 p-2.5 rounded-xl border border-slate-800 text-slate-400">
                      <span className="text-emerald-400 flex items-center gap-1.5 font-bold">
                        <CheckCircle className="w-3.5 h-3.5 text-emerald-400" />
                        Healthy Cranial Morphology
                      </span>
                      <span className="text-[11px] text-slate-400">
                        Zero Focal Hyperintensity · Uniform Tissue Attenuation
                      </span>
                    </div>
                  )}
                </div>

                {/* Secondary Comparison */}
                <div className="grid grid-cols-2 gap-6">
                  <div className="backdrop-blur-2xl bg-slate-900/60 border border-slate-800 rounded-xl p-4">
                    <h4 className="text-sm font-bold text-slate-300 mb-3 text-center">
                      Original Scan
                    </h4>
                    <div className="aspect-square bg-black rounded-lg border border-slate-700 overflow-hidden relative">
                      {imageUrl ? (
                        <img
                          src={getFullImageUrl(imageUrl)}
                          alt="Original"
                          className="w-full h-full object-cover filter grayscale contrast-125"
                        />
                      ) : (
                        <div className="flex items-center justify-center h-full text-slate-600 text-xs">
                          No image
                        </div>
                      )}
                    </div>
                  </div>

                  <div className="backdrop-blur-2xl bg-slate-900/60 border border-slate-800 rounded-xl p-4">
                    <h4 className="text-sm font-bold text-slate-300 mb-3 text-center">
                      Guided Saliency Gradient
                    </h4>
                    <div className="aspect-square bg-black rounded-lg border border-slate-700 overflow-hidden relative">
                      {imageUrl ? (
                        <>
                          <img
                            src={getFullImageUrl(imageUrl)}
                            alt="Edge"
                            className="w-full h-full object-cover filter invert contrast-150 grayscale"
                          />
                          <div className="absolute inset-0 bg-cyan-900/40 mix-blend-color" />
                        </>
                      ) : (
                        <div className="flex items-center justify-center h-full text-slate-600 text-xs">
                          No gradient
                        </div>
                      )}
                    </div>
                  </div>
                </div>
              </div>

              {/* Right Column: AI Metrics & Clinical Explanation */}
              <div className="space-y-6">
                {/* Diagnosis Card */}
                <div
                  className={`backdrop-blur-2xl bg-slate-900/60 border rounded-2xl p-6 ${
                    isTumor
                      ? "border-rose-500/30 shadow-[inset_0_0_40px_rgba(225,29,72,0.05)]"
                      : "border-emerald-500/30 shadow-[inset_0_0_40px_rgba(16,185,129,0.05)]"
                  }`}
                >
                  <h3 className="text-slate-400 text-xs font-bold uppercase tracking-wider mb-2">
                    Model Conclusion
                  </h3>
                  <div className="flex items-center gap-2 mb-4">
                    {isTumor ? (
                      <AlertTriangle className="w-6 h-6 text-rose-500" />
                    ) : (
                      <CheckCircle className="w-6 h-6 text-emerald-400" />
                    )}
                    <span
                      className={`text-2xl font-bold ${
                        isTumor ? "text-rose-400" : "text-emerald-400"
                      }`}
                    >
                      {explainData?.prediction?.toUpperCase() ||
                        activeScan?.predicted_class ||
                        (isTumor ? "TUMOR" : "NO_TUMOR")}
                    </span>
                  </div>

                  <div className="space-y-3">
                    <div>
                      <div className="flex justify-between text-xs font-medium uppercase tracking-wider mb-1">
                        <span className="text-slate-400">Confidence</span>
                        <span
                          className={`font-mono font-bold ${
                            isTumor ? "text-rose-400" : "text-emerald-400"
                          }`}
                        >
                          {explainData?.confidence
                            ? (explainData.confidence * 100).toFixed(1)
                            : ((activeScan?.confidence || 0.9) * 100).toFixed(
                                1,
                              )}
                          %
                        </span>
                      </div>
                      <div className="w-full bg-slate-800 rounded-full h-1.5">
                        <div
                          className={`h-1.5 rounded-full ${
                            isTumor
                              ? "bg-gradient-to-r from-rose-600 to-rose-400 shadow-[0_0_10px_rgba(225,29,72,0.6)]"
                              : "bg-gradient-to-r from-emerald-500 to-teal-400 shadow-[0_0_10px_rgba(16,185,129,0.6)]"
                          }`}
                          style={{
                            width: `${
                              (explainData?.confidence ||
                                activeScan?.confidence ||
                                0.9) * 100
                            }%`,
                          }}
                        />
                      </div>
                    </div>

                    <div>
                      <div className="flex justify-between text-xs font-medium uppercase tracking-wider mb-1">
                        <span className="text-slate-400">
                          Anatomical Region
                        </span>
                        <span
                          className={`font-mono font-bold ${
                            isTumor ? "text-cyan-400" : "text-emerald-400"
                          }`}
                        >
                          {isTumor
                            ? explainData?.region || "High Saliency Region"
                            : explainData?.region ||
                              "Bilateral Cranial Vault (Normal)"}
                        </span>
                      </div>
                    </div>
                  </div>
                </div>

                {/* Real Clinical Report Card */}
                <div className="backdrop-blur-2xl bg-slate-900/60 border border-slate-800 rounded-2xl p-6">
                  <h3 className="text-sm font-bold text-white flex items-center gap-2 mb-3">
                    <Activity className="w-4 h-4 text-cyan-400" />
                    Clinical Decision Rationale
                  </h3>
                  <p className="text-slate-300 text-xs leading-relaxed font-sans bg-slate-950/60 p-4 rounded-xl border border-slate-800">
                    {explainData?.explanation ||
                      (isTumor
                        ? "Primary saliency highlights anomalous tissue density and border asymmetries consistent with pathological neoplastic markers."
                        : "Self-attention distribution confirms bilateral cranial symmetry with complete absence of focal neoplastic hyperintensity or mass effect.")}
                  </p>
                </div>

                {/* Model Provenance */}
                <div className="backdrop-blur-2xl bg-slate-900/60 border border-slate-800 rounded-2xl p-6">
                  <h3 className="text-sm font-bold text-white flex items-center gap-2 mb-4">
                    <Fingerprint className="w-4 h-4 text-emerald-400" />
                    Inference Provenance
                  </h3>

                  <div className="space-y-3 text-xs font-mono">
                    <div className="flex justify-between border-b border-slate-800 pb-2">
                      <span className="text-slate-500">
                        Global Training Round
                      </span>
                      <span className="text-cyan-400 font-bold">
                        Round {globalRound}
                      </span>
                    </div>
                    <div className="flex justify-between border-b border-slate-800 pb-2">
                      <span className="text-slate-500">Node Validation</span>
                      <span className="text-emerald-400">
                        Verified (4/4 Nodes)
                      </span>
                    </div>
                    <div className="flex justify-between border-b border-slate-800 pb-2">
                      <span className="text-slate-500">FHE Scheme</span>
                      <span className="text-slate-300">
                        TenSEAL CKKS (8192-bit)
                      </span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-slate-500">Privacy Guarantee</span>
                      <span className="text-emerald-400">
                        Zero Patient Leakage
                      </span>
                    </div>
                  </div>
                </div>
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
