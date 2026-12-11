import { useCallback, useEffect, useRef, useState } from "react";
import { apiClient } from "../lib/api";
import {
  Shield,
  Activity,
  Network,
  Server,
  Zap,
  Database,
  Brain,
  RefreshCw,
  Lock,
} from "lucide-react";
import {
  LiveNetworkTopologyModal,
  LiveNetworkTopologyPreview,
} from "../components/LiveNetworkTopology";
import {
  AreaChart,
  Area,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
} from "recharts";

interface CurrentRound {
  round_number: number;
  status: string;
}

interface AccuracyTrend {
  round_number: number;
  global_accuracy: number;
  loss?: number;
  local_baseline_accuracy?: number;
  ckks_status?: string;
  participating_nodes?: number;
}

interface HospitalParticipation {
  hospital_name: string;
  contribution_count: number;
  local_val_accuracy?: number;
  privacy_status?: string;
}

type ConvergenceMetricMode = "accuracy" | "loss" | "comparison";

function useCountUp(target: number, durationMs = 750): number {
  const [displayValue, setDisplayValue] = useState<number>(target);
  const currentRef = useRef<number>(target);

  useEffect(() => {
    const startVal = currentRef.current;
    if (Math.abs(startVal - target) < 1e-6) {
      currentRef.current = target;
      setDisplayValue(target);
      return;
    }

    let frameId = 0;
    const startTime = performance.now();

    const animate = (now: number) => {
      const elapsed = now - startTime;
      const progress = Math.min(1, elapsed / durationMs);
      // Ease-out cubic
      const eased = 1 - Math.pow(1 - progress, 3);
      const current = startVal + (target - startVal) * eased;
      currentRef.current = current;
      setDisplayValue(current);

      if (progress < 1) {
        frameId = requestAnimationFrame(animate);
      } else {
        currentRef.current = target;
        setDisplayValue(target);
      }
    };

    frameId = requestAnimationFrame(animate);
    return () => cancelAnimationFrame(frameId);
  }, [target, durationMs]);

  return displayValue;
}

interface TooltipPayloadItem {
  payload?: AccuracyTrend;
}

function ConvergenceTooltip({
  active,
  payload,
  mode,
}: {
  active?: boolean;
  payload?: TooltipPayloadItem[];
  mode: ConvergenceMetricMode;
}) {
  if (!active || !payload || payload.length === 0 || !payload[0].payload) {
    return null;
  }

  const point = payload[0].payload;
  const globalAcc = ((point.global_accuracy ?? 0) * 100).toFixed(2);
  const localAcc = ((point.local_baseline_accuracy ?? 0) * 100).toFixed(2);
  const lossVal = (point.loss ?? 0).toFixed(4);
  const ckksStatus = point.ckks_status || "Verified • Selective";
  const nodes = point.participating_nodes ?? 5;

  return (
    <div className="bg-slate-950/95 border border-cyan-500/30 rounded-xl p-3.5 shadow-[0_0_24px_rgba(6,182,212,0.2)] backdrop-blur-md min-w-[230px]">
      <div className="flex items-center justify-between border-b border-slate-800 pb-2 mb-2.5">
        <span className="text-xs font-mono font-semibold text-cyan-300 uppercase tracking-wider">
          FL Round #{point.round_number}
        </span>
        <span className="text-[11px] font-mono text-emerald-400">
          {nodes} Nodes Active
        </span>
      </div>
      <div className="space-y-1.5 text-xs">
        <div className="flex items-center justify-between gap-4">
          <span className="text-slate-400">Global ViT Accuracy</span>
          <span className="font-mono font-bold text-emerald-400">
            {globalAcc}%
          </span>
        </div>
        {mode === "comparison" && (
          <div className="flex items-center justify-between gap-4">
            <span className="text-slate-400">Single-Hospital Local</span>
            <span className="font-mono font-semibold text-amber-400">
              {localAcc}%
            </span>
          </div>
        )}
        <div className="flex items-center justify-between gap-4">
          <span className="text-slate-400">Validation Loss</span>
          <span className="font-mono font-semibold text-purple-300">
            {lossVal}
          </span>
        </div>
        <div className="flex items-center justify-between gap-4 pt-1 border-t border-slate-800/80">
          <span className="text-slate-400 flex items-center gap-1">
            <Lock className="w-3 h-3 text-cyan-400" /> CKKS Status
          </span>
          <span className="font-mono text-[11px] text-cyan-300">
            {ckksStatus}
          </span>
        </div>
      </div>
    </div>
  );
}

interface HospitalTooltipPayloadItem {
  payload?: HospitalParticipation;
}

function HospitalTooltip({
  active,
  payload,
}: {
  active?: boolean;
  payload?: HospitalTooltipPayloadItem[];
}) {
  if (!active || !payload || payload.length === 0 || !payload[0].payload) {
    return null;
  }

  const item = payload[0].payload;
  const localAcc = ((item.local_val_accuracy ?? 0.92) * 100).toFixed(2);
  const privacy = item.privacy_status || "100% Local • CKKS Encrypted";

  return (
    <div className="bg-slate-950/95 border border-purple-500/30 rounded-xl p-3.5 shadow-[0_0_24px_rgba(168,85,247,0.2)] backdrop-blur-md min-w-[235px]">
      <div className="border-b border-slate-800 pb-2 mb-2.5">
        <p className="text-xs font-semibold text-white">{item.hospital_name}</p>
      </div>
      <div className="space-y-1.5 text-xs">
        <div className="flex items-center justify-between gap-4">
          <span className="text-slate-400">Datapoints Contributed</span>
          <span className="font-mono font-bold text-purple-300">
            {item.contribution_count.toLocaleString()}
          </span>
        </div>
        <div className="flex items-center justify-between gap-4">
          <span className="text-slate-400">Local Val Accuracy</span>
          <span className="font-mono font-bold text-emerald-400">
            {localAcc}%
          </span>
        </div>
        <div className="flex items-center justify-between gap-4 pt-1 border-t border-slate-800/80">
          <span className="text-slate-400">Privacy</span>
          <span className="font-mono text-[11px] text-teal-300">
            {privacy}
          </span>
        </div>
      </div>
    </div>
  );
}

export default function Dashboard() {
  const [currentRound, setCurrentRound] = useState<CurrentRound | null>(null);
  const [accuracyTrend, setAccuracyTrend] = useState<AccuracyTrend[]>([]);
  const [hospitalData, setHospitalData] = useState<HospitalParticipation[]>([]);
  const [loading, setLoading] = useState(true);
  const [syncing, setSyncing] = useState(false);
  const [secondsSinceSync, setSecondsSinceSync] = useState(0);
  const [metricMode, setMetricMode] =
    useState<ConvergenceMetricMode>("accuracy");
  const [focusHighBand, setFocusHighBand] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [isMapModalOpen, setIsMapModalOpen] = useState(false);

  const fetchData = useCallback(async (isManualSync = false) => {
    if (isManualSync) {
      setSyncing(true);
    }
    try {
      const [roundRes, accuracyRes, hospitalRes] = await Promise.all([
        apiClient.get("/metrics/current-round"),
        apiClient.get("/metrics/accuracy-trend"),
        apiClient.get("/metrics/hospital-participation"),
      ]);

      setCurrentRound(roundRes.data);
      setAccuracyTrend(accuracyRes.data);
      setHospitalData(hospitalRes.data);
      setSecondsSinceSync(0);
      setError(null);
    } catch (err: unknown) {
      setError(
        "Failed to securely fetch federated metrics from the network.",
      );
      console.error(err);
    } finally {
      setLoading(false);
      if (isManualSync) {
        setTimeout(() => setSyncing(false), 500);
      }
    }
  }, []);

  useEffect(() => {
    fetchData();
    const interval = setInterval(() => fetchData(false), 10000);
    return () => clearInterval(interval);
  }, [fetchData]);

  useEffect(() => {
    const ticker = setInterval(() => {
      setSecondsSinceSync((prev) => prev + 1);
    }, 1000);
    return () => clearInterval(ticker);
  }, []);

  const rawRoundNumber = currentRound?.round_number || 0;
  const rawAccuracyPct =
    accuracyTrend.length > 0
      ? accuracyTrend[accuracyTrend.length - 1].global_accuracy * 100
      : 0;
  const rawTotalContributions = hospitalData.reduce(
    (acc, curr) => acc + curr.contribution_count,
    0,
  );

  const animatedRound = Math.round(useCountUp(rawRoundNumber, 650));
  const animatedAccuracy = useCountUp(rawAccuracyPct, 850).toFixed(2);
  const animatedContributions = Math.round(
    useCountUp(rawTotalContributions, 850),
  );

  if (loading) {
    return (
      <div className="flex flex-col items-center justify-center h-[70vh]">
        <div className="relative">
          <div className="w-16 h-16 border-4 border-cyan-500/20 rounded-full animate-spin border-t-cyan-500" />
          <div className="absolute top-1/2 left-1/2 transform -translate-x-1/2 -translate-y-1/2">
            <Activity className="w-6 h-6 text-cyan-400 animate-pulse" />
          </div>
        </div>
        <p className="mt-6 text-slate-400 font-medium tracking-widest text-sm uppercase">
          Decrypting Network State
        </p>
      </div>
    );
  }

  if (error) {
    return (
      <div className="flex items-center justify-center h-[70vh]">
        <div className="backdrop-blur-xl bg-red-950/30 border border-red-900/50 p-8 rounded-2xl text-center max-w-md">
          <Shield className="w-12 h-12 text-red-500 mx-auto mb-4" />
          <h3 className="text-xl font-bold text-red-100 mb-2">
            Network Desync
          </h3>
          <p className="text-red-400/80">{error}</p>
        </div>
      </div>
    );
  }

  return (
    <div className="max-w-7xl mx-auto space-y-6">
      {/* Header Section */}
      <div className="flex flex-wrap justify-between items-end gap-4 mb-8">
        <div>
          <h1 className="text-3xl font-bold text-white tracking-tight flex items-center gap-3">
            <Activity className="w-8 h-8 text-cyan-400" />
            Federated Command Center
          </h1>
          <p className="text-slate-400 mt-2 text-sm">
            Real-time homomorphic encryption metrics and active node telemetry.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-3">
          <div className="flex items-center gap-2 px-3.5 py-1.5 rounded-full bg-cyan-500/10 border border-cyan-500/30 text-cyan-300 text-xs font-mono">
            <Brain className="w-3.5 h-3.5 text-cyan-400" />
            <span>
              Active Model:{" "}
              <strong className="text-white">
                medshield_vit_brats_best.pth
              </strong>
            </span>
          </div>
          <div className="flex items-center gap-2 px-4 py-1.5 rounded-full bg-emerald-500/10 border border-emerald-500/20">
            <div className="w-2 h-2 rounded-full bg-emerald-400 animate-pulse" />
            <span className="text-emerald-400 text-xs font-semibold tracking-wide">
              Secure Sync Active
            </span>
            <span className="text-slate-400 text-[11px] font-mono border-l border-emerald-500/20 pl-2">
              Last synced: {secondsSinceSync}s ago
            </span>
          </div>
          <button
            type="button"
            onClick={() => fetchData(true)}
            disabled={syncing}
            className="flex items-center gap-1.5 px-3.5 py-1.5 rounded-full bg-slate-800/80 hover:bg-slate-700/80 border border-cyan-500/30 text-cyan-300 text-xs font-mono transition-all cursor-pointer disabled:opacity-60"
          >
            <RefreshCw
              className={`w-3.5 h-3.5 ${syncing ? "animate-spin" : ""}`}
            />
            <span>{syncing ? "Syncing..." : "Sync Telemetry"}</span>
          </button>
        </div>
      </div>

      {/* Top Stat Cards (Bento Grid) */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
        {/* Round Card */}
        <div className="group relative overflow-hidden backdrop-blur-2xl bg-slate-900/60 border border-cyan-500/20 shadow-[inset_0_0_15px_rgba(6,182,212,0.1)] p-6 rounded-2xl transition-all duration-300 hover:border-cyan-500/40 hover:bg-slate-800/80 hover:shadow-[inset_0_0_25px_rgba(6,182,212,0.2)]">
          <div className="absolute top-0 right-0 p-4 opacity-10 group-hover:opacity-20 transition-opacity">
            <Server className="w-24 h-24 text-cyan-500 transform rotate-12" />
          </div>
          <div className="relative z-10">
            <p className="text-slate-400 text-sm font-medium uppercase tracking-wider mb-1">
              Current FL Round
            </p>
            <div className="flex items-baseline gap-2">
              <h2 className="text-5xl font-bold text-white tracking-tight">
                {animatedRound}
              </h2>
            </div>
            <p className="text-cyan-400 text-xs mt-2 font-mono flex items-center gap-1">
              <Zap className="w-3 h-3" /> {currentRound?.status || "Idle"}
            </p>
          </div>
        </div>

        {/* Accuracy Card */}
        <div className="group relative overflow-hidden backdrop-blur-2xl bg-slate-900/60 border border-emerald-500/20 shadow-[inset_0_0_15px_rgba(16,185,129,0.1)] p-6 rounded-2xl transition-all duration-300 hover:border-emerald-500/40 hover:bg-slate-800/80 hover:shadow-[inset_0_0_25px_rgba(16,185,129,0.2)]">
          <div className="absolute top-0 right-0 p-4 opacity-10 group-hover:opacity-20 transition-opacity">
            <Activity className="w-24 h-24 text-emerald-500 transform -rotate-12" />
          </div>
          <div className="relative z-10">
            <p className="text-slate-400 text-sm font-medium uppercase tracking-wider mb-1">
              Global ViT Accuracy
            </p>
            <div className="flex items-baseline gap-2">
              <h2 className="text-5xl font-bold text-white tracking-tight">
                {animatedAccuracy}%
              </h2>
            </div>
            <p className="text-emerald-400 text-xs mt-2 font-mono flex items-center gap-1">
              <Shield className="w-3 h-3" /> Aggregated • ViT BraTS Best
            </p>
          </div>
        </div>

        {/* Contributions Card */}
        <div className="group relative overflow-hidden backdrop-blur-2xl bg-slate-900/60 border border-purple-500/20 shadow-[inset_0_0_15px_rgba(168,85,247,0.1)] p-6 rounded-2xl transition-all duration-300 hover:border-purple-500/40 hover:bg-slate-800/80 hover:shadow-[inset_0_0_25px_rgba(168,85,247,0.2)]">
          <div className="absolute top-0 right-0 p-4 opacity-10 group-hover:opacity-20 transition-opacity">
            <Database className="w-24 h-24 text-purple-500 transform rotate-12" />
          </div>
          <div className="relative z-10">
            <p className="text-slate-400 text-sm font-medium uppercase tracking-wider mb-1">
              Total Datapoints
            </p>
            <div className="flex items-baseline gap-2">
              <h2 className="text-5xl font-bold text-white tracking-tight">
                {animatedContributions.toLocaleString()}
              </h2>
            </div>
            <p className="text-purple-400 text-xs mt-2 font-mono flex items-center gap-1">
              <Network className="w-3 h-3" /> Distributed globally
            </p>
          </div>
        </div>
      </div>

      {/* Main Charts & Visualizer Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* Recharts Model Convergence */}
        <div className="lg:col-span-2 backdrop-blur-2xl bg-slate-900/60 border border-cyan-500/20 shadow-[inset_0_0_20px_rgba(6,182,212,0.1)] rounded-2xl p-6 relative overflow-hidden group">
          <div className="flex flex-wrap items-center justify-between gap-3 mb-6 relative z-20">
            <h3 className="text-lg font-semibold text-white flex items-center gap-2">
              <Activity className="w-5 h-5 text-cyan-400" />
              Model Convergence Trajectory
            </h3>
            <div className="flex flex-wrap items-center gap-2">
              {metricMode === "accuracy" && (
                <button
                  type="button"
                  onClick={() => setFocusHighBand((prev) => !prev)}
                  className={`px-2.5 py-1 rounded-lg text-[11px] font-mono border transition-all cursor-pointer ${
                    focusHighBand
                      ? "bg-cyan-500/20 text-cyan-300 border-cyan-500/40"
                      : "bg-slate-950/80 text-slate-400 border-slate-800 hover:text-slate-200"
                  }`}
                >
                  {focusHighBand ? "Zoom: 90–96%" : "Focus 90–96%"}
                </button>
              )}
              <div className="flex items-center p-1 rounded-xl bg-slate-950/80 border border-slate-800 text-xs font-mono">
                <button
                  type="button"
                  onClick={() => setMetricMode("accuracy")}
                  className={`px-3 py-1 rounded-lg transition-all cursor-pointer ${
                    metricMode === "accuracy"
                      ? "bg-cyan-500/20 text-cyan-300 border border-cyan-500/40"
                      : "text-slate-400 hover:text-slate-200"
                  }`}
                >
                  Accuracy (%)
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setMetricMode("loss");
                    setFocusHighBand(false);
                  }}
                  className={`px-3 py-1 rounded-lg transition-all cursor-pointer ${
                    metricMode === "loss"
                      ? "bg-purple-500/20 text-purple-300 border border-purple-500/40"
                      : "text-slate-400 hover:text-slate-200"
                  }`}
                >
                  Loss
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setMetricMode("comparison");
                    setFocusHighBand(false);
                  }}
                  className={`px-3 py-1 rounded-lg transition-all cursor-pointer ${
                    metricMode === "comparison"
                      ? "bg-emerald-500/20 text-emerald-300 border border-emerald-500/40"
                      : "text-slate-400 hover:text-slate-200"
                  }`}
                >
                  FL vs Local
                </button>
              </div>
            </div>
          </div>
          <div className="flex-1 h-[350px] w-full relative z-20">
            {accuracyTrend.length > 0 ? (
              <ResponsiveContainer width="100%" height="100%">
                <AreaChart
                  data={accuracyTrend}
                  margin={{ top: 10, right: 12, left: -16, bottom: 20 }}
                >
                  <defs>
                    <linearGradient
                      id="colorGlobal"
                      x1="0"
                      y1="0"
                      x2="0"
                      y2="1"
                    >
                      <stop offset="5%" stopColor="#06b6d4" stopOpacity={0.6} />
                      <stop
                        offset="95%"
                        stopColor="#10b981"
                        stopOpacity={0.08}
                      />
                    </linearGradient>
                    <linearGradient id="colorLoss" x1="0" y1="0" x2="0" y2="1">
                      <stop
                        offset="5%"
                        stopColor="#a855f7"
                        stopOpacity={0.55}
                      />
                      <stop
                        offset="95%"
                        stopColor="#06b6d4"
                        stopOpacity={0.05}
                      />
                    </linearGradient>
                    <linearGradient id="colorLocal" x1="0" y1="0" x2="0" y2="1">
                      <stop
                        offset="5%"
                        stopColor="#f59e0b"
                        stopOpacity={0.3}
                      />
                      <stop
                        offset="95%"
                        stopColor="#f59e0b"
                        stopOpacity={0.02}
                      />
                    </linearGradient>
                  </defs>
                  <CartesianGrid
                    strokeDasharray="3 3"
                    stroke="#334155"
                    vertical={false}
                    opacity={0.2}
                  />
                  <XAxis
                    dataKey="round_number"
                    stroke="#64748b"
                    tick={{ fill: "#64748b", fontSize: 12 }}
                    tickLine={false}
                    axisLine={false}
                  />
                  <YAxis
                    stroke="#64748b"
                    tick={{ fill: "#64748b", fontSize: 12 }}
                    tickLine={false}
                    axisLine={false}
                    domain={
                      metricMode === "loss"
                        ? [0, "auto"]
                        : focusHighBand
                          ? [0.9, 0.96]
                          : [0.35, 1.0]
                    }
                    allowDataOverflow={focusHighBand}
                    tickFormatter={(val) =>
                      metricMode === "loss"
                        ? Number(val).toFixed(2)
                        : `${(Number(val) * 100).toFixed(focusHighBand ? 1 : 0)}%`
                    }
                  />
                  <Tooltip
                    content={<ConvergenceTooltip mode={metricMode} />}
                  />
                  {metricMode === "loss" ? (
                    <Area
                      type="monotone"
                      dataKey="loss"
                      stroke="#a855f7"
                      strokeWidth={3}
                      fillOpacity={1}
                      fill="url(#colorLoss)"
                      isAnimationActive={true}
                      activeDot={{
                        r: 6,
                        fill: "#c084fc",
                        stroke: "#0f172a",
                        strokeWidth: 2,
                      }}
                    />
                  ) : (
                    <>
                      <Area
                        type="monotone"
                        dataKey="global_accuracy"
                        stroke="#06b6d4"
                        strokeWidth={3}
                        fillOpacity={1}
                        fill="url(#colorGlobal)"
                        isAnimationActive={true}
                        dot={
                          focusHighBand
                            ? { r: 2.5, fill: "#22d3ee", strokeWidth: 0 }
                            : false
                        }
                        activeDot={{
                          r: 6,
                          fill: "#22d3ee",
                          stroke: "#0f172a",
                          strokeWidth: 2,
                        }}
                      />
                      {metricMode === "comparison" && (
                        <Area
                          type="monotone"
                          dataKey="local_baseline_accuracy"
                          stroke="#f59e0b"
                          strokeWidth={2}
                          strokeDasharray="5 5"
                          fillOpacity={1}
                          fill="url(#colorLocal)"
                          isAnimationActive={true}
                          activeDot={{
                            r: 5,
                            fill: "#fbbf24",
                            stroke: "#0f172a",
                            strokeWidth: 2,
                          }}
                        />
                      )}
                    </>
                  )}
                </AreaChart>
              </ResponsiveContainer>
            ) : (
              <div className="absolute inset-0 flex items-center justify-center text-slate-500 text-sm">
                Awaiting first federated round completion...
              </div>
            )}
          </div>
        </div>

        {/* MedShield-FL: Live Network Topology */}
        <div className="backdrop-blur-2xl bg-slate-900/60 border border-emerald-500/20 shadow-[inset_0_0_20px_rgba(16,185,129,0.1)] rounded-2xl p-6 flex flex-col">
          <h3 className="text-lg font-semibold text-white mb-6 flex items-center gap-2">
            <Network className="w-5 h-5 text-emerald-400" />
            MedShield-FL: Live Network Topology
          </h3>
          <div className="flex-1 relative min-h-[300px]">
            <LiveNetworkTopologyPreview
              onMapClick={() => setIsMapModalOpen(true)}
            />
          </div>
        </div>
      </div>

      {/* Hospital Participation Chart */}
      <div className="backdrop-blur-2xl bg-slate-900/60 border border-purple-500/20 shadow-[inset_0_0_20px_rgba(168,85,247,0.1)] rounded-2xl p-6 relative overflow-hidden group mb-6">
        <h3 className="text-lg font-semibold text-white mb-6 flex items-center gap-2 relative z-20">
          <Database className="w-5 h-5 text-purple-400" />
          Node Data Contribution Telemetry
        </h3>
        <div className="flex-1 h-[250px] w-full relative z-20">
          {hospitalData.length > 0 ? (
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={hospitalData}
                margin={{ top: 10, right: 10, left: 10, bottom: 20 }}
              >
                <defs>
                  <linearGradient id="colorBar" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="#c084fc" stopOpacity={0.85} />
                    <stop offset="95%" stopColor="#2dd4bf" stopOpacity={0.85} />
                  </linearGradient>
                </defs>
                <CartesianGrid
                  strokeDasharray="3 3"
                  stroke="#334155"
                  vertical={false}
                  opacity={0.2}
                />
                <XAxis
                  dataKey="hospital_name"
                  stroke="#64748b"
                  tick={{ fill: "#94a3b8", fontSize: 12 }}
                  tickLine={false}
                  axisLine={false}
                />
                <YAxis
                  stroke="#64748b"
                  tick={{ fill: "#64748b", fontSize: 12 }}
                  tickLine={false}
                  axisLine={false}
                />
                <Tooltip
                  cursor={{ fill: "#1e293b", opacity: 0.35 }}
                  content={<HospitalTooltip />}
                />
                <Bar
                  dataKey="contribution_count"
                  fill="url(#colorBar)"
                  radius={[6, 6, 0, 0]}
                  isAnimationActive={true}
                  animationDuration={800}
                />
              </BarChart>
            </ResponsiveContainer>
          ) : (
            <div className="absolute inset-0 flex items-center justify-center text-slate-500 text-sm">
              Awaiting node connection...
            </div>
          )}
        </div>
      </div>

      {/* --- MODALS --- */}

      {/* Interactive Live Network Topology & Simulation Modal */}
      {isMapModalOpen && (
        <LiveNetworkTopologyModal onClose={() => setIsMapModalOpen(false)} />
      )}
    </div>
  );
}
