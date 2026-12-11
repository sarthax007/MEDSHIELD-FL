import { useEffect, useState } from "react";
import {
  ArrowLeft,
  Check,
  Lock,
  Network,
  Play,
  Square,
  Terminal,
  X,
} from "lucide-react";

export type TopologyNodeId =
  | "central"
  | "mumbai"
  | "pune"
  | "nanded"
  | "nagpur";

interface TopologyNodeOption {
  id: TopologyNodeId;
  name: string;
  selectorSubtitle: string;
  nodeCode: string;
  isCentral?: boolean;
  datapoints?: number;
  cx: number;
  cy: number;
  uplinkPath: string;
  downlinkPath: string;
}

const NODE_OPTIONS: TopologyNodeOption[] = [
  {
    id: "central",
    name: "VIT Medical Center (Central)",
    selectorSubtitle:
      "Central Aggregator • Flower SuperNode • View Full 4-Hospital Federation",
    nodeCode: "SUPERNODE",
    isCentral: true,
    cx: 500,
    cy: 145,
    uplinkPath: "",
    downlinkPath: "",
  },
  {
    id: "mumbai",
    name: "Mumbai Care Institute",
    selectorSubtitle: "Node A • Focused 1-to-1 Encrypted Tunnel",
    nodeCode: "Node A",
    datapoints: 294,
    cx: 165,
    cy: 290,
    uplinkPath: "M 205,235 Q 310,175 425,160",
    downlinkPath: "M 425,160 Q 310,175 205,235",
  },
  {
    id: "pune",
    name: "Pune City Hospital",
    selectorSubtitle: "Node B • Focused 1-to-1 Encrypted Tunnel",
    nodeCode: "Node B",
    datapoints: 246,
    cx: 390,
    cy: 355,
    uplinkPath: "M 405,290 Q 430,225 465,180",
    downlinkPath: "M 465,180 Q 430,225 405,290",
  },
  {
    id: "nanded",
    name: "Nanded General",
    selectorSubtitle: "Node C • Focused 1-to-1 Encrypted Tunnel",
    nodeCode: "Node C",
    datapoints: 201,
    cx: 635,
    cy: 355,
    uplinkPath: "M 615,290 Q 585,225 540,180",
    downlinkPath: "M 540,180 Q 585,225 615,290",
  },
  {
    id: "nagpur",
    name: "Nagpur Neuro Care Hospital",
    selectorSubtitle: "Node D • Focused 1-to-1 Encrypted Tunnel",
    nodeCode: "Node D",
    datapoints: 182,
    cx: 855,
    cy: 290,
    uplinkPath: "M 815,235 Q 695,175 580,160",
    downlinkPath: "M 580,160 Q 695,175 815,235",
  },
];

const CENTRAL_NODE = NODE_OPTIONS[0];
const HOSPITAL_NODES = NODE_OPTIONS.filter((n) => !n.isCentral);

interface SimulationStepMeta {
  phase: number;
  code: string;
  shortTitle: string;
  desc: string;
}

const SIMULATION_STEPS: SimulationStepMeta[] = [
  {
    phase: 1,
    code: "01",
    shortTitle: "Local Training",
    desc: "ViT-Base/16 on local 4-ch MRI",
  },
  {
    phase: 2,
    code: "02",
    shortTitle: "CKKS Encryption",
    desc: "TenSEAL ciphertext encoding",
  },
  {
    phase: 3,
    code: "03",
    shortTitle: "Ciphertext Upload",
    desc: "Encrypted ⟦∇W⟧ uplink",
  },
  {
    phase: 4,
    code: "04",
    shortTitle: "Blind FedAvg",
    desc: "Server aggregation (no keys)",
  },
  {
    phase: 5,
    code: "05",
    shortTitle: "Global Model Broadcast",
    desc: "⟦W_new⟧ return & local decrypt",
  },
];

function formatTimestamp(): string {
  return new Date().toTimeString().slice(0, 8);
}

function buildPhaseTelemetry(
  phase: number,
  selectedNodeId: TopologyNodeId | null,
): string {
  const ts = formatTimestamp();
  const nodeObj = NODE_OPTIONS.find((n) => n.id === selectedNodeId);
  const scopeLabel =
    selectedNodeId === "central" || !selectedNodeId
      ? "All 4 Hospital Nodes"
      : nodeObj?.name || "Hospital Node";

  switch (phase) {
    case 1:
      return `[${ts}] [${scopeLabel}] Phase 01: ViT-Base/16 training locally on 4-channel BraTS MRI (0 outbound bytes).`;
    case 2:
      return `[${ts}] [${scopeLabel}] Phase 02: TenSEAL CKKS encrypting ViT head gradients (poly_modulus=8192, scale=2^40)...`;
    case 3:
      return `[${ts}] [${scopeLabel}] Phase 03: Uploading encrypted ciphertext gradients ⟦∇W⟧ over TLS 1.3 tunnel to VIT Central.`;
    case 4:
      return `[${ts}] [VIT Central] Phase 04: Blind FedAvg executing ⟦W_new⟧ = Σ⟦W_i⟧ / N • 0 plaintext bytes exposed.`;
    case 5:
      return `[${ts}] [${scopeLabel}] Phase 05: Encrypted global model ⟦W_new⟧ broadcast complete • Decrypted locally ✓.`;
    default:
      return `[${ts}] [${scopeLabel}] Connected & Standby. Click "Start Simulation" to animate the 5-phase CKKS federated cycle.`;
  }
}

/* -------------------------------------------------------------------------- */
/* 1. Dashboard Card Mini-SVG Preview                                         */
/* -------------------------------------------------------------------------- */

export function LiveNetworkTopologyPreview({
  onMapClick,
}: {
  onMapClick: () => void;
}) {
  const bottomAnchors = [52, 136, 224, 308];
  const shortLabels = ["Mumbai", "Pune City", "Nanded", "Nagpur"];

  return (
    <div
      onClick={onMapClick}
      role="button"
      tabIndex={0}
      onKeyDown={(e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          onMapClick();
        }
      }}
      className="group relative w-full h-full min-h-[310px] rounded-xl border border-cyan-500/20 bg-[#08111F] overflow-hidden cursor-pointer transition-all duration-300 hover:border-[#38E8FF]/50 hover:shadow-[inset_0_0_32px_rgba(56,232,255,0.12)] flex flex-col justify-between p-3"
      style={{
        backgroundImage:
          "linear-gradient(to right, rgba(56,232,255,0.05) 1px, transparent 1px), linear-gradient(to bottom, rgba(56,232,255,0.05) 1px, transparent 1px)",
        backgroundSize: "24px 24px",
      }}
    >
      {/* Top Status Pill */}
      <div className="flex items-center justify-between text-[11px] font-mono z-10">
        <span className="inline-flex items-center gap-1.5 text-[#38E8FF]">
          <span className="w-2 h-2 rounded-full bg-[#38E8FF] animate-pulse" />
          VIT Central Hub
        </span>
        <span className="inline-flex items-center gap-1 text-[#2EE59D] bg-[#2EE59D]/10 border border-[#2EE59D]/30 px-2 py-0.5 rounded-full">
          <Lock className="w-2.5 h-2.5" />
          CKKS Active
        </span>
      </div>

      {/* Inline Animated Mini-SVG Topology */}
      <svg
        viewBox="0 0 360 220"
        className="w-full h-[210px] select-none overflow-visible"
        aria-label="Live Network Topology Preview"
      >
        <defs>
          <radialGradient id="previewGlow" cx="50%" cy="22%" r="55%">
            <stop offset="0%" stopColor="#38E8FF" stopOpacity="0.22" />
            <stop offset="100%" stopColor="#08111F" stopOpacity="0" />
          </radialGradient>
        </defs>

        <rect width="360" height="220" fill="url(#previewGlow)" />

        {/* Curved Dashed Tunnels directly touching port coordinates */}
        {bottomAnchors.map((x, idx) => {
          const upPath = `M ${x - 4},166 C ${x - 4},110 176,110 176,56`;
          const downPath = `M 184,56 C 184,110 ${x + 4},110 ${x + 4},166`;
          return (
            <g key={`preview-tunnel-${idx}`}>
              <path
                d={upPath}
                fill="none"
                stroke="#2EE59D"
                strokeWidth="1.4"
                strokeDasharray="4 4"
                strokeOpacity="0.65"
              />
              <path
                d={downPath}
                fill="none"
                stroke="#38E8FF"
                strokeWidth="1.4"
                strokeDasharray="4 4"
                strokeOpacity="0.55"
              />
              <circle r="2.4" fill="#2EE59D">
                <animateMotion
                  dur={`${2.4 + idx * 0.3}s`}
                  repeatCount="indefinite"
                  path={upPath}
                />
              </circle>
              <circle r="2.2" fill="#38E8FF">
                <animateMotion
                  dur={`${2.7 + idx * 0.25}s`}
                  repeatCount="indefinite"
                  path={downPath}
                />
              </circle>
            </g>
          );
        })}

        {/* Central Hub Node */}
        <g transform="translate(180, 36)">
          <rect
            x="-76"
            y="-20"
            width="152"
            height="40"
            rx="10"
            fill="#112238"
            fillOpacity="0.95"
            stroke="#38E8FF"
            strokeWidth="1.5"
          />
          <circle cx="-56" cy="0" r="8" fill="#38E8FF" fillOpacity="0.18" />
          <text
            x="-56"
            y="4"
            textAnchor="middle"
            fill="#38E8FF"
            fontSize="11"
            fontWeight="700"
          >
            Σ
          </text>
          <text
            x="10"
            y="-2"
            textAnchor="middle"
            fill="#F0F7FF"
            fontSize="11.5"
            fontWeight="700"
          >
            VIT Medical Center
          </text>
          <text
            x="10"
            y="12"
            textAnchor="middle"
            fill="#38E8FF"
            fontSize="8.8"
            fontFamily="monospace"
          >
            Blind FedAvg • ⟦W_new⟧
          </text>
        </g>

        {/* 4 Hospital Nodes */}
        {bottomAnchors.map((x, idx) => (
          <g key={`preview-node-${idx}`} transform={`translate(${x}, 184)`}>
            <rect
              x="-38"
              y="-19"
              width="76"
              height="38"
              rx="8"
              fill="#112238"
              fillOpacity="0.92"
              stroke="#2EE59D"
              strokeOpacity="0.65"
              strokeWidth="1.2"
            />
            <circle cx="-24" cy="-5" r="3" fill="#2EE59D">
              <animate
                attributeName="opacity"
                values="1;0.35;1"
                dur="2s"
                repeatCount="indefinite"
              />
            </circle>
            <text
              x="4"
              y="-2"
              textAnchor="middle"
              fill="#F0F7FF"
              fontSize="9.5"
              fontWeight="600"
            >
              {shortLabels[idx]}
            </text>
            <text
              x="0"
              y="11"
              textAnchor="middle"
              fill="#94A3B8"
              fontSize="7.8"
              fontFamily="monospace"
            >
              ViT • CKKS
            </text>
          </g>
        ))}
      </svg>

      {/* Clean Non-Colliding Footer */}
      <div className="flex items-center justify-between gap-2 text-xs font-mono pt-2 border-t border-slate-800/80 z-10">
        <span className="text-slate-400 whitespace-nowrap shrink-0">
          4 Active Nodes
        </span>
        <span className="text-[#38E8FF] whitespace-nowrap truncate group-hover:translate-x-0.5 transition-transform">
          Click to launch Interactive Topology & Simulation →
        </span>
      </div>
    </div>
  );
}

/* -------------------------------------------------------------------------- */
/* 2. Full-Screen 2-Step Interactive Topology & Simulation Modal              */
/* -------------------------------------------------------------------------- */

export function LiveNetworkTopologyModal({
  onClose,
}: {
  onClose: () => void;
}) {
  // Step 1: selectedNode === null (5-Node Selection Hub)
  // Step 2: selectedNode !== null (Full-Width Simulation View)
  const [selectedNode, setSelectedNode] = useState<TopologyNodeId | null>(null);
  const [isSimulating, setIsSimulating] = useState(false);
  const [activePhase, setActivePhase] = useState<number>(0);
  const [telemetryLine, setTelemetryLine] = useState<string>(
    buildPhaseTelemetry(0, null),
  );

  useEffect(() => {
    if (!isSimulating || !selectedNode) {
      return;
    }

    const timer = setInterval(() => {
      setActivePhase((prev) => {
        const next = prev >= 5 || prev === 0 ? 1 : prev + 1;
        setTelemetryLine(buildPhaseTelemetry(next, selectedNode));
        return next;
      });
    }, 2200);

    return () => clearInterval(timer);
  }, [isSimulating, selectedNode]);

  const handleSelectNode = (nodeId: TopologyNodeId) => {
    setSelectedNode(nodeId);
    setIsSimulating(false);
    setActivePhase(0);
    setTelemetryLine(buildPhaseTelemetry(0, nodeId));
  };

  const handleBackToNodes = () => {
    setIsSimulating(false);
    setActivePhase(0);
    setSelectedNode(null);
  };

  const handleStartSimulation = () => {
    setIsSimulating(true);
    setActivePhase(1);
    setTelemetryLine(buildPhaseTelemetry(1, selectedNode));
  };

  const handleEndSimulation = () => {
    setIsSimulating(false);
    setActivePhase(0);
    setTelemetryLine(
      `[${formatTimestamp()}] [SYSTEM] Simulation stopped. Federation returned to Standby.`,
    );
  };

  const activeStepMeta = SIMULATION_STEPS.find((s) => s.phase === activePhase);
  const selectedHospital = HOSPITAL_NODES.find((h) => h.id === selectedNode);

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center p-3 md:p-5 bg-slate-950/90 backdrop-blur-sm">
      <div
        className="relative w-full max-w-[1360px] h-[92vh] flex flex-col rounded-2xl border border-[#38E8FF]/30 shadow-[0_0_60px_rgba(56,232,255,0.16)] overflow-hidden text-[#F0F7FF]"
        style={{
          backgroundColor: "#08111F",
          backgroundImage:
            "linear-gradient(to right, rgba(56,232,255,0.045) 1px, transparent 1px), linear-gradient(to bottom, rgba(56,232,255,0.045) 1px, transparent 1px)",
          backgroundSize: "32px 32px",
        }}
      >
        {selectedNode === null ? (
          /* ================================================================ */
          /* STEP 1: Full-Screen 5-Node Selection Hub                         */
          /* ================================================================ */
          <div className="flex-1 flex flex-col justify-between p-6 md:p-8 overflow-y-auto">
            {/* Step 1 Header */}
            <div className="flex items-start justify-between gap-4">
              <div>
                <div className="flex items-center gap-3">
                  <Network className="w-7 h-7 text-[#38E8FF]" />
                  <h2 className="text-2xl md:text-3xl font-bold tracking-tight text-[#F0F7FF]">
                    MedShield-FL: Live Network Topology
                  </h2>
                </div>
                <p className="text-sm text-slate-400 mt-1.5">
                  Select a node to inspect live CKKS homomorphic encryption &
                  federated aggregation
                </p>
              </div>
              <button
                type="button"
                onClick={onClose}
                aria-label="Close topology modal"
                className="p-2.5 rounded-xl bg-slate-800/80 text-slate-400 hover:text-white hover:bg-slate-700 border border-slate-700/60 transition-colors cursor-pointer"
              >
                <X className="w-5 h-5" />
              </button>
            </div>

            {/* 5 Large Sleek Dark-Glass Cards */}
            <div className="my-auto py-6 space-y-6">
              {/* Featured Top Card: VIT Medical Center (Central) */}
              <button
                type="button"
                onClick={() => handleSelectNode("central")}
                className="group w-full text-left rounded-2xl bg-[#112238]/80 backdrop-blur-md border border-[#38E8FF]/45 hover:border-[#38E8FF] p-6 md:p-7 transition-all duration-300 hover:-translate-y-1 shadow-[0_0_30px_rgba(56,232,255,0.1)] hover:shadow-[0_0_45px_rgba(56,232,255,0.28)] cursor-pointer relative overflow-hidden"
              >
                <div className="absolute -right-12 -top-12 w-56 h-56 rounded-full bg-[#38E8FF]/10 blur-3xl pointer-events-none" />
                <div className="flex flex-col md:flex-row md:items-center justify-between gap-5 relative z-10">
                  <div className="flex items-center gap-5">
                    <div className="relative w-16 h-16 rounded-2xl bg-[#38E8FF]/12 border border-[#38E8FF]/50 flex items-center justify-center shrink-0">
                      <span className="text-3xl font-bold text-[#38E8FF]">
                        Σ
                      </span>
                    </div>
                    <div>
                      <div className="flex flex-wrap items-center gap-2.5">
                        <span className="text-xs font-mono uppercase tracking-wider text-[#38E8FF]">
                          Central Aggregator Hub
                        </span>
                        <span className="inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full text-[11px] font-mono bg-[#2EE59D]/15 border border-[#2EE59D]/40 text-[#2EE59D]">
                          <span className="w-1.5 h-1.5 rounded-full bg-[#2EE59D] animate-pulse" />
                          Online • CKKS Ready
                        </span>
                      </div>
                      <h3 className="text-xl md:text-2xl font-bold text-[#F0F7FF] mt-1">
                        {CENTRAL_NODE.name}
                      </h3>
                      <p className="text-sm text-slate-300 mt-1">
                        {CENTRAL_NODE.selectorSubtitle}
                      </p>
                    </div>
                  </div>

                  <div className="flex items-center gap-2 text-sm font-mono text-[#38E8FF] shrink-0 group-hover:translate-x-1 transition-transform">
                    <span>Launch Full Federation</span>
                    <span>→</span>
                  </div>
                </div>
              </button>

              {/* 4 Hospital Cards Grid */}
              <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-5">
                {HOSPITAL_NODES.map((hospital) => (
                  <button
                    key={hospital.id}
                    type="button"
                    onClick={() => handleSelectNode(hospital.id)}
                    className="group text-left rounded-2xl bg-[#112238]/75 backdrop-blur-md border border-[#2EE59D]/35 hover:border-[#2EE59D] p-5 transition-all duration-300 hover:-translate-y-1 shadow-[0_0_20px_rgba(46,229,157,0.07)] hover:shadow-[0_0_35px_rgba(46,229,157,0.24)] cursor-pointer flex flex-col justify-between gap-4 relative overflow-hidden"
                  >
                    <div className="absolute -right-8 -bottom-8 w-32 h-32 rounded-full bg-[#2EE59D]/10 blur-2xl pointer-events-none" />
                    <div className="relative z-10">
                      <div className="flex items-center justify-between gap-2 mb-3">
                        <div className="w-11 h-11 rounded-xl bg-[#2EE59D]/12 border border-[#2EE59D]/45 flex items-center justify-center text-[#2EE59D]">
                          <HospitalCrossIcon className="w-5 h-5" />
                        </div>
                        <span className="inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full text-[11px] font-mono bg-[#2EE59D]/12 border border-[#2EE59D]/35 text-[#2EE59D]">
                          <span className="w-1.5 h-1.5 rounded-full bg-[#2EE59D] animate-pulse" />
                          Online • CKKS Ready
                        </span>
                      </div>

                      <h4 className="text-base font-bold text-[#F0F7FF] leading-snug">
                        {hospital.name}
                      </h4>
                      <p className="text-xs text-slate-400 font-mono mt-1.5">
                        {hospital.selectorSubtitle}
                      </p>
                    </div>

                    <div className="flex items-center justify-between pt-3 border-t border-slate-800/80 text-xs font-mono relative z-10">
                      <span className="text-slate-400">
                        {hospital.datapoints} BraTS Scans
                      </span>
                      <span className="text-[#2EE59D] group-hover:translate-x-0.5 transition-transform">
                        Inspect Tunnel →
                      </span>
                    </div>
                  </button>
                ))}
              </div>
            </div>

            {/* Step 1 Subtle Footer */}
            <div className="flex items-center justify-between text-xs font-mono text-slate-400 border-t border-slate-800/80 pt-3">
              <span>
                Zero Raw Data Transfer • TenSEAL CKKS Ring-LWE (N = 8192)
              </span>
              <span>Select any node card above to enter live simulation</span>
            </div>
          </div>
        ) : (
          /* ================================================================ */
          /* STEP 2: Full-Width High-Res Topology + Live SVG Overlay          */
          /* ================================================================ */
          <>
            {/* Top Bar */}
            <div className="flex flex-wrap items-center justify-between gap-3 px-5 py-3.5 bg-[#112238]/85 backdrop-blur-md border-b border-cyan-500/20">
              <div className="flex items-center gap-3">
                <button
                  type="button"
                  onClick={handleBackToNodes}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl bg-slate-800/85 hover:bg-slate-700 text-xs font-mono text-slate-200 border border-slate-700 transition-colors cursor-pointer"
                >
                  <ArrowLeft className="w-3.5 h-3.5" />
                  Back to Nodes
                </button>
                <div className="h-5 w-px bg-slate-700/70 hidden sm:block" />
                <h2 className="text-base md:text-lg font-bold tracking-tight text-[#F0F7FF]">
                  {selectedNode === "central"
                    ? "VIT Medical Center — Full Federation"
                    : `${selectedHospital?.name ?? "Hospital"} ↔ VIT Central`}
                </h2>
              </div>

              <div className="flex flex-wrap items-center gap-2.5">
                <span
                  className={`inline-flex items-center gap-1.5 px-3 py-1 rounded-full text-xs font-mono border ${
                    isSimulating
                      ? "bg-[#38E8FF]/15 border-[#38E8FF]/45 text-[#38E8FF]"
                      : "bg-slate-800/80 border-slate-600/50 text-slate-300"
                  }`}
                >
                  <span
                    className={`w-2 h-2 rounded-full ${
                      isSimulating
                        ? "bg-[#2EE59D] animate-pulse"
                        : "bg-slate-400"
                    }`}
                  />
                  {isSimulating && activeStepMeta
                    ? `Phase ${activeStepMeta.code}: ${activeStepMeta.shortTitle}`
                    : "Standby"}
                </span>

                <button
                  type="button"
                  onClick={handleStartSimulation}
                  disabled={isSimulating}
                  className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-xl text-xs font-semibold bg-[#2EE59D]/20 hover:bg-[#2EE59D]/30 text-[#2EE59D] border border-[#2EE59D]/50 shadow-[0_0_20px_rgba(46,229,157,0.2)] transition-all cursor-pointer disabled:opacity-45 disabled:cursor-not-allowed"
                >
                  <Play className="w-3.5 h-3.5 fill-current" />
                  Start Simulation
                </button>

                <button
                  type="button"
                  onClick={handleEndSimulation}
                  disabled={!isSimulating}
                  className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-xl text-xs font-semibold bg-rose-500/10 hover:bg-rose-500/20 text-rose-300 border border-rose-500/35 transition-all cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed"
                >
                  <Square className="w-3 h-3 fill-current" />
                  End Simulation
                </button>

                <button
                  type="button"
                  onClick={onClose}
                  aria-label="Close topology modal"
                  className="p-1.5 rounded-xl bg-slate-800/80 text-slate-400 hover:text-white hover:bg-slate-700 border border-slate-700/60 transition-colors cursor-pointer"
                >
                  <X className="w-5 h-5" />
                </button>
              </div>
            </div>

            {/* Horizontal 5-Phase Cycle Status Stepper Bar */}
            <CycleStatusStepper
              activePhase={activePhase}
              isSimulating={isSimulating}
            />

            {/* Base High-Res Topology Image + Aligned SVG Overlay */}
            <div className="flex-1 flex items-center justify-center px-4 py-2 md:px-5 overflow-hidden min-h-0">
              <TopologyImageOverlay
                selectedNode={selectedNode}
                activePhase={activePhase}
              />
            </div>

            {/* Bottom Telemetry Footer (Full-Width Readable Log) & Compact Legend */}
            <div className="px-5 py-2.5 bg-[#112238]/85 backdrop-blur-md border-t border-cyan-500/20 flex flex-col gap-2">
              <div className="flex items-center gap-2.5 w-full flex-1 min-w-0 bg-slate-950/80 border border-slate-800 rounded-xl px-4 py-2 font-mono text-xs md:text-sm">
                <Terminal className="w-4 h-4 text-[#2EE59D] shrink-0" />
                <p className="text-[#2EE59D] break-words leading-snug">
                  {telemetryLine}
                </p>
              </div>

              <div className="flex flex-wrap items-center justify-end gap-5 text-xs font-mono text-slate-300">
                <span className="inline-flex items-center gap-1.5">
                  <span className="w-2.5 h-2.5 rounded-full bg-[#38E8FF]" />
                  Central Aggregator
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <span className="w-2.5 h-2.5 rounded-full bg-[#2EE59D]" />
                  Active Hospital Node
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <span className="w-4 border-t-2 border-dashed border-[#2EE59D]" />
                  Encrypted Gradients (Uplink)
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <span className="w-4 border-t-2 border-dashed border-[#38E8FF]" />
                  Global Model Update (Downlink)
                </span>
              </div>
            </div>
          </>
        )}
      </div>
    </div>
  );
}

/* -------------------------------------------------------------------------- */
/* High-Res Topology Image + Exact Aligned Live SVG Overlay (1000 x 500)      */
/* -------------------------------------------------------------------------- */

function TopologyImageOverlay({
  selectedNode,
  activePhase,
}: {
  selectedNode: TopologyNodeId;
  activePhase: number;
}) {
  const activeHospitals =
    selectedNode === "central"
      ? HOSPITAL_NODES
      : HOSPITAL_NODES.filter((h) => h.id === selectedNode);

  const focusedHospital =
    selectedNode !== "central"
      ? HOSPITAL_NODES.find((h) => h.id === selectedNode)
      : null;

  const isTraining = activePhase === 1;
  const isEncrypting = activePhase === 2;
  const isUploading = activePhase === 3;
  const isAggregating = activePhase === 4;
  const isBroadcasting = activePhase === 5;

  return (
    <div className="relative w-full aspect-[2/1] max-h-[500px] mx-auto overflow-hidden rounded-xl border border-cyan-500/20 bg-[#08111F] shadow-[0_0_40px_rgba(8,17,31,0.9)]">
      {/* High-Resolution Base Visual Layer */}
      <img
        src="/medshield-topology.png"
        alt="MedShield-FL Live Network Topology"
        className="object-contain w-full h-full select-none"
        draggable={false}
        onError={(e) => {
          const img = e.currentTarget;
          if (!img.dataset.fallbackTried) {
            img.dataset.fallbackTried = "1";
            img.src = "/medshield-topology.jpg";
          }
        }}
      />

      {/* Exact-Aligned Transparent SVG Overlay (1000 x 500) */}
      <svg
        viewBox="0 0 1000 500"
        preserveAspectRatio="xMidYMid meet"
        className="absolute inset-0 w-full h-full pointer-events-none"
        aria-label="Live Simulation Overlay"
      >
        <defs>
          {/* Gaussian Glow Filters for Packets & Halos */}
          <filter
            id="glowEmerald"
            x="-60%"
            y="-60%"
            width="220%"
            height="220%"
          >
            <feGaussianBlur stdDeviation="5" result="blur" />
            <feMerge>
              <feMergeNode in="blur" />
              <feMergeNode in="SourceGraphic" />
            </feMerge>
          </filter>

          <filter id="glowCyan" x="-60%" y="-60%" width="220%" height="220%">
            <feGaussianBlur stdDeviation="5.5" result="blur" />
            <feMerge>
              <feMergeNode in="blur" />
              <feMergeNode in="SourceGraphic" />
            </feMerge>
          </filter>

          {/* Soft Radial Halos */}
          <radialGradient id="cyanRadialHalo" cx="50%" cy="50%" r="50%">
            <stop offset="0%" stopColor="#38E8FF" stopOpacity="0.45" />
            <stop offset="65%" stopColor="#38E8FF" stopOpacity="0.12" />
            <stop offset="100%" stopColor="#38E8FF" stopOpacity="0" />
          </radialGradient>

          <radialGradient id="emeraldRadialHalo" cx="50%" cy="50%" r="50%">
            <stop offset="0%" stopColor="#2EE59D" stopOpacity="0.45" />
            <stop offset="65%" stopColor="#2EE59D" stopOpacity="0.12" />
            <stop offset="100%" stopColor="#2EE59D" stopOpacity="0" />
          </radialGradient>

          {/* Spotlight Feather & Mask for Individual Hospital Focus View */}
          <filter
            id="spotlightFeather"
            x="-30%"
            y="-30%"
            width="160%"
            height="160%"
          >
            <feGaussianBlur stdDeviation="18" />
          </filter>

          {focusedHospital && (
            <mask id="focusSpotlightMask">
              <rect width="1000" height="500" fill="white" />
              <g filter="url(#spotlightFeather)">
                {/* Keep VIT Central Hub brightly illuminated */}
                <ellipse cx="500" cy="115" rx="225" ry="105" fill="black" />
                {/* Keep Selected Hospital brightly illuminated */}
                <ellipse
                  cx={focusedHospital.cx}
                  cy={focusedHospital.cy + 15}
                  rx="145"
                  ry="125"
                  fill="black"
                />
                {/* Keep Connecting Tunnel brightly illuminated */}
                <path
                  d={focusedHospital.uplinkPath}
                  stroke="black"
                  strokeWidth="85"
                  strokeLinecap="round"
                  fill="none"
                />
              </g>
            </mask>
          )}
        </defs>

        {/* Spotlight Dimming Overlay when Single Hospital Is Selected */}
        {focusedHospital && (
          <rect
            width="1000"
            height="500"
            fill="#08111F"
            fillOpacity="0.90"
            mask="url(#focusSpotlightMask)"
          />
        )}

        {/* Ambient Standby Breathing Glow Dots (Always Active) */}
        <g>
          <circle
            cx="500"
            cy="145"
            r="6"
            fill="#38E8FF"
            filter="url(#glowCyan)"
          >
            <animate
              attributeName="opacity"
              values="0.95;0.35;0.95"
              dur="2.4s"
              repeatCount="indefinite"
            />
          </circle>
          {activeHospitals.map((h) => (
            <circle
              key={`ambient-${h.id}`}
              cx={h.cx}
              cy={h.cy}
              r="5"
              fill="#2EE59D"
              filter="url(#glowEmerald)"
            >
              <animate
                attributeName="opacity"
                values="0.95;0.35;0.95"
                dur="2.2s"
                repeatCount="indefinite"
              />
            </circle>
          ))}
        </g>

        {/* Phase 1: Local ViT Training — Pulsing Cyan Halos + Spinning Scanner Rings */}
        {isTraining &&
          activeHospitals.map((h) => (
            <g key={`phase1-${h.id}`}>
              <circle cx={h.cx} cy={h.cy} r="72" fill="url(#cyanRadialHalo)">
                <animate
                  attributeName="r"
                  values="58;76;58"
                  dur="1.6s"
                  repeatCount="indefinite"
                />
              </circle>
              <circle
                cx={h.cx}
                cy={h.cy}
                r="46"
                fill="none"
                stroke="#38E8FF"
                strokeWidth="2"
                strokeDasharray="10 8"
                strokeOpacity="0.85"
                filter="url(#glowCyan)"
              >
                <animateTransform
                  attributeName="transform"
                  type="rotate"
                  from={`0 ${h.cx} ${h.cy}`}
                  to={`360 ${h.cx} ${h.cy}`}
                  dur="4s"
                  repeatCount="indefinite"
                />
              </circle>
            </g>
          ))}

        {/* Phase 2: CKKS Encryption — Neon-Emerald Padlock / Shield Energy Ripples */}
        {isEncrypting &&
          activeHospitals.map((h) => (
            <g key={`phase2-${h.id}`}>
              <circle
                cx={h.cx + 28}
                cy={h.cy + 12}
                r="64"
                fill="url(#emeraldRadialHalo)"
              />
              <circle
                cx={h.cx + 28}
                cy={h.cy + 12}
                r="24"
                fill="none"
                stroke="#2EE59D"
                strokeWidth="2"
                filter="url(#glowEmerald)"
              >
                <animate
                  attributeName="r"
                  values="18;54"
                  dur="1.4s"
                  repeatCount="indefinite"
                />
                <animate
                  attributeName="opacity"
                  values="0.95;0"
                  dur="1.4s"
                  repeatCount="indefinite"
                />
              </circle>
              <circle
                cx={h.cx + 28}
                cy={h.cy + 12}
                r="14"
                fill="#08111F"
                fillOpacity="0.85"
                stroke="#2EE59D"
                strokeWidth="1.8"
              />
              <text
                x={h.cx + 28}
                y={h.cy + 17}
                textAnchor="middle"
                fill="#2EE59D"
                fontSize="13"
                fontWeight="700"
              >
                🔒
              </text>
            </g>
          ))}

        {/* Phase 3: Ciphertext Upload ⟦∇W⟧ — Glowing Emerald Comet Orbs Upward */}
        {isUploading &&
          activeHospitals.map((h, idx) => (
            <g key={`phase3-${h.id}`}>
              <path
                d={h.uplinkPath}
                fill="none"
                stroke="#2EE59D"
                strokeWidth="3"
                strokeOpacity="0.6"
                filter="url(#glowEmerald)"
              />
              {/* Lead Orb */}
              <circle r="7" fill="#2EE59D" filter="url(#glowEmerald)">
                <animateMotion
                  dur="1.5s"
                  begin={`${idx * 0.15}s`}
                  repeatCount="indefinite"
                  path={h.uplinkPath}
                />
              </circle>
              {/* Trailing Comet Dots */}
              <circle
                r="4.5"
                fill="#2EE59D"
                fillOpacity="0.7"
                filter="url(#glowEmerald)"
              >
                <animateMotion
                  dur="1.5s"
                  begin={`${idx * 0.15 + 0.12}s`}
                  repeatCount="indefinite"
                  path={h.uplinkPath}
                />
              </circle>
              <circle r="2.8" fill="#A7F3D0" fillOpacity="0.55">
                <animateMotion
                  dur="1.5s"
                  begin={`${idx * 0.15 + 0.24}s`}
                  repeatCount="indefinite"
                  path={h.uplinkPath}
                />
              </circle>
            </g>
          ))}

        {/* Phase 4: Blind FedAvg Aggregation — Rotating Cyan Holographic Ring & Ripples */}
        {isAggregating && (
          <g>
            <circle cx="500" cy="120" r="88" fill="url(#cyanRadialHalo)">
              <animate
                attributeName="r"
                values="72;96;72"
                dur="1.5s"
                repeatCount="indefinite"
              />
            </circle>
            {/* Expanding Ripple Waves */}
            <circle
              cx="500"
              cy="120"
              r="30"
              fill="none"
              stroke="#38E8FF"
              strokeWidth="2.2"
              filter="url(#glowCyan)"
            >
              <animate
                attributeName="r"
                values="28;86"
                dur="1.6s"
                repeatCount="indefinite"
              />
              <animate
                attributeName="opacity"
                values="0.9;0"
                dur="1.6s"
                repeatCount="indefinite"
              />
            </circle>
            {/* Rotating Sigma Ring around (500, 95) */}
            <circle
              cx="500"
              cy="95"
              r="36"
              fill="none"
              stroke="#38E8FF"
              strokeWidth="2.6"
              strokeDasharray="14 8"
              filter="url(#glowCyan)"
            >
              <animateTransform
                attributeName="transform"
                type="rotate"
                from="0 500 95"
                to="360 500 95"
                dur="2.8s"
                repeatCount="indefinite"
              />
            </circle>
          </g>
        )}

        {/* Phase 5: Global Model Broadcast ⟦W_new⟧ — Glowing Cyan Orbs Downward + Decrypted Pulse */}
        {isBroadcasting &&
          activeHospitals.map((h, idx) => (
            <g key={`phase5-${h.id}`}>
              <path
                d={h.downlinkPath}
                fill="none"
                stroke="#38E8FF"
                strokeWidth="3"
                strokeOpacity="0.6"
                filter="url(#glowCyan)"
              />
              {/* Lead Orb */}
              <circle r="7" fill="#38E8FF" filter="url(#glowCyan)">
                <animateMotion
                  dur="1.5s"
                  begin={`${idx * 0.15}s`}
                  repeatCount="indefinite"
                  path={h.downlinkPath}
                />
              </circle>
              {/* Trailing Comet Dots */}
              <circle
                r="4.5"
                fill="#38E8FF"
                fillOpacity="0.7"
                filter="url(#glowCyan)"
              >
                <animateMotion
                  dur="1.5s"
                  begin={`${idx * 0.15 + 0.12}s`}
                  repeatCount="indefinite"
                  path={h.downlinkPath}
                />
              </circle>
              <circle r="2.8" fill="#BAE6FD" fillOpacity="0.55">
                <animateMotion
                  dur="1.5s"
                  begin={`${idx * 0.15 + 0.24}s`}
                  repeatCount="indefinite"
                  path={h.downlinkPath}
                />
              </circle>

              {/* Brief "Decrypted Locally ✓" Emerald Flash on Arrival */}
              <g transform={`translate(${h.cx}, ${h.cy - 54})`}>
                <rect
                  x="-72"
                  y="-13"
                  width="144"
                  height="24"
                  rx="12"
                  fill="#08111F"
                  fillOpacity="0.92"
                  stroke="#2EE59D"
                  strokeWidth="1.4"
                  filter="url(#glowEmerald)"
                />
                <text
                  textAnchor="middle"
                  y="3"
                  fill="#2EE59D"
                  fontSize="11"
                  fontFamily="monospace"
                  fontWeight="700"
                >
                  Decrypted Locally ✓
                </text>
                <animate
                  attributeName="opacity"
                  values="0.25;1;0.25"
                  dur="1.5s"
                  repeatCount="indefinite"
                />
              </g>
            </g>
          ))}
      </svg>
    </div>
  );
}

function CycleStatusStepper({
  activePhase,
  isSimulating,
}: {
  activePhase: number;
  isSimulating: boolean;
}) {
  const progressPct =
    isSimulating && activePhase > 0 ? ((activePhase - 1) / 4) * 100 : 0;

  return (
    <div className="px-5 pt-3 pb-1.5 bg-[#08111F]/65 border-b border-cyan-500/10 shrink-0">
      <div className="flex items-center justify-between mb-2">
        <span className="text-[11px] font-mono uppercase tracking-widest text-slate-400">
          5-Phase Cycle Status
        </span>
        <span className="text-[11px] font-mono text-slate-400">
          {isSimulating && activePhase > 0
            ? `Step ${activePhase} of 5 Active`
            : "Awaiting Simulation Start"}
        </span>
      </div>

      <div className="relative">
        {/* Horizontal Connector Line Track (Desktop) */}
        <div className="hidden lg:block absolute top-1/2 left-[10%] right-[10%] h-0.5 -translate-y-1/2 bg-slate-800/90 z-0 overflow-hidden rounded-full">
          <div
            className="h-full bg-gradient-to-r from-[#2EE59D] to-[#38E8FF] transition-all duration-700 ease-out"
            style={{ width: `${progressPct}%` }}
          />
        </div>

        {/* 5 Step Cards */}
        <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-2.5 relative z-10">
          {SIMULATION_STEPS.map((step) => {
            const isActive = isSimulating && activePhase === step.phase;
            const isCompleted =
              isSimulating && activePhase > 0 && step.phase < activePhase;
            const isEmeraldPhase = step.phase === 2 || step.phase === 3;

            return (
              <div
                key={step.code}
                className={`relative rounded-xl border px-3 py-2 backdrop-blur-md transition-all duration-300 ${
                  isActive
                    ? isEmeraldPhase
                      ? "bg-[#112238]/95 border-[#2EE59D] shadow-[0_0_22px_rgba(46,229,157,0.3)]"
                      : "bg-[#112238]/95 border-[#38E8FF] shadow-[0_0_22px_rgba(56,232,255,0.3)]"
                    : isCompleted
                      ? "bg-[#112238]/85 border-[#2EE59D]/55"
                      : "bg-slate-900/60 border-slate-800 text-slate-400"
                }`}
              >
                {isActive && (
                  <div
                    className={`absolute inset-0 rounded-xl pointer-events-none ${
                      isEmeraldPhase
                        ? "bg-[#2EE59D]/8"
                        : "bg-[#38E8FF]/8"
                    }`}
                  />
                )}

                <div className="flex items-center justify-between gap-1.5 relative z-10">
                  <span
                    className={`inline-flex items-center gap-1 text-xs font-mono font-bold ${
                      isActive
                        ? isEmeraldPhase
                          ? "text-[#2EE59D]"
                          : "text-[#38E8FF]"
                        : isCompleted
                          ? "text-[#2EE59D]"
                          : "text-slate-400"
                    }`}
                  >
                    {step.code}
                    {isCompleted && (
                      <Check className="w-3.5 h-3.5 text-[#2EE59D] stroke-[2.75]" />
                    )}
                  </span>

                  {isActive ? (
                    <span
                      className={`inline-flex items-center gap-1 px-1.5 py-0.5 rounded-full text-[9px] font-mono font-bold uppercase tracking-wider ${
                        isEmeraldPhase
                          ? "bg-[#2EE59D]/20 text-[#2EE59D]"
                          : "bg-[#38E8FF]/20 text-[#38E8FF]"
                      }`}
                    >
                      <span
                        className={`w-1.5 h-1.5 rounded-full animate-pulse ${
                          isEmeraldPhase ? "bg-[#2EE59D]" : "bg-[#38E8FF]"
                        }`}
                      />
                      IN PROGRESS
                    </span>
                  ) : isCompleted ? (
                    <span className="text-[10px] font-mono text-[#2EE59D]">
                      Done
                    </span>
                  ) : (
                    <span className="text-[10px] font-mono text-slate-500">
                      Ready
                    </span>
                  )}
                </div>

                <p
                  className={`text-xs font-semibold mt-1 truncate relative z-10 ${
                    isActive || isCompleted
                      ? "text-[#F0F7FF]"
                      : "text-slate-300"
                  }`}
                >
                  {step.shortTitle}
                </p>
                <p className="text-[10px] text-slate-400 truncate relative z-10">
                  {step.desc}
                </p>
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
}

function HospitalCrossIcon({ className }: { className?: string }) {
  return (
    <svg
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="2"
      strokeLinecap="round"
      strokeLinejoin="round"
      className={className}
      aria-hidden="true"
    >
      <rect x="3" y="3" width="18" height="18" rx="4" />
      <path d="M12 8v8" />
      <path d="M8 12h8" />
    </svg>
  );
}
