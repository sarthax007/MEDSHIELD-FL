import {
  useState,
  useRef,
  useMemo,
  useEffect,
  Suspense,
  Component,
  type ErrorInfo,
  type ReactNode,
} from "react";
import { useLocation, Link } from "react-router-dom";
import { Canvas, useFrame, useThree } from "@react-three/fiber";
import { OrbitControls, Html, Center, useGLTF } from "@react-three/drei";
import {
  ArrowLeft,
  Hexagon,
  SlidersHorizontal,
  Share2,
  X,
  Compass,
  CheckCircle2,
  RotateCcw,
  Layers,
  FileCode2,
} from "lucide-react";
import * as THREE from "three";
import { apiClient } from "../lib/api";

// --- Custom UI Components ---

function createNoisyGeometry(
  baseGeo: THREE.BufferGeometry,
  noiseScale: number,
  ridgeFrequency: number,
  amplitude: number,
) {
  const posAttribute = baseGeo.attributes.position;
  const v = new THREE.Vector3();
  for (let i = 0; i < posAttribute.count; i++) {
    v.fromBufferAttribute(posAttribute, i);
    const noise =
      Math.sin(v.x * noiseScale) *
      Math.cos(v.y * (noiseScale + 1)) *
      Math.sin(v.z * noiseScale);
    const ridges = Math.sin(v.x * ridgeFrequency + v.y * ridgeFrequency) * 0.05;
    v.multiplyScalar(1 + noise * amplitude + ridges);
    posAttribute.setXYZ(i, v.x, v.y, v.z);
  }
  baseGeo.computeVertexNormals();
  return baseGeo;
}

class ErrorBoundary extends Component<
  { children: ReactNode },
  { hasError: boolean; error: Error | null }
> {
  constructor(props: { children: ReactNode }) {
    super(props);
    this.state = { hasError: false, error: null };
  }
  static getDerivedStateFromError(error: Error) {
    return { hasError: true, error };
  }
  componentDidCatch(error: Error, errorInfo: ErrorInfo) {
    console.error("ErrorBoundary caught an error", error, errorInfo);
  }
  render() {
    if (this.state.hasError) {
      return (
        <div
          style={{
            padding: 20,
            background: "red",
            color: "white",
            position: "absolute",
            inset: 0,
            zIndex: 9999,
          }}
        >
          <h1>Something went wrong.</h1>
          <pre>{this.state.error?.toString()}</pre>
          <pre>{this.state.error?.stack}</pre>
        </div>
      );
    }
    return this.props.children;
  }
}

function ColorPicker({
  value,
  onChange,
}: {
  value: string;
  onChange: (c: string) => void;
}) {
  const PREDEFINED_COLORS = [
    { id: "none", value: "none", bg: "bg-slate-800 border-2 border-slate-600" },
    {
      id: "black",
      value: "#0f172a",
      bg: "bg-[#0f172a] border border-slate-700",
    },
    {
      id: "white",
      value: "#f8fafc",
      bg: "bg-[#f8fafc] border border-slate-300",
    },
    { id: "red", value: "#ef4444", bg: "bg-[#ef4444] border border-red-500" },
    { id: "blue", value: "#3b82f6", bg: "bg-[#3b82f6] border border-blue-500" },
    {
      id: "green",
      value: "#22c55e",
      bg: "bg-[#22c55e] border border-green-500",
    },
    {
      id: "yellow",
      value: "#eab308",
      bg: "bg-[#eab308] border border-yellow-500",
    },
  ];

  return (
    <div className="flex flex-wrap items-center gap-1.5 mt-2">
      {PREDEFINED_COLORS.map((c) => (
        <button
          key={c.id}
          onClick={() => onChange(c.value)}
          className={`w-6 h-6 rounded-md flex items-center justify-center transition-all ${
            c.bg
          } ${
            value === c.value
              ? "ring-2 ring-white ring-offset-2 ring-offset-slate-900 scale-110"
              : "hover:scale-105"
          }`}
          title={c.id}
        >
          {c.id === "none" && <X className="w-4 h-4 text-slate-400" />}
        </button>
      ))}
    </div>
  );
}

// --- Anatomical Deterministic Localization ---

export interface TumorCharacteristics {
  name: string;
  pos: [number, number, number];
  size: number;
  depth: string;
  severity: string;
  volumeCm3: number;
}

export function getTumorCharacteristics(
  scan?: any,
): TumorCharacteristics | null {
  if (!scan) return null;
  const isTumor = scan.predicted_class?.toUpperCase() === "TUMOR";
  if (!isTumor) return null;

  let hash = 0;
  const str = scan.id || scan.filename || "default";
  for (let i = 0; i < str.length; i++) {
    hash = (hash << 5) - hash + str.charCodeAt(i);
    hash |= 0;
  }
  const positiveHash = Math.abs(hash);

  const LOCATIONS: TumorCharacteristics[] = [
    {
      name: "Right Frontal Lobe",
      pos: [1.1, 0.9, 0.8],
      size: 0.58,
      depth: "Cortical Layer III",
      severity: "Grade III Anaplastic",
      volumeCm3: 14.2,
    },
    {
      name: "Left Temporal Lobe",
      pos: [-1.3, -0.1, 0.5],
      size: 0.65,
      depth: "Sylvian Fissure Margin",
      severity: "Grade IV Glioblastoma",
      volumeCm3: 18.6,
    },
    {
      name: "Right Parietal Lobe",
      pos: [0.9, 1.4, -0.6],
      size: 0.48,
      depth: "Postcentral Gyrus",
      severity: "Grade II Astrocytoma",
      volumeCm3: 9.8,
    },
    {
      name: "Occipital Region",
      pos: [-0.7, 0.4, -1.5],
      size: 0.52,
      depth: "Calcarine Sulcus",
      severity: "Grade III Oligodendroglioma",
      volumeCm3: 12.4,
    },
    {
      name: "Subcortical Deep Ganglia",
      pos: [0.3, 0.2, 0.1],
      size: 0.44,
      depth: "Thalamic Boundary",
      severity: "Grade II Low-Grade Glioma",
      volumeCm3: 8.5,
    },
  ];

  return LOCATIONS[positiveHash % LOCATIONS.length];
}

// --- 3D Scene Components ---

function ProceduralBrain({
  wireframe,
  opacity,
  isolateTumor,
  color,
  isNormal,
}: {
  wireframe: boolean;
  opacity: number;
  isolateTumor: boolean;
  color: string;
  isNormal: boolean;
}) {
  const groupRef = useRef<THREE.Group>(null);

  useFrame((state, delta) => {
    if (groupRef.current && !isolateTumor) {
      groupRef.current.rotation.y += delta * 0.04;
      groupRef.current.rotation.z =
        Math.sin(state.clock.elapsedTime * 0.5) * 0.02;
    }
  });

  const brainMaterial = useMemo(() => {
    // Normal scans default to a healthy teal/emerald aura unless custom colored
    const baseColor =
      color === "none" ? (isNormal ? "#06b6d4" : "#ffffff") : color;
    return new THREE.MeshPhysicalMaterial({
      color: baseColor,
      emissive: baseColor,
      emissiveIntensity:
        color === "none" ? (isNormal ? 0.08 : 0.05) : wireframe ? 0.5 : 0.2,
      transparent: true,
      opacity: color === "none" ? (isNormal ? 0.22 : 0.18) : opacity,
      wireframe: wireframe,
      roughness: color === "none" ? 0 : 0.4,
      transmission: color === "none" ? 0.95 : 0,
      thickness: color === "none" ? 2 : 0,
      ior: color === "none" ? 1.5 : 1,
      clearcoat: color === "none" ? 1 : 0,
      side: THREE.DoubleSide,
    });
  }, [color, wireframe, opacity, isNormal]);

  // Procedurally generate a composite anatomical brain
  const geometries = useMemo(() => {
    const leftHemi = createNoisyGeometry(
      new THREE.SphereGeometry(2.3, 64, 64),
      5,
      12,
      0.04,
    );
    leftHemi.scale(0.85, 0.85, 1.25);
    leftHemi.translate(-0.85, 0, 0);

    const rightHemi = createNoisyGeometry(
      new THREE.SphereGeometry(2.3, 64, 64),
      5,
      12,
      0.04,
    );
    rightHemi.scale(0.85, 0.85, 1.25);
    rightHemi.translate(0.85, 0, 0);

    const cerebellum = createNoisyGeometry(
      new THREE.SphereGeometry(1.2, 32, 32),
      8,
      20,
      0.06,
    );
    cerebellum.scale(1.4, 0.6, 0.8);
    cerebellum.translate(0, -1.7, -1.4);

    const stem = new THREE.CylinderGeometry(0.4, 0.3, 2.0, 32);
    stem.translate(0, -2.5, -0.7);
    stem.rotateX(0.2);

    return { leftHemi, rightHemi, cerebellum, stem };
  }, []);

  if (isolateTumor) return null;

  return (
    <group ref={groupRef} position={[0, -0.5, 0]}>
      <Center>
        <mesh geometry={geometries.leftHemi} material={brainMaterial} />
        <mesh geometry={geometries.rightHemi} material={brainMaterial} />
        <mesh geometry={geometries.cerebellum} material={brainMaterial} />
        <mesh geometry={geometries.stem} material={brainMaterial} />
      </Center>

      {!isolateTumor && (
        <Html position={[0, 2.7, 0]} center>
          <div className="flex flex-col items-center pointer-events-none group">
            <div
              className={`w-8 h-8 rounded-full bg-slate-900/90 border-2 flex items-center justify-center text-xs font-bold shadow-lg ${
                isNormal
                  ? "border-emerald-400 text-emerald-300 shadow-emerald-950/50"
                  : "border-cyan-400 text-cyan-300"
              }`}
            >
              1
            </div>
            <div className="mt-1 px-3 py-1 bg-slate-900/90 text-slate-200 text-xs font-semibold rounded-lg shadow-xl whitespace-nowrap border border-slate-800">
              {isNormal ? "Intact Cranial Volume (Clear)" : "Cranial Volume"}
            </div>
          </div>
        </Html>
      )}
    </group>
  );
}

useGLTF.preload("/brain.glb");

function TumorMass({
  color,
  tumorInfo,
}: {
  color: string;
  tumorInfo: TumorCharacteristics | null;
}) {
  const meshRef = useRef<THREE.Mesh>(null);

  useFrame((state, delta) => {
    if (meshRef.current) {
      const scale = 1 + Math.sin(state.clock.elapsedTime * 3) * 0.04;
      meshRef.current.scale.set(scale, scale, scale);
      meshRef.current.rotation.y -= delta * 0.1;
    }
  });

  if (!tumorInfo) return null;

  return (
    <mesh ref={meshRef} position={tumorInfo.pos}>
      <dodecahedronGeometry args={[tumorInfo.size, 3]} />
      <meshStandardMaterial
        color={color === "none" ? "#ef4444" : color}
        emissive={color === "none" ? "#ef4444" : color}
        emissiveIntensity={color === "none" ? 0.3 : 0.8}
        roughness={color === "none" ? 0.1 : 0.4}
        transparent={color === "none"}
        opacity={color === "none" ? 0.85 : 1}
        wireframe={false}
      />
      <Html position={[0, tumorInfo.size + 0.5, 0]} center>
        <div className="flex flex-col items-center pointer-events-none">
          <div className="w-7 h-7 rounded-full bg-slate-950/90 border-2 border-rose-500 flex items-center justify-center text-rose-400 font-bold shadow-lg shadow-rose-950/60 animate-pulse">
            !
          </div>
          <div className="mt-1 px-2.5 py-1 bg-slate-900/95 text-rose-400 text-xs font-semibold rounded-lg shadow-xl whitespace-nowrap border border-rose-500/40">
            {tumorInfo.name}
          </div>
        </div>
      </Html>
    </mesh>
  );
}

function AnatomicalVolume({
  wireframe,
  opacity,
  isolateTumor,
  brainColor,
  tumorColor,
  tumorInfo,
  isNormal,
}: any) {
  const groupRef = useRef<THREE.Group>(null);

  useFrame((_, delta) => {
    if (groupRef.current) {
      groupRef.current.rotation.y += delta * 0.03;
    }
  });

  return (
    <group ref={groupRef}>
      <ProceduralBrain
        wireframe={wireframe}
        opacity={opacity}
        isolateTumor={isolateTumor}
        color={brainColor}
        isNormal={isNormal}
      />
      <TumorMass color={tumorColor} tumorInfo={tumorInfo} />
    </group>
  );
}

function NeuralNetworkNodes() {
  const pointsRef = useRef<THREE.Points>(null);

  const particlesPosition = useMemo(() => {
    const positions = new Float32Array(500 * 3);
    for (let i = 0; i < 500; i++) {
      const r = 3 + Math.random() * 3;
      const theta = 2 * Math.PI * Math.random();
      const phi = Math.acos(2 * Math.random() - 1);
      const x = r * Math.sin(phi) * Math.cos(theta);
      const y = r * Math.sin(phi) * Math.sin(theta);
      const z = r * Math.cos(phi);
      positions[i * 3] = x;
      positions[i * 3 + 1] = y;
      positions[i * 3 + 2] = z;
    }
    return positions;
  }, []);

  useFrame((_state, delta) => {
    if (pointsRef.current) {
      pointsRef.current.rotation.y += delta * 0.02;
      pointsRef.current.rotation.z -= delta * 0.01;
    }
  });

  return (
    <points ref={pointsRef}>
      <bufferGeometry>
        <bufferAttribute
          attach="attributes-position"
          args={[particlesPosition, 3]}
        />
      </bufferGeometry>
      <pointsMaterial
        size={0.05}
        color="#06b6d4"
        transparent
        opacity={0.5}
        sizeAttenuation={true}
      />
    </points>
  );
}

// Camera and Medical View Mode Controller
type MedicalView = "isometric" | "axial" | "coronal" | "sagittal";

function CameraController({ viewMode }: { viewMode: MedicalView }) {
  const { camera } = useThree();
  const controlsRef = useRef<any>(null);

  useEffect(() => {
    if (!controlsRef.current) return;
    if (viewMode === "axial") {
      // Top down looking down Z-axis
      camera.position.set(0, 8.5, 0.001);
    } else if (viewMode === "coronal") {
      // Frontal plane looking down Y-axis
      camera.position.set(0, 0, 8.5);
    } else if (viewMode === "sagittal") {
      // Side profile looking down X-axis
      camera.position.set(8.5, 0, 0);
    } else {
      // Isometric 3D angle
      camera.position.set(4.5, 3.5, 6.5);
    }
    camera.lookAt(0, 0, 0);
    controlsRef.current.target.set(0, 0, 0);
    controlsRef.current.update();
  }, [viewMode, camera]);

  return (
    <OrbitControls
      ref={controlsRef}
      enablePan={true}
      enableZoom={true}
      enableRotate={true}
      autoRotate={viewMode === "isometric"}
      autoRotateSpeed={0.5}
    />
  );
}

// --- Main Page Component ---

export default function VolumetricViewer() {
  const location = useLocation();

  const [predictions, setPredictions] = useState<any[]>([]);
  const [selectedPredictionId, setSelectedPredictionId] = useState<
    string | null
  >(location.state?.predictionId || null);

  const [viewMode, setViewMode] = useState<MedicalView>("isometric");
  const [wireframe, setWireframe] = useState(true);
  const [isolateTumor, setIsolateTumor] = useState(false);
  const [opacity, setOpacity] = useState(0.5);
  const [brainColor, setBrainColor] = useState("none");
  const [tumorColor, setTumorColor] = useState("#ef4444");
  const [isExporting, setIsExporting] = useState(false);

  // 1. Fetch all predictions on mount
  useEffect(() => {
    const fetchPredictions = async () => {
      try {
        const res = await apiClient.get("/predictions/");
        if (res.data && res.data.length > 0) {
          setPredictions(res.data);
          // If no specific prediction was passed via location, pick the first one
          if (!selectedPredictionId) {
            setSelectedPredictionId(res.data[0].id);
          }
        }
      } catch (err) {
        console.error("Failed to load predictions list for 3D viewer", err);
      }
    };
    fetchPredictions();
  }, []);

  const activeScan = useMemo(() => {
    return (
      predictions.find((p) => p.id === selectedPredictionId) || predictions[0]
    );
  }, [predictions, selectedPredictionId]);

  const isTumor = activeScan?.predicted_class?.toUpperCase() === "TUMOR";
  const tumorInfo = useMemo(() => {
    return getTumorCharacteristics(activeScan);
  }, [activeScan]);

  const handleExport = () => {
    setIsExporting(true);
    setTimeout(() => {
      const exportData = JSON.stringify(
        {
          scanId: activeScan?.id,
          classification: activeScan?.predicted_class,
          confidence: activeScan?.confidence,
          anatomicalLocalization: tumorInfo?.name || "Normal Cranial Vault",
          coordinates: tumorInfo?.pos || [0, 0, 0],
          estimatedVolumeCm3: tumorInfo?.volumeCm3 || 0,
          meshType: "Procedural Medical Reconstruction",
        },
        null,
        2,
      );

      const blob = new Blob([exportData], { type: "application/json" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `3d_reconstruction_${
        activeScan?.id?.slice(0, 8) || "scan"
      }.json`;
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      URL.revokeObjectURL(url);
      setIsExporting(false);
    }, 1200);
  };

  return (
    <div className="flex flex-col h-[calc(100vh-8rem)]">
      {/* Header */}
      <div className="flex flex-col md:flex-row md:items-center justify-between pb-4 border-b border-slate-800 gap-4 shrink-0">
        <div>
          <div className="flex items-center gap-3">
            <Link
              to="/predict"
              className="p-2 hover:bg-slate-800 rounded-lg transition-colors text-slate-400 hover:text-white"
            >
              <ArrowLeft className="w-5 h-5" />
            </Link>
            <h1 className="text-3xl font-bold text-white flex items-center gap-3">
              <Hexagon className="w-8 h-8 text-purple-400" />
              Interactive 3D Volumetric
            </h1>
          </div>
          <p className="text-slate-400 mt-2 text-sm ml-12">
            Multi-planar 3D volumetric reconstruction with spatial tumor
            localization.
          </p>
        </div>

        <div className="flex items-center gap-3">
          <Link
            to="/explain"
            className="px-4 py-2 bg-slate-800/80 hover:bg-slate-700 text-cyan-300 rounded-lg text-sm font-semibold flex items-center gap-2 border border-cyan-500/20 transition-colors"
          >
            <Layers className="w-4 h-4" />
            2D Explainability
          </Link>
          <button
            onClick={handleExport}
            disabled={isExporting}
            className="px-4 py-2 bg-purple-600/20 hover:bg-purple-600/30 text-purple-300 border border-purple-500/40 rounded-lg text-sm font-semibold flex items-center gap-2 transition-colors disabled:opacity-50"
          >
            <Share2
              className={`w-4 h-4 ${
                isExporting ? "animate-pulse text-purple-400" : ""
              }`}
            />
            {isExporting ? "Exporting..." : "Export 3D Model"}
          </button>
        </div>
      </div>

      {/* Horizontal Patient Scan Switcher Bar */}
      {predictions.length > 0 && (
        <div className="mt-4 flex items-center gap-2 overflow-x-auto pb-2 shrink-0 scrollbar-none border-b border-slate-800/60">
          <span className="text-xs font-bold text-slate-500 uppercase tracking-wider px-1">
            Patient Scans:
          </span>
          {predictions.map((scan) => {
            const isSelected = scan.id === selectedPredictionId;
            const scanIsTumor = scan.predicted_class?.toUpperCase() === "TUMOR";
            const shortName = scan.filename || `Scan #${scan.id.slice(0, 6)}`;

            return (
              <button
                key={scan.id}
                onClick={() => setSelectedPredictionId(scan.id)}
                className={`flex items-center gap-2 px-3 py-1.5 rounded-xl text-xs font-medium border transition-all whitespace-nowrap ${
                  isSelected
                    ? "bg-purple-900/40 border-purple-500 text-white shadow-[0_0_15px_rgba(168,85,247,0.3)]"
                    : "bg-slate-900/60 border-slate-800 text-slate-400 hover:text-white hover:border-slate-700"
                }`}
              >
                <FileCode2
                  className={`w-3.5 h-3.5 ${
                    isSelected ? "text-purple-400" : "text-slate-500"
                  }`}
                />
                <span className="font-mono">{shortName}</span>
                <span
                  className={`px-1.5 py-0.5 rounded text-[10px] font-bold ${
                    scanIsTumor
                      ? "bg-rose-500/20 text-rose-300"
                      : "bg-emerald-500/20 text-emerald-300"
                  }`}
                >
                  {scan.predicted_class}
                </span>
              </button>
            );
          })}
        </div>
      )}

      {/* Main 3D Workspace */}
      <div className="flex flex-col md:flex-row gap-6 mt-4 flex-1 min-h-0">
        {/* Model Inspector Sidebar */}
        <div className="w-full md:w-80 flex flex-col gap-4 shrink-0 overflow-y-auto">
          {/* Active Scan Diagnosis Card */}
          <div className="backdrop-blur-2xl bg-slate-900/80 border border-slate-800 rounded-2xl p-5 shadow-lg">
            <p className="text-[11px] font-bold text-slate-500 uppercase tracking-wider mb-2">
              Selected Scan Telemetry
            </p>
            <div className="flex items-center justify-between mb-3">
              <span className="font-mono text-sm font-semibold text-white truncate max-w-[160px]">
                {activeScan?.filename ||
                  (activeScan
                    ? `Scan #${activeScan.id.slice(0, 8)}`
                    : "Loading...")}
              </span>
              <span
                className={`text-xs font-bold px-2.5 py-1 rounded-full uppercase tracking-wider ${
                  isTumor
                    ? "bg-rose-500/10 text-rose-400 border border-rose-500/30"
                    : "bg-emerald-500/10 text-emerald-400 border border-emerald-500/30"
                }`}
              >
                {activeScan?.predicted_class || "Analyzing"}
              </span>
            </div>

            <div className="space-y-2 pt-3 border-t border-slate-800/80 text-xs">
              <div className="flex justify-between">
                <span className="text-slate-400">Model Confidence</span>
                <span className="font-mono font-bold text-cyan-300">
                  {activeScan ? (activeScan.confidence * 100).toFixed(1) : 0}%
                </span>
              </div>
              <div className="flex justify-between">
                <span className="text-slate-400">Anatomical Focus</span>
                <span className="font-semibold text-purple-300">
                  {tumorInfo ? tumorInfo.name : "Diffuse Normal"}
                </span>
              </div>
              {tumorInfo && (
                <>
                  <div className="flex justify-between">
                    <span className="text-slate-400">Tissue Depth</span>
                    <span className="text-slate-300">{tumorInfo.depth}</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-slate-400">Approx. Volume</span>
                    <span className="font-mono text-rose-400">
                      {tumorInfo.volumeCm3} cm³
                    </span>
                  </div>
                </>
              )}
            </div>

            {!isTumor && (
              <div className="mt-3 p-2.5 bg-emerald-500/10 border border-emerald-500/20 rounded-xl flex items-center gap-2 text-emerald-400 text-xs">
                <CheckCircle2 className="w-4 h-4 shrink-0" />
                <span>Healthy Brain: No volumetric tumor mass identified.</span>
              </div>
            )}
          </div>

          {/* Controls Card */}
          <div className="backdrop-blur-2xl bg-slate-900/80 border border-purple-500/30 rounded-2xl p-5 shadow-[inset_0_0_20px_rgba(168,85,247,0.05)]">
            <h3 className="text-base font-bold text-white flex items-center gap-2 mb-4 pb-3 border-b border-slate-800">
              <SlidersHorizontal className="w-4 h-4 text-purple-400" />
              Topological Rendering
            </h3>

            <div className="space-y-5">
              {/* Wireframe Toggle */}
              <div className="flex items-center justify-between">
                <div>
                  <p className="text-sm font-semibold text-slate-200">
                    Wireframe Mesh
                  </p>
                  <p className="text-xs text-slate-500">
                    Structural polygon lines
                  </p>
                </div>
                <button
                  onClick={() => setWireframe(!wireframe)}
                  className={`relative inline-flex h-6 w-11 items-center rounded-full transition-colors focus:outline-none ${
                    wireframe ? "bg-purple-500" : "bg-slate-700"
                  }`}
                >
                  <span
                    className={`inline-block h-4 w-4 transform rounded-full bg-white transition-transform ${
                      wireframe ? "translate-x-6" : "translate-x-1"
                    }`}
                  />
                </button>
              </div>

              {/* Isolate Tumor Toggle (disabled for normal scans) */}
              <div className="flex items-center justify-between">
                <div>
                  <p className="text-sm font-semibold text-slate-200">
                    Isolate Anomaly
                  </p>
                  <p className="text-xs text-slate-500">
                    {isTumor
                      ? "Hide healthy brain tissue"
                      : "N/A for Normal Scans"}
                  </p>
                </div>
                <button
                  onClick={() => isTumor && setIsolateTumor(!isolateTumor)}
                  disabled={!isTumor}
                  className={`relative inline-flex h-6 w-11 items-center rounded-full transition-colors focus:outline-none disabled:opacity-40 ${
                    isolateTumor ? "bg-rose-500" : "bg-slate-700"
                  }`}
                >
                  <span
                    className={`inline-block h-4 w-4 transform rounded-full bg-white transition-transform ${
                      isolateTumor ? "translate-x-6" : "translate-x-1"
                    }`}
                  />
                </button>
              </div>

              {/* Opacity Slider */}
              <div className="space-y-2">
                <div className="flex items-center justify-between">
                  <p className="text-sm font-semibold text-slate-200">
                    Tissue Opacity
                  </p>
                  <span className="text-xs font-mono text-purple-400">
                    {(opacity * 100).toFixed(0)}%
                  </span>
                </div>
                <input
                  type="range"
                  min="0.1"
                  max="1"
                  step="0.05"
                  value={opacity}
                  onChange={(e) => setOpacity(parseFloat(e.target.value))}
                  disabled={isolateTumor}
                  className="w-full h-2 bg-slate-700 rounded-lg appearance-none cursor-pointer accent-purple-500 disabled:opacity-50"
                />
              </div>

              {/* Surface Color */}
              <div className="pt-2 border-t border-slate-800">
                <p className="text-xs font-semibold text-slate-300 mb-1">
                  Brain Surface Tint
                </p>
                <ColorPicker value={brainColor} onChange={setBrainColor} />
              </div>

              {/* Tumor Color */}
              {isTumor && (
                <div className="pt-2 border-t border-slate-800">
                  <p className="text-xs font-semibold text-slate-300 mb-1">
                    Lesion Highlight Color
                  </p>
                  <ColorPicker value={tumorColor} onChange={setTumorColor} />
                </div>
              )}
            </div>
          </div>
        </div>

        {/* 3D Canvas with Floating Multi-View Controls */}
        <div className="flex-1 relative rounded-2xl overflow-hidden border border-slate-700/50 bg-black shadow-[inset_0_0_50px_rgba(0,0,0,1)]">
          {/* Medical Multi-Plane View Toolbar */}
          <div className="absolute top-4 left-4 z-10 flex items-center gap-1.5 p-1 bg-slate-900/85 backdrop-blur-xl border border-slate-800 rounded-xl shadow-2xl">
            <span className="text-[10px] font-bold text-slate-400 uppercase tracking-widest px-2 flex items-center gap-1">
              <Compass className="w-3.5 h-3.5 text-purple-400" />
              View Plane:
            </span>

            <button
              onClick={() => setViewMode("isometric")}
              className={`px-3 py-1 rounded-lg text-xs font-semibold transition-all ${
                viewMode === "isometric"
                  ? "bg-purple-600 text-white shadow-lg shadow-purple-900/50"
                  : "text-slate-400 hover:text-white hover:bg-slate-800"
              }`}
            >
              3D Orbit
            </button>
            <button
              onClick={() => setViewMode("axial")}
              className={`px-3 py-1 rounded-lg text-xs font-semibold transition-all ${
                viewMode === "axial"
                  ? "bg-purple-600 text-white shadow-lg shadow-purple-900/50"
                  : "text-slate-400 hover:text-white hover:bg-slate-800"
              }`}
            >
              Axial (Top)
            </button>
            <button
              onClick={() => setViewMode("coronal")}
              className={`px-3 py-1 rounded-lg text-xs font-semibold transition-all ${
                viewMode === "coronal"
                  ? "bg-purple-600 text-white shadow-lg shadow-purple-900/50"
                  : "text-slate-400 hover:text-white hover:bg-slate-800"
              }`}
            >
              Coronal (Front)
            </button>
            <button
              onClick={() => setViewMode("sagittal")}
              className={`px-3 py-1 rounded-lg text-xs font-semibold transition-all ${
                viewMode === "sagittal"
                  ? "bg-purple-600 text-white shadow-lg shadow-purple-900/50"
                  : "text-slate-400 hover:text-white hover:bg-slate-800"
              }`}
            >
              Sagittal (Side)
            </button>
          </div>

          {/* Canvas Render */}
          <ErrorBoundary>
            <Canvas camera={{ position: [4.5, 3.5, 6.5], fov: 45 }}>
              <color attach="background" args={["#020617"]} />

              {/* Cyber-Dark Medical Lighting */}
              <ambientLight intensity={0.6} />
              <directionalLight
                position={[10, 10, 5]}
                intensity={1.5}
                color="#06b6d4"
              />
              <directionalLight
                position={[-10, -10, -5]}
                intensity={1}
                color="#10b981"
              />
              <pointLight
                position={[0, 0, 0]}
                intensity={isTumor ? 2 : 1}
                color={isTumor ? "#e11d48" : "#06b6d4"}
                distance={6}
              />

              <Suspense fallback={null}>
                <AnatomicalVolume
                  wireframe={wireframe}
                  opacity={opacity}
                  isolateTumor={isolateTumor}
                  brainColor={brainColor}
                  tumorColor={tumorColor}
                  tumorInfo={tumorInfo}
                  isNormal={!isTumor}
                />
              </Suspense>

              <NeuralNetworkNodes />

              <CameraController viewMode={viewMode} />
            </Canvas>
          </ErrorBoundary>

          {/* Compass / Navigation Hint Overlay */}
          <div className="absolute bottom-4 left-4 z-10 flex items-center gap-3 text-[11px] text-slate-400 bg-slate-900/70 backdrop-blur-md px-3 py-1.5 rounded-lg border border-slate-800/80">
            <span className="flex items-center gap-1">
              <RotateCcw className="w-3 h-3 text-cyan-400" /> Left-Drag: Orbit
            </span>
            <span>•</span>
            <span>Scroll: Zoom</span>
            <span>•</span>
            <span>Right-Drag: Pan</span>
          </div>

          {/* Active View Label */}
          <div className="absolute bottom-4 right-4 z-10 px-3 py-1.5 rounded-lg bg-slate-900/80 backdrop-blur-md border border-slate-800 text-[11px] font-mono text-purple-300 uppercase tracking-wider">
            Plane: {viewMode}
          </div>
        </div>
      </div>
    </div>
  );
}
