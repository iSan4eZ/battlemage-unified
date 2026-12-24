import { openIncident } from "../components/IncidentDialog";
import { useEffect, useMemo, useRef, useState } from "react";
import { open } from "@tauri-apps/plugin-dialog";
import {
  Activity,
  AlertTriangle,
  ArrowRight,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Copy,
  FileArchive,
  Flame,
  FolderOpen,
  History,
  ImagePlus,
  MonitorDown,
  Play,
  RotateCcw,
  Sparkles,
  Square,
  Trash2,
  X,
} from "lucide-react";
import { useLauncher } from "../context";
import { ipc, type ConfiguredPaths, type PathValidationKind, type PresetId } from "../ipc-contract";
import { errText, fmtBytes, fmtEpoch } from "../lib/format";
import {
  effectiveDispatchOverlap,
  effectiveLiteRt,
  normalizeDispatchOverlap,
  type DispatchOverlapMode,
} from "../lib/launchPrefs";
import { formatGb } from "../lib/vram";
import { isShadersReady } from "../lib/warm";
import { isLowRamForMaxWarm, resolveWarmJobs, type WarmSpeedId } from "../components/WarmSpeedSelect";

interface PathField {
  key: keyof ConfiguredPaths;
  label: string;
  kind: PathValidationKind;
  pickDir: boolean;
  hint: string;
}

const PATH_FIELDS: PathField[] = [
  {
    key: "gameDir",
    label: "Game Folder",
    kind: "gameDir",
    pickDir: true,
    hint: "Select the ...\\Game\\ subfolder containing MicrosoftGame.config",
  },
  {
    key: "larpExe",
    label: "larp.exe Runtime",
    kind: "larpExe",
    pickDir: false,
    hint: "Select bin\\larp.exe (not larp-launcher.exe)",
  },
  {
    key: "dataDir",
    label: "Data Folder",
    kind: "dataDir",
    pickDir: true,
    hint: "Stores settings.ini, menu_style.ini, and saves",
  },
  {
    key: "cacheDir",
    label: "Shader Cache Folder",
    kind: "cacheDir",
    pickDir: true,
    hint: "Stores translated shaders and shader catalogs",
  },
  {
    key: "presentmonExe",
    label: "PresentMon (optional)",
    kind: "presentmonExe",
    pickDir: false,
    hint: "Optional external PresentMon executable for CSV frame capture",
  },
];

const QUICK_PROFILES: { id: PresetId; label: string }[] = [
  { id: "b580Smooth", label: "B580 12 GB Smooth" },
  { id: "medium", label: "Balanced" },
  { id: "high", label: "Quality" },
];

export default function PlayPage() {
  const ctx = useLauncher();
  const [playMenuOpen, setPlayMenuOpen] = useState(false);
  const [savingSkipIntro, setSavingSkipIntro] = useState(false);
  const [savingLiteRt, setSavingLiteRt] = useState(false);
  const [savingCardCompact, setSavingCardCompact] = useState(false);
  const [savingAliasShare, setSavingAliasShare] = useState(false);
  const [savingDispatchOverlap, setSavingDispatchOverlap] = useState(false);
  const [savingConsole, setSavingConsole] = useState(false);
  const [clearingBudgetOverrides, setClearingBudgetOverrides] = useState(false);
  const [doctorAlertDismissed, setDoctorAlertDismissed] = useState(false);
  const [copiedSummary, setCopiedSummary] = useState(false);
  const [confirmCleanCache, setConfirmCleanCache] = useState(false);
  const [cleaningCache, setCleaningCache] = useState(false);
  const [pruningCache, setPruningCache] = useState(false);
  const playMenuRef = useRef<HTMLDivElement>(null);
  const [warmMenuOpen, setWarmMenuOpen] = useState(false);
  const warmMenuRef = useRef<HTMLDivElement>(null);

  const pathsReady = Boolean(ctx.resolved?.larpExe && ctx.resolved?.gameDir && ctx.resolved?.gameExe);
  const [pathsOpen, setPathsOpen] = useState<boolean>(!pathsReady);
  const [logOpen, setLogOpen] = useState(false);
  const [autoScroll, setAutoScroll] = useState(true);
  const logRef = useRef<HTMLDivElement>(null);
  const pathsCardRef = useRef<HTMLDivElement>(null);

  const [paths, setPaths] = useState<ConfiguredPaths>({
    gameDir: "",
    larpExe: "",
    dataDir: "",
    cacheDir: "",
    presentmonExe: "",
  });
  const [validations, setValidations] = useState<Partial<Record<PathValidationKind, string>>>({});
  const dirtyPathsRef = useRef<Partial<Record<keyof ConfiguredPaths, boolean>>>({});

  useEffect(() => {
    const p = ctx.state?.paths;
    const r = ctx.resolved;
    const dirty = dirtyPathsRef.current;
    setPaths((prev) => ({
      gameDir: dirty.gameDir ? prev.gameDir : (p?.gameDir ?? r?.gameDir ?? ""),
      larpExe: dirty.larpExe ? prev.larpExe : (p?.larpExe ?? r?.larpExe ?? ""),
      dataDir: dirty.dataDir ? prev.dataDir : (p?.dataDir ?? r?.dataDir ?? ""),
      cacheDir: dirty.cacheDir ? prev.cacheDir : (p?.cacheDir ?? r?.cacheDir ?? ""),
      presentmonExe: dirty.presentmonExe ? prev.presentmonExe : (r?.presentmonExe ?? p?.presentmonExe ?? ""),
    }));
  }, [ctx.state, ctx.resolved]);

  const skipToIis = Boolean(ctx.state?.launch?.skipToIis);
  const liteRtAuto = ctx.state?.launch?.liteRt == null;
  const liteRtEnabled = effectiveLiteRt(ctx.state?.launch, ctx.hardware);
  const isIntelGpu = ctx.hardware?.vendorId === 0x8086;
  const dispatchOverlapAuto = normalizeDispatchOverlap(ctx.state?.launch?.dispatchOverlap) == null;
  const dispatchOverlapMode = effectiveDispatchOverlap(ctx.state?.launch, ctx.hardware);
  const dispatchOverlapPill =
    dispatchOverlapMode === "all"
      ? "ALL"
      : dispatchOverlapMode === "skinning"
        ? dispatchOverlapAuto
          ? "AUTO · SKINNING"
          : "SKINNING"
        : "OFF";
  const setDispatchOverlap = async (next: DispatchOverlapMode) => {
    if (savingDispatchOverlap) return;
    const base = ctx.state?.launch ?? {
      skipToIis: false,
      consoleOverride: null,
      streamBudgetOverride: null,
      cardBudgetOverride: null,
      liteRt: null,
      dispatchOverlap: null,
    };
    setSavingDispatchOverlap(true);
    try {
      await ipc.saveLaunchPrefs({ ...base, dispatchOverlap: next });
      await ctx.refreshBootstrap();
      const label =
        next === "all" ? "All (Fastest)" : next === "skinning" ? "Skinning (Safe)" : "Off";
      ctx.notify(`Compute Overlap: ${label}`);
    } catch (e) {
      ctx.notify(errText(e));
    } finally {
      setSavingDispatchOverlap(false);
    }
  };
  const toggleLiteRt = async () => {
    if (savingLiteRt) return;
    const base = ctx.state?.launch ?? {
      skipToIis: false,
      consoleOverride: null,
      streamBudgetOverride: null,
      cardBudgetOverride: null,
      liteRt: null,
      dispatchOverlap: null,
    };
    const next = !liteRtEnabled;
    setSavingLiteRt(true);
    try {
      await ipc.saveLaunchPrefs({ ...base, liteRt: next });
      await ctx.refreshBootstrap();
      ctx.notify(`Ray Tracing Mode: ${next ? "Lite RT (GI only)" : "Full RT"}`);
    } catch (e) {
      ctx.notify(errText(e));
    } finally {
      setSavingLiteRt(false);
    }
  };
  const aliasShareAsked = ctx.state?.launch?.aliasShare;
  const aliasShare = aliasShareAsked === "safe" || aliasShareAsked === "full" ? aliasShareAsked : "off";
  const setAliasShare = async (next: "off" | "safe" | "full") => {
    if (savingAliasShare) return;
    const base = ctx.state?.launch ?? {
      skipToIis: false,
      consoleOverride: null,
      streamBudgetOverride: null,
      cardBudgetOverride: null,
    };
    setSavingAliasShare(true);
    try {
      await ipc.saveLaunchPrefs({ ...base, aliasShare: next });
      await ctx.refreshBootstrap();
      ctx.notify(`Share Texture Memory: ${next === "safe" ? "Safe" : next === "full" ? "Full" : "Off"}`);
    } catch (e) {
      ctx.notify(errText(e));
    } finally {
      setSavingAliasShare(false);
    }
  };
  const cardCompact = Boolean(ctx.state?.launch?.cardCompact);
  const toggleCardCompact = async () => {
    if (savingCardCompact) return;
    const base = ctx.state?.launch ?? {
      skipToIis: false,
      consoleOverride: null,
      streamBudgetOverride: null,
      cardBudgetOverride: null,
    };
    setSavingCardCompact(true);
    try {
      await ipc.saveLaunchPrefs({ ...base, cardCompact: !cardCompact });
      await ctx.refreshBootstrap();
      ctx.notify(`Card Compact: ${cardCompact ? "Off" : "On"}`);
    } catch (e) {
      ctx.notify(errText(e));
    } finally {
      setSavingCardCompact(false);
    }
  };
  const toggleSkipIntro = async () => {
    if (savingSkipIntro) return;
    const base = ctx.state?.launch ?? {
      skipToIis: false,
      consoleOverride: null,
      streamBudgetOverride: null,
      cardBudgetOverride: null,
    };
    const next = !base.skipToIis;
    setSavingSkipIntro(true);
    try {
      await ipc.saveLaunchPrefs({ ...base, skipToIis: next });
      await ctx.refreshBootstrap();
      ctx.notify(`${ctx.uiT("play.skipIntroLabel")}: ${next ? "ON" : "OFF"}`);
    } catch (e) {
      ctx.notify(errText(e));
    } finally {
      setSavingSkipIntro(false);
    }
  };

  const toggleConsoleProfile = async () => {
    if (savingConsole) return;
    const base = ctx.state?.launch ?? {
      skipToIis: false,
      consoleOverride: null,
      streamBudgetOverride: null,
      cardBudgetOverride: null,
    };
    const current = (base.consoleOverride ?? ctx.snap?.menu.console ?? "series-s").toLowerCase();
    const next = current === "series-x" ? "series-s" : "series-x";
    setSavingConsole(true);
    try {
      await ipc.saveLaunchPrefs({ ...base, consoleOverride: next });
      await ctx.refreshBootstrap();
      ctx.notify(`Console Profile: ${next === "series-x" ? "Series X" : "Series S"}`);
    } catch (e) {
      ctx.notify(errText(e));
    } finally {
      setSavingConsole(false);
    }
  };

  const handlePruneOldCache = async () => {
    if (pruningCache || cleaningCache || ctx.running || ctx.warming || ctx.benching || ctx.starting) return;
    setPruningCache(true);
    try {
      const res = await ipc.pruneOldCache();
      await ctx.refreshCache();
      if (res.removedFiles === 0) {
        ctx.notify("No stale driver cache entries to prune.");
      } else {
        ctx.notify(
          `Pruned ${fmtBytes(res.freedBytes)} (${res.removedFiles.toLocaleString()} stale files). Active cache kept — no re-warm needed.`,
        );
      }
    } catch (e) {
      ctx.notify(errText(e));
    } finally {
      setPruningCache(false);
    }
  };

  const handleCleanCache = async () => {
    if (cleaningCache || pruningCache || ctx.running || ctx.warming || ctx.benching || ctx.starting) return;
    setCleaningCache(true);
    try {
      const res = await ipc.cleanCompiledCache();
      setConfirmCleanCache(false);
      await ctx.refreshCache();
      if (res.removedFiles === 0) {
        ctx.notify("Cache is already clean. Discovery lists kept.");
      } else {
        ctx.notify(
          `Freed ${fmtBytes(res.freedBytes)} (${res.removedFiles.toLocaleString()} files). Discovery lists kept — click Warm Shaders to rebuild cleanly.`,
        );
      }
    } catch (e) {
      ctx.notify(errText(e));
    } finally {
      setCleaningCache(false);
    }
  };

  const clearBudgetOverrides = async () => {
    if (clearingBudgetOverrides) return;
    const base = ctx.state?.launch ?? {
      skipToIis: false,
      consoleOverride: null,
      streamBudgetOverride: null,
      cardBudgetOverride: null,
    };
    setClearingBudgetOverrides(true);
    try {
      await ipc.saveLaunchPrefs({ ...base, streamBudgetOverride: null, cardBudgetOverride: null });
      await ctx.refreshBootstrap();
      ctx.notify("Launch budget CLI override cleared.");
    } catch (e) {
      ctx.notify(errText(e));
    } finally {
      setClearingBudgetOverrides(false);
    }
  };

  const handleCopySupportSummary = async () => {
    try {
      let summary = await ipc.copySupportSummary("Crashed or froze");
      const diag = ctx.crashDiagnosis;
      if (diag) {
        const extra: string[] = [];
        if (diag.reasonCode && !summary.includes(diag.reasonCode)) {
          extra.push(`Reason ${diag.reasonCode}`);
        }
        if (diag.buildCommit && !summary.includes(diag.buildCommit)) {
          extra.push(`Commit ${diag.buildCommit}`);
        }
        if (diag.vramSummary && !summary.includes(diag.vramSummary)) {
          extra.push(`VRAM ${diag.vramSummary}`);
        }
        if (diag.inFlightSummary && !summary.includes(diag.inFlightSummary)) {
          extra.push(`In-flight ${diag.inFlightSummary}`);
        }
        if (diag.hangingShader && !summary.includes(diag.hangingShader)) {
          extra.push(`DRED ${diag.hangingShader}`);
        }
        if (extra.length > 0) {
          summary = `${summary}\n${extra.join(" · ")}`;
        }
      }
      await navigator.clipboard.writeText(summary);
      setCopiedSummary(true);
      ctx.notify("Support summary copied to clipboard.");
      window.setTimeout(() => setCopiedSummary(false), 2000);
    } catch (e) {
      ctx.notify(`Failed to copy summary: ${errText(e)}`);
    }
  };

  useEffect(() => {
    const onPointerDown = (e: PointerEvent) => {
      if (playMenuOpen && playMenuRef.current && !playMenuRef.current.contains(e.target as Node)) {
        setPlayMenuOpen(false);
      }
      if (warmMenuOpen && warmMenuRef.current && !warmMenuRef.current.contains(e.target as Node)) {
        setWarmMenuOpen(false);
      }
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        if (playMenuOpen) setPlayMenuOpen(false);
        if (warmMenuOpen) setWarmMenuOpen(false);
      }
    };
    if (playMenuOpen || warmMenuOpen) {
      window.addEventListener("pointerdown", onPointerDown);
      window.addEventListener("keydown", onKeyDown);
    }
    return () => {
      window.removeEventListener("pointerdown", onPointerDown);
      window.removeEventListener("keydown", onKeyDown);
    };
  }, [playMenuOpen, warmMenuOpen]);

  useEffect(() => {
    if (logOpen && autoScroll && logRef.current) {
      logRef.current.scrollTop = logRef.current.scrollHeight;
    }
  }, [ctx.logs, logOpen, autoScroll]);

  useEffect(() => {
    if (ctx.jumpRequest?.page === "play" && ctx.jumpRequest.key === "paths") {
      setPathsOpen(true);
      window.requestAnimationFrame(() => {
        pathsCardRef.current?.scrollIntoView({ behavior: "smooth", block: "center" });
        ctx.clearJumpRequest();
      });
    }
  }, [ctx.jumpRequest, ctx]);

  const pickBanner = async () => {
    try {
      const picked = await open({
        multiple: false,
        filters: [{ name: "Images", extensions: ["png", "jpg", "jpeg", "webp"] }],
      });
      if (!picked || Array.isArray(picked)) return;
      await ctx.setCustomHeroBannerPath(picked);
      ctx.notify("Custom hero banner updated.");
    } catch (e) {
      ctx.notify(errText(e));
    }
  };

  const resetBanner = async () => {
    try {
      await ctx.setCustomHeroBannerPath(null);
      ctx.notify("Hero banner reset to default.");
    } catch (e) {
      ctx.notify(errText(e));
    }
  };

  const browsePath = async (field: PathField) => {
    try {
      const picked = await open({
        directory: field.pickDir,
        multiple: false,
        filters: field.pickDir ? undefined : [{ name: "Executable", extensions: ["exe"] }],
      });
      if (!picked || Array.isArray(picked)) return;
      dirtyPathsRef.current[field.key] = true;
      const next = { ...paths, [field.key]: picked };
      setPaths(next);
      const res = await ipc.validatePathInput(field.kind, picked);
      setValidations((v) => ({ ...v, [field.kind]: res.ok ? undefined : res.error ?? "Invalid path" }));
    } catch (e) {
      ctx.notify(errText(e));
    }
  };

  const savePaths = async () => {
    try {
      await ctx.savePathsNow({
        gameDir: paths.gameDir?.trim() || null,
        larpExe: paths.larpExe?.trim() || null,
        dataDir: paths.dataDir?.trim() || null,
        cacheDir: paths.cacheDir?.trim() || null,
        presentmonExe: paths.presentmonExe?.trim() || null,
      });
      dirtyPathsRef.current = {};
      setValidations({});
      ctx.notify("Paths saved.");
      setPathsOpen(false);
    } catch (e) {
      ctx.notify(errText(e));
    }
  };

  // Detect active quick profile accurately from real settings.ini values
  const activeProfileLabel = useMemo(() => {
    const s = ctx.snap?.settings ?? {};
    const gi = (s.global_illumination_quality ?? "").toLowerCase();
    const rtDyn = (s.rt_dynamic_shadows ?? "").toLowerCase();
    const wx = s.water_reflection_res_x ?? "";
    const vol = (s.volumetrics_quality ?? "").toLowerCase();
    if (gi === "medium" && rtDyn === "off" && wx === "512" && vol === "low") return "b580Smooth";
    if (gi === "medium" && vol === "medium") return "medium";
    if (gi === "high" && vol === "high") return "high";
    return "custom";
  }, [ctx.snap]);

  const consoleProfile =
    (ctx.state?.launch.consoleOverride ?? ctx.snap?.menu.console ?? "series-s").toLowerCase() === "series-x"
      ? "Series X"
      : "Series S";

  // Smart Startup System Check alert (uses already-loaded ctx.doctor, zero extra cost)
  const doctorAlerts = useMemo(() => {
    const checks = ctx.doctor?.checks ?? [];
    const problems = checks.filter((c) => c.severity === "problem");
    const highWarnIds = new Set(["commit_limit", "rebar", "d3d12_agility", "gpu", "nv_shader_heap", "dev_mode"]);
    const warnings = checks.filter((c) => c.severity === "warn" && highWarnIds.has(c.id));
    const list = [...problems, ...warnings];
    return {
      list,
      hasProblem: problems.length > 0,
      first: list[0] ?? null,
    };
  }, [ctx.doctor]);

  const upscalerRaw = (ctx.snap?.settings.upscaler ?? "default").toLowerCase();
  const upscalerLabel =
    upscalerRaw === "xess"
      ? "XeSS 2.0 XMX"
      : upscalerRaw === "fsr"
        ? "AMD FSR"
        : upscalerRaw === "dlss"
          ? "NVIDIA DLSS"
          : upscalerRaw === "off"
            ? "Native"
            : ctx.sdkScan?.xessSrReady
              ? "XeSS 2.0 (Auto)"
              : "Auto";
  const fgRaw = (ctx.snap?.settings.frame_generation ?? "off").toLowerCase();
  const fgLabel = fgRaw === "off" || fgRaw === "default" ? "FG Off" : `FG ${fgRaw}`;

  const cacheBytes = ctx.cacheInfo?.totalBytes ?? 0;
  const cacheFiles =
    (ctx.cacheInfo?.cache?.fileCount ?? 0) + (ctx.cacheInfo?.pipelineCache?.fileCount ?? 0);
  const shadersReady = isShadersReady(ctx.warming, ctx.cacheInfo?.cache?.exists, cacheBytes);
  const hasWarmHistory = Boolean(
    ctx.warmProgress && ctx.warmProgress.stage === "done",
  );

  const latestBench = ctx.benchReports[0] ?? null;
  const latestBenchAvg = latestBench?.total?.avgFps ?? null;
  const latestBenchLow = latestBench?.total?.low1pctFps ?? null;

  const displayName =
    ctx.resolved?.manifest.displayName || "Active Title";

  // Setup checklist completion (shown ONLY if user skipped wizard before finishing essentials)
  const stepHw = Boolean(pathsReady);
  const stepPreset = Boolean(ctx.snap?.settingsExists);
  const stepSdk = Boolean(ctx.sdkScan?.xessSrReady || ctx.sdkScan?.fsrSrReady || ctx.sdkScan?.dlssSrReady);
  const stepWarm = shadersReady || hasWarmHistory;
  const completedSteps = [stepHw, stepPreset, stepSdk, stepWarm].filter(Boolean).length;
  const showSetupChecklist =
    Boolean(ctx.state?.firstRunCompleted) &&
    !ctx.state?.setupChecklistDismissed &&
    completedSteps < 4;

  const ctaDisabledReason = !ctx.resolved?.larpExe && !ctx.resolved?.gameExe
    ? "Set Game Folder & bin\\larp.exe in Paths Setup to enable."
    : !ctx.resolved?.larpExe
      ? "Set bin\\larp.exe in Paths Setup to enable."
      : !ctx.resolved?.gameExe
        ? "Set Game Folder in Paths Setup to enable."
        : ctx.benching
          ? "Benchmark in progress — controls locked until completion."
          : ctx.warming
            ? "Shader pre-compilation in progress — Play & Benchmark wait until done."
            : ctx.running
              ? "Game is currently running."
              : null;

  const rebarOff = Boolean(ctx.hardware && ctx.hardware.rebarStatus === "Disabled");
  const vramHigh = ctx.vramEstimate.status === "over";
  const streamBudgetOverride = ctx.state?.launch.streamBudgetOverride ?? null;
  const cardBudgetOverride = ctx.state?.launch.cardBudgetOverride ?? null;
  const activeBudgetOverrides: string[] = [];
  if (streamBudgetOverride !== null) {
    activeBudgetOverrides.push(`--stream-budget ${streamBudgetOverride} MiB`);
  }
  if (cardBudgetOverride !== null) {
    activeBudgetOverrides.push(`--card-budget ${cardBudgetOverride} MiB`);
  }
  const heroBg = ctx.customHeroBanner || ctx.splash || null;

  return (
    <div className="flex flex-col gap-4 max-w-[1360px]">
      {/* Dismissible Inline Setup Checklist Banner */}
      {showSetupChecklist && (
        <div
          className="rounded-lg px-4 py-2.5 flex items-center justify-between gap-3 flex-wrap"
          style={{
            background: "var(--bg-low)",
            border: "var(--border-width) solid var(--accent-line)",
          }}
        >
          <div className="flex items-center gap-3 flex-wrap min-w-0">
            <span className="mono-sm text-[12px] font-semibold" style={{ color: "var(--accent-2)" }}>
              Finish setup ({completedSteps}/4)
            </span>
            {[
              { label: "Hardware & Paths", done: stepHw, onClick: () => setPathsOpen(true) },
              { label: "Starter Preset", done: stepPreset, onClick: () => ctx.setPage("graphics") },
              { label: "Upscaler DLLs", done: stepSdk, onClick: () => ctx.setPage("sdk") },
              { label: "Build Shaders", done: stepWarm, onClick: () => void ctx.startWarm() },
            ].map((st) => (
              <button
                key={st.label}
                type="button"
                onClick={st.onClick}
                className="inline-flex items-center gap-1.5 px-2 py-0.5 rounded-full text-[11.5px] font-medium cursor-pointer transition-colors duration-100"
                style={{
                  background: st.done ? "var(--ok-soft)" : "var(--bg-high)",
                  border: `1px solid ${st.done ? "var(--ok-line)" : "var(--border-subtle)"}`,
                  color: st.done ? "var(--ok)" : "var(--text-primary)",
                }}
              >
                {st.done && <CheckCircle2 size={12} />}
                {st.label}
              </button>
            ))}
          </div>
          <div className="flex items-center gap-2 flex-none">
            <button type="button" className="l-btn !min-h-[26px] !py-0 text-[12px]" onClick={() => ctx.setWizardOpen(true)}>
              Resume Wizard
            </button>
            <button
              type="button"
              className="l-btn l-btn-ghost !min-h-[26px] !px-2 text-[12px]"
              onClick={() => void ctx.dismissSetupChecklist()}
              aria-label="Dismiss setup checklist"
            >
              <X size={13} /> Dismiss
            </button>
          </div>
        </div>
      )}

      {/* Hero Launch Card */}
      <section
        className="relative rounded-xl min-h-[240px] flex flex-col justify-between p-6"
        style={{
          background: "var(--bg-lowest)",
          border: "var(--border-width) solid var(--border-subtle)",
        }}
      >
        {/* Clipped backdrop layer so z-40 CTA dropdowns render unclipped outside the Hero card */}
        <div className="pointer-events-none absolute inset-0 overflow-hidden rounded-xl" aria-hidden="true">
          {heroBg && (
            <img
              src={heroBg}
              alt=""
              className="absolute inset-0 w-full h-full object-cover object-center opacity-55"
            />
          )}
          {/* Atmospheric obsidian gradient scrim — ensures 100% crisp text contrast */}
          <div
            className="absolute inset-0"
            style={{
              background: heroBg
                ? `linear-gradient(90deg, var(--scrim-from) 0%, var(--scrim-mid) 52%, var(--scrim-to) 100%)`
                : `radial-gradient(ellipse 70% 90% at 88% 18%, rgba(37, 99, 235, 0.22), transparent 65%), linear-gradient(135deg, #101420 0%, #0c0e16 100%)`,
            }}
          />
        </div>

        {/* Top row: Shader freshness badge + Customize Banner controls */}
        <div className="relative z-10 flex items-center justify-between gap-3 flex-wrap">
          <div
            className="inline-flex items-center gap-2 px-3 py-1 rounded-full mono-sm text-[11.5px]"
            style={{
              background: shadersReady ? "var(--ok-soft)" : "var(--warn-soft)",
              border: `1px solid ${shadersReady ? "var(--ok-line)" : "var(--warn-line)"}`,
              color: shadersReady ? "var(--ok)" : "var(--warn)",
            }}
          >
            <span className={`l-dot ${shadersReady ? "l-dot-ok" : "l-dot-warn"}`} />
            <span>
              {shadersReady
                ? `Shaders ready · ${consoleProfile}`
                : `Re-warm recommended · ${consoleProfile}`}
            </span>
          </div>

          <div className="flex items-center gap-1.5">
            <button
              type="button"
              className="l-btn !min-h-[28px] !py-0 !px-2.5 text-[11.5px]"
              style={{ background: "rgba(25,27,35,0.82)", color: "#e1e2ed", borderColor: "rgba(225,226,237,0.16)" }}
              onClick={() => void pickBanner()}
            >
              <ImagePlus size={13} /> Customize Banner
            </button>
            {ctx.state?.customHeroBannerPath && (
              <button
                type="button"
                className="l-btn !min-h-[28px] !py-0 !px-2 text-[11.5px]"
                style={{ background: "rgba(25,27,35,0.82)", color: "#e1e2ed", borderColor: "rgba(225,226,237,0.16)" }}
                title="Reset to default banner"
                aria-label="Reset to default banner"
                onClick={() => void resetBanner()}
              >
                <RotateCcw size={13} />
              </button>
            )}
          </div>
        </div>

        {/* Center/bottom hero content */}
        <div className="relative z-10 flex flex-col gap-4 mt-8">
          <div className="flex flex-col gap-1">
            <h1 className="text-[30px] font-bold tracking-tight leading-tight text-white">
              {displayName}
            </h1>
            <p className="text-[12.5px] text-[#c3c6d7]">
              {ctx.resolved?.manifest.publisher
                ? `${ctx.resolved.manifest.publisher} · `
                : ""}
              Profile: {consoleProfile} · {upscalerLabel} · {fgLabel}
            </p>
          </div>

          {/* CTA bar: Authoritative 48px split Play CTA + Warm + Quick Benchmark */}
          <div className="flex items-center gap-2.5 flex-wrap">
            {ctx.running ? (
              <button
                type="button"
                title="Stop the running game"
                className="h-12 px-6 rounded-lg font-semibold text-[14px] inline-flex items-center gap-2.5 cursor-pointer"
                style={{
                  background: "var(--danger-soft)",
                  border: "1px solid var(--danger-line)",
                  color: "var(--danger)",
                }}
                onClick={() => void ctx.stopGame()}
              >
                <Square size={15} fill="currentColor" />
                <span>Stop Game</span>
              </button>
            ) : (
              <div ref={playMenuRef} className="relative inline-flex h-12 rounded-lg">
                <button
                  type="button"
                  disabled={!pathsReady || ctx.warming || ctx.benching || ctx.starting}
                  onClick={() => void ctx.startGame("normal")}
                  className="h-12 pl-6 pr-5 rounded-l-lg font-semibold text-[14.5px] inline-flex items-center gap-2.5 cursor-pointer disabled:opacity-45 disabled:cursor-not-allowed transition-colors duration-100"
                  style={{
                    background: "var(--accent)",
                    color: "#ffffff",
                  }}
                >
                  <Play size={17} fill="currentColor" />
                  <span>{ctx.starting ? "Launching…" : `Play (${consoleProfile})`}</span>
                </button>
                <button
                  type="button"
                  aria-label="More launch options"
                  aria-expanded={playMenuOpen}
                  disabled={!pathsReady || ctx.starting}
                  onClick={() => setPlayMenuOpen((o) => !o)}
                  className="h-12 w-10 rounded-r-lg inline-flex items-center justify-center cursor-pointer disabled:opacity-45"
                  style={{
                    background: "var(--accent-hover)",
                    color: "#ffffff",
                    borderLeft: "1px solid rgba(255,255,255,0.22)",
                  }}
                >
                  <ChevronDown size={15} />
                </button>
                {playMenuOpen && (
                  <div
                    role="menu"
                    className="absolute left-0 top-full mt-1.5 z-40 w-80 rounded-lg p-1 flex flex-col"
                    style={{
                      background: "var(--bg-panel)",
                      border: "var(--border-width) solid var(--border-default)",
                      boxShadow: "var(--shadow)",
                    }}
                  >
                    <button
                      type="button"
                      role="menuitem"
                      className="text-left px-3 py-2 rounded-md text-[12.5px] hover:bg-[var(--bg-hover)] cursor-pointer"
                      onClick={() => {
                        setPlayMenuOpen(false);
                        void ctx.startGame("dredOnly");
                      }}
                    >
                      Launch with DRED (Fast)
                    </button>
                    <button
                      type="button"
                      role="menuitem"
                      className="text-left px-3 py-2 rounded-md text-[12.5px] hover:bg-[var(--bg-hover)] cursor-pointer"
                      onClick={() => {
                        setPlayMenuOpen(false);
                        void ctx.startGame("debugDred30s");
                      }}
                    >
                      Launch Safe Mode (Debug + DRED)
                    </button>
                    <button
                      type="button"
                      role="menuitem"
                      className="text-left px-3 py-2 rounded-md text-[12.5px] hover:bg-[var(--bg-hover)] cursor-pointer"
                      onClick={() => {
                        setPlayMenuOpen(false);
                        void ctx.startGame("cardTimes");
                      }}
                    >
                      Launch GPU Profiler (CARD_TIMES)
                    </button>
                    <button
                      type="button"
                      role="menuitem"
                      className="text-left px-3 py-2 rounded-md text-[12.5px] hover:bg-[var(--bg-hover)] cursor-pointer"
                      onClick={() => {
                        setPlayMenuOpen(false);
                        void ipc.openFolder("game").catch((e) => ctx.notify(errText(e)));
                      }}
                    >
                      Open Game Folder
                    </button>
                    <div
                      className="my-1 mx-2"
                      style={{ borderTop: "var(--border-width) solid var(--border-subtle)" }}
                    />
                    <button
                      type="button"
                      role="menuitem"
                      disabled={savingConsole}
                      title="Overrides the target console profile on launch (Series S saves VRAM; Series X is full quality)."
                      className="text-left px-3 py-2 rounded-md text-[12.5px] hover:bg-[var(--bg-hover)] cursor-pointer disabled:opacity-60 flex items-center justify-between gap-2"
                      onClick={(e) => {
                        e.stopPropagation();
                        void toggleConsoleProfile();
                      }}
                    >
                      <span className="truncate">Console Profile</span>
                      <span
                        className="mono-sm text-[10px] font-semibold px-1.5 py-0.5 rounded flex-none"
                        style={{
                          background: consoleProfile === "Series X" ? "var(--accent-soft)" : "var(--bg-high)",
                          color: consoleProfile === "Series X" ? "var(--accent-2)" : "var(--text-primary)",
                        }}
                      >
                        {consoleProfile}
                      </span>
                    </button>
                    <button
                      type="button"
                      role="menuitemcheckbox"
                      aria-checked={skipToIis}
                      disabled={savingSkipIntro}
                      title={ctx.uiT("play.skipIntroSub")}
                      className="text-left px-3 py-2 rounded-md text-[12.5px] hover:bg-[var(--bg-hover)] cursor-pointer disabled:opacity-60 flex items-center justify-between gap-2"
                      onClick={(e) => {
                        e.stopPropagation();
                        void toggleSkipIntro();
                      }}
                    >
                      <span className="flex items-center gap-2 min-w-0">
                        <input
                          type="checkbox"
                          checked={skipToIis}
                          readOnly
                          tabIndex={-1}
                          className="pointer-events-none"
                        />
                        <span className="truncate">{ctx.uiT("play.skipIntroLabel")}</span>
                      </span>
                      <span
                        className="mono-sm text-[10px] font-semibold px-1.5 py-0.5 rounded flex-none"
                        style={{
                          background: skipToIis ? "var(--accent-soft)" : "var(--bg-high)",
                          color: skipToIis ? "var(--accent-2)" : "var(--text-faint)",
                        }}
                      >
                        {skipToIis ? "ON" : "OFF"}
                      </span>
                    </button>
                    <button
                      type="button"
                      role="menuitemcheckbox"
                      aria-checked={liteRtEnabled}
                      disabled={savingLiteRt}
                      title="Lite RT (LARP_RT=gi): keeps hardware RT GI & local shadows while using fast ambient specular reflections to save VRAM on 8 GB Arc Alchemist."
                      className="text-left px-3 py-2 rounded-md text-[12.5px] hover:bg-[var(--bg-hover)] cursor-pointer disabled:opacity-60 flex items-center justify-between gap-2"
                      onClick={(e) => {
                        e.stopPropagation();
                        void toggleLiteRt();
                      }}
                    >
                      <span className="flex items-center gap-2 min-w-0">
                        <input
                          type="checkbox"
                          checked={liteRtEnabled}
                          readOnly
                          tabIndex={-1}
                          className="pointer-events-none"
                        />
                        <span className="truncate">Lite RT (GI Only)</span>
                      </span>
                      <span
                        className="mono-sm text-[10px] font-semibold px-1.5 py-0.5 rounded flex-none"
                        style={{
                          background: liteRtEnabled ? "var(--accent-soft)" : "var(--bg-high)",
                          color: liteRtEnabled ? "var(--accent-2)" : "var(--text-faint)",
                        }}
                      >
                        {liteRtEnabled ? (liteRtAuto ? "AUTO · ON" : "ON") : "OFF"}
                      </span>
                    </button>
                    <button
                      type="button"
                      role="menuitemcheckbox"
                      aria-checked={cardCompact}
                      disabled={savingCardCompact}
                      title="Card Compact (LARP_CARD_COMPACT=1): 32 MiB buffer heaps instead of 128 MiB, so less video memory stays trapped in half-empty heaps. For 10-12 GB cards. No shader rebuild."
                      className="text-left px-3 py-2 rounded-md text-[12.5px] hover:bg-[var(--bg-hover)] cursor-pointer disabled:opacity-60 flex items-center justify-between gap-2"
                      onClick={(e) => {
                        e.stopPropagation();
                        void toggleCardCompact();
                      }}
                    >
                      <span className="flex items-center gap-2 min-w-0">
                        <input
                          type="checkbox"
                          checked={cardCompact}
                          readOnly
                          tabIndex={-1}
                          className="pointer-events-none"
                        />
                        <span className="truncate">Card Compact (Save VRAM)</span>
                      </span>
                      <span
                        className="mono-sm text-[10px] font-semibold px-1.5 py-0.5 rounded flex-none"
                        style={{
                          background: cardCompact ? "var(--accent-soft)" : "var(--bg-high)",
                          color: cardCompact ? "var(--accent-2)" : "var(--text-faint)",
                        }}
                      >
                        {cardCompact ? "ON" : "OFF"}
                      </span>
                    </button>
                    <div
                      className="px-3 py-2 rounded-md flex flex-col gap-1.5"
                      style={{ borderTop: "var(--border-width) solid var(--border-subtle)" }}
                    >
                      <div className="flex items-center justify-between gap-2 text-[12.5px]">
                        <span className="truncate font-medium">Share Texture Memory</span>
                        <span
                          className="mono-sm text-[10px] font-semibold px-1.5 py-0.5 rounded flex-none"
                          style={{
                            background: aliasShare !== "off" ? "var(--accent-soft)" : "var(--bg-high)",
                            color: aliasShare !== "off" ? "var(--accent-2)" : "var(--text-faint)",
                          }}
                        >
                          {aliasShare.toUpperCase()}
                        </span>
                      </div>
                      <p className="text-[11px] leading-snug text-[var(--text-muted)]">
                        Experimental. Textures the game never uses at the same time share video memory, as on the console. Switch to Off if anything flickers or the game crashes. Full also shares render targets and 3D textures and may lower FPS on Intel.
                      </p>
                      <div
                        role="group"
                        aria-label="Share Texture Memory"
                        className="grid grid-cols-3 gap-1 p-0.5 rounded-md"
                        style={{ background: "var(--bg-high)" }}
                      >
                        {(
                          [
                            { id: "off", label: "Off" },
                            { id: "safe", label: "Safe" },
                            { id: "full", label: "Full (Risky)" },
                          ] as const
                        ).map((opt) => {
                          const active = aliasShare === opt.id;
                          return (
                            <button
                              key={opt.id}
                              type="button"
                              aria-pressed={active}
                              disabled={savingAliasShare}
                              className="px-2 py-1 rounded text-[11px] font-medium whitespace-nowrap cursor-pointer disabled:opacity-60 transition-colors duration-100"
                              style={{
                                background: active ? "var(--accent-soft)" : "transparent",
                                color: active ? "var(--accent-2)" : "var(--text-muted)",
                              }}
                              onClick={(e) => {
                                e.stopPropagation();
                                void setAliasShare(opt.id);
                              }}
                            >
                              {opt.label}
                            </button>
                          );
                        })}
                      </div>
                    </div>
                    {isIntelGpu && (
                      <div
                        className="px-3 py-2 rounded-md flex flex-col gap-1.5"
                        style={{
                          borderTop: "var(--border-width) solid var(--border-subtle)",
                        }}
                      >
                        <div className="flex items-center justify-between gap-2 text-[12.5px]">
                          <span className="truncate font-medium">Compute Overlap</span>
                          <span
                            className="mono-sm text-[10px] font-semibold px-1.5 py-0.5 rounded flex-none"
                            style={{
                              background:
                                dispatchOverlapMode !== "off"
                                  ? "var(--accent-soft)"
                                  : "var(--bg-high)",
                              color:
                                dispatchOverlapMode !== "off"
                                  ? "var(--accent-2)"
                                  : "var(--text-faint)",
                            }}
                          >
                            {dispatchOverlapPill}
                          </span>
                        </div>
                        <p className="text-[11px] leading-snug text-[var(--text-muted)]">
                          Runs independent Intel Arc compute jobs in parallel (+40–68% FPS, no re-warm). Switch to Skinning or Off if a scene flickers.
                        </p>
                        <div
                          role="group"
                          aria-label="Compute Overlap"
                          className="grid grid-cols-[auto_1fr_1fr] gap-1 p-0.5 rounded-md"
                          style={{ background: "var(--bg-high)" }}
                        >
                          {(
                            [
                              { id: "off", label: "Off" },
                              { id: "skinning", label: "Skinning (Safe)" },
                              { id: "all", label: "All (Fastest)" },
                            ] as const
                          ).map((opt) => {
                            const active = dispatchOverlapMode === opt.id;
                            return (
                              <button
                                key={opt.id}
                                type="button"
                                aria-pressed={active}
                                disabled={savingDispatchOverlap}
                                className="px-2 py-1 rounded text-[11px] font-medium whitespace-nowrap cursor-pointer disabled:opacity-60 transition-colors duration-100"
                                style={{
                                  background: active ? "var(--accent-soft)" : "transparent",
                                  color: active ? "var(--accent-2)" : "var(--text-muted)",
                                }}
                                onClick={(e) => {
                                  e.stopPropagation();
                                  void setDispatchOverlap(opt.id);
                                }}
                              >
                                {opt.label}
                              </button>
                            );
                          })}
                        </div>
                      </div>
                    )}
                  </div>
                )}
              </div>
            )}

            {(() => {
              const cores = Math.max(
                1,
                ctx.hardware?.logicalCores ?? (typeof navigator !== "undefined" ? navigator.hardwareConcurrency : 4) ?? 4,
              );
              const fastJobs = Math.max(1, Math.floor(cores * 0.75));
              const warmOptions: { id: WarmSpeedId; label: string; shortLabel: string; detail: string }[] = [
                { id: "auto", label: "Automatic", shortLabel: "Auto", detail: "Balanced default" },
                { id: "quiet", label: "Quiet (4)", shortLabel: "Quiet", detail: "4 threads · cool & silent" },
                { id: "fast", label: `Fast (${fastJobs})`, shortLabel: "Fast", detail: `75% of logical cores (${fastJobs}/${cores})` },
                { id: "max", label: `Max (${cores})`, shortLabel: "Max", detail: `All ${cores} cores · highest RAM use` },
              ];
              const selectedOpt = warmOptions.find((o) => o.id === ctx.warmSpeed) ?? warmOptions[0];
              const warmDisabled = ctx.running || ctx.benching || !ctx.resolved?.larpExe;
              const lowRamWarn = isLowRamForMaxWarm(ctx.warmSpeed, ctx.hardware);
              return (
                <div ref={warmMenuRef} className="relative inline-flex h-12 rounded-lg">
                  <button
                    type="button"
                    className="h-12 pl-4 pr-3.5 rounded-l-lg text-[13.5px] font-medium inline-flex items-center gap-2 cursor-pointer disabled:opacity-45 disabled:cursor-not-allowed transition-colors duration-100"
                    style={{
                      background: "rgba(29,31,39,0.92)",
                      color: "#e1e2ed",
                      border: "1px solid rgba(225,226,237,0.16)",
                    }}
                    disabled={warmDisabled}
                    onClick={() =>
                      ctx.warming
                        ? void ctx.stopWarm()
                        : void ctx.startWarm(undefined, resolveWarmJobs(ctx.warmSpeed, ctx.hardware))
                    }
                  >
                    <Flame size={15} style={{ color: ctx.warming ? "var(--warn)" : "var(--accent-2)" }} />
                    <span>
                      {ctx.warming
                        ? `Warming ${ctx.warmProgress?.done ?? 0}/${ctx.warmProgress?.total || "?"}…`
                        : ctx.warmSpeed === "auto"
                          ? "Pre-compile Shaders"
                          : `Pre-compile · ${selectedOpt.shortLabel}`}
                    </span>
                    {lowRamWarn && !ctx.warming && (
                      <AlertTriangle size={13} style={{ color: "var(--warn)" }} aria-label="Low RAM warning" />
                    )}
                  </button>
                  <button
                    type="button"
                    aria-label="Shader Warm Mode"
                    aria-expanded={warmMenuOpen}
                    disabled={warmDisabled || ctx.warming}
                    onClick={() => setWarmMenuOpen((o) => !o)}
                    className="h-12 w-9 rounded-r-lg inline-flex items-center justify-center cursor-pointer disabled:opacity-45 disabled:cursor-not-allowed transition-colors duration-100"
                    style={{
                      background: "rgba(29,31,39,0.92)",
                      color: "#e1e2ed",
                      borderTop: "1px solid rgba(225,226,237,0.16)",
                      borderRight: "1px solid rgba(225,226,237,0.16)",
                      borderBottom: "1px solid rgba(225,226,237,0.16)",
                      borderLeft: "1px solid rgba(225,226,237,0.12)",
                    }}
                  >
                    <ChevronDown size={14} />
                  </button>
                  {warmMenuOpen && (
                    <div
                      role="menu"
                      aria-label="Shader Warm Mode"
                      className="absolute left-0 top-full mt-1.5 z-40 w-64 rounded-lg p-1.5 flex flex-col gap-0.5"
                      style={{
                        background: "var(--bg-panel)",
                        border: "var(--border-width) solid var(--border-default)",
                        boxShadow: "var(--shadow)",
                      }}
                    >
                      <div
                        className="px-2.5 py-1 text-[10.5px] font-semibold uppercase tracking-wider"
                        style={{ color: "var(--text-faint)" }}
                      >
                        Shader Warm Mode
                      </div>
                      {warmOptions.map((opt) => {
                        const active = ctx.warmSpeed === opt.id;
                        const optLowRam = isLowRamForMaxWarm(opt.id, ctx.hardware);
                        return (
                          <button
                            key={opt.id}
                            type="button"
                            role="menuitemradio"
                            aria-checked={active}
                            className="text-left px-2.5 py-2 rounded-md cursor-pointer hover:bg-[var(--bg-hover)] flex items-start justify-between gap-2"
                            style={active ? { background: "var(--accent-soft)" } : undefined}
                            onClick={() => {
                              ctx.setWarmSpeed(opt.id);
                              setWarmMenuOpen(false);
                            }}
                          >
                            <div className="min-w-0">
                              <div className="flex items-center gap-1.5 text-[12.5px] font-semibold" style={{ color: active ? "var(--accent-2)" : "var(--text-primary)" }}>
                                <span>{opt.label}</span>
                                {optLowRam && (
                                  <span
                                    className="l-badge text-[10px] inline-flex items-center gap-1"
                                    style={{ color: "var(--warn)", borderColor: "var(--warn-line)", background: "var(--warn-soft)" }}
                                  >
                                    <AlertTriangle size={10} /> Low RAM
                                  </span>
                                )}
                              </div>
                              <div className="text-[11px]" style={{ color: "var(--text-muted)" }}>
                                {opt.detail}
                              </div>
                            </div>
                            {active && <CheckCircle2 size={14} className="flex-none mt-0.5" style={{ color: "var(--accent-2)" }} />}
                          </button>
                        );
                      })}
                    </div>
                  )}
                </div>
              );
            })()}

            <button
              type="button"
              className="l-btn h-12 px-4"
              style={{
                background: "rgba(29,31,39,0.92)",
                color: "#e1e2ed",
                borderColor: "rgba(225,226,237,0.16)",
              }}
              disabled={!pathsReady || ctx.running || ctx.warming || ctx.benching || ctx.starting}
              onClick={() => ctx.setPage("benchmark")}
            >
              <Activity size={15} style={{ color: "var(--accent-2)" }} />
              <span>Quick Benchmark</span>
            </button>

            <button
              type="button"
              className="l-btn h-12 px-4"
              style={{
                background: "rgba(29,31,39,0.92)",
                color: "#e1e2ed",
                borderColor: "rgba(225,226,237,0.16)",
              }}
              onClick={() => openIncident(Boolean(ctx.crashDiagnosis))}
            >
              <FileArchive size={15} style={{ color: "var(--accent-2)" }} />
              <span>Export Logs ZIP</span>
            </button>

            <div className="ml-auto flex items-center gap-1.5 flex-wrap">
              {QUICK_PROFILES.map((qp) => {
                const active = activeProfileLabel === qp.id;
                return (
                  <button
                    key={qp.id}
                    type="button"
                    disabled={ctx.disabled}
                    onClick={() => void ctx.openPreset(qp.id)}
                    className="h-8 px-3 rounded-md text-[12px] font-medium cursor-pointer transition-colors duration-100 disabled:opacity-45"
                    style={{
                      background: active ? "rgba(37,99,235,0.22)" : "rgba(25,27,35,0.78)",
                      border: `1px solid ${active ? "rgba(180,197,255,0.45)" : "rgba(225,226,237,0.12)"}`,
                      color: active ? "#b4c5ff" : "#c3c6d7",
                    }}
                  >
                    {qp.label}
                  </button>
                );
              })}
              {activeProfileLabel === "custom" && (
                <button
                  type="button"
                  onClick={() => ctx.setPage("graphics")}
                  className="h-8 px-3 rounded-md text-[12px] font-medium cursor-pointer"
                  style={{
                    background: "rgba(37,99,235,0.22)",
                    border: "1px solid rgba(180,197,255,0.45)",
                    color: "#b4c5ff",
                  }}
                >
                  Custom
                </button>
              )}
            </div>
          </div>
          {!ctx.running && ctaDisabledReason && (
            <div className="text-[11.5px] flex items-center gap-1.5" style={{ color: "var(--warn)" }}>
              <AlertTriangle size={13} className="flex-none" />
              <span>{ctaDisabledReason}</span>
            </div>
          )}
        </div>
      </section>

      {/* Auto Post-Crash Diagnosis Card */}
      {ctx.crashDiagnosis && !ctx.running && (
        <div
          className="l-card p-4 flex flex-col gap-2.5"
          role="alert"
          style={{
            background: "var(--danger-soft)",
            border: "1px solid var(--danger-line)",
          }}
        >
          <div className="flex items-start justify-between gap-3">
            <div className="flex items-start gap-2.5 min-w-0">
              <AlertTriangle size={17} style={{ color: "var(--danger)" }} className="flex-none mt-0.5" />
              <div className="min-w-0">
                <div className="flex items-center gap-2 flex-wrap">
                  <h2 className="font-semibold text-[13.5px]" style={{ color: "var(--danger)" }}>
                    Last Run Crash Diagnosis: {ctx.crashDiagnosis.title}
                  </h2>
                  {ctx.crashDiagnosis.exitCode != null && (
                    <span className="mono-sm text-[10.5px] opacity-80" style={{ color: "var(--danger)" }}>
                      Exit {ctx.crashDiagnosis.exitCode}
                    </span>
                  )}
                </div>
                {(ctx.crashDiagnosis.reasonCode ||
                  ctx.crashDiagnosis.buildCommit ||
                  ctx.crashDiagnosis.vramSummary ||
                  ctx.crashDiagnosis.inFlightSummary ||
                  ctx.crashDiagnosis.hangingShader ||
                  ctx.crashDiagnosis.kind === "device_removed") && (
                  <div className="flex items-center gap-1.5 flex-wrap mt-1.5">
                    {ctx.crashDiagnosis.reasonCode && (
                      <span
                        className="mono-sm text-[10.5px] px-1.5 py-0.5 rounded"
                        style={{
                          background: "rgba(0,0,0,0.18)",
                          border: "1px solid var(--danger-line)",
                          color: "var(--text-primary)",
                        }}
                      >
                        {ctx.crashDiagnosis.reasonCode}
                      </span>
                    )}
                    {ctx.crashDiagnosis.buildCommit && (
                      <span
                        className="mono-sm text-[10.5px] px-1.5 py-0.5 rounded"
                        style={{
                          background: "rgba(0,0,0,0.18)",
                          border: "1px solid var(--danger-line)",
                          color: "var(--text-primary)",
                        }}
                      >
                        commit {ctx.crashDiagnosis.buildCommit}
                      </span>
                    )}
                    {ctx.crashDiagnosis.vramSummary && (
                      <span
                        className="mono-sm text-[10.5px] px-1.5 py-0.5 rounded"
                        style={{
                          background: "rgba(0,0,0,0.18)",
                          border: "1px solid var(--danger-line)",
                          color: "var(--text-primary)",
                        }}
                      >
                        VRAM {ctx.crashDiagnosis.vramSummary}
                      </span>
                    )}
                    {ctx.crashDiagnosis.inFlightSummary && (
                      <span
                        className="mono-sm text-[10.5px] px-1.5 py-0.5 rounded"
                        style={{
                          background: "rgba(0,0,0,0.18)",
                          border: "1px solid var(--danger-line)",
                          color: "var(--text-primary)",
                        }}
                      >
                        {ctx.crashDiagnosis.inFlightSummary}
                      </span>
                    )}
                    <span
                      className="mono-sm text-[10.5px] px-1.5 py-0.5 rounded"
                      style={{
                        background: "rgba(0,0,0,0.18)",
                        border: "1px solid var(--danger-line)",
                        color: "var(--text-primary)",
                      }}
                    >
                      {ctx.crashDiagnosis.hangingShader
                        ? `DRED: ${ctx.crashDiagnosis.hangingShader}`
                        : ctx.crashDiagnosis.dredEnabled
                          ? "DRED: on"
                          : "DRED: off"}
                    </span>
                  </div>
                )}
                <p className="text-[12.5px] mt-1.5 break-words" style={{ color: "var(--text-primary)" }}>
                  {ctx.crashDiagnosis.cause}
                </p>
                <p className="text-[12px] mt-0.5" style={{ color: "var(--text-muted)" }}>
                  Fix: {ctx.crashDiagnosis.fix}
                </p>
              </div>
            </div>
            <button
              type="button"
              aria-label="Dismiss crash diagnosis"
              className="l-btn l-btn-ghost !min-h-[26px] !w-[26px] !p-0 flex-none"
              onClick={ctx.dismissCrashDiagnosis}
            >
              <X size={14} />
            </button>
          </div>
          <div className="flex items-center gap-2 flex-wrap pl-6">
            {ctx.crashDiagnosis.actions.includes("launch_dred_only") && (
              <button
                type="button"
                className="l-btn l-btn-primary !min-h-[28px] !py-0 text-[12px]"
                onClick={() => void ctx.startGame("dredOnly")}
              >
                Relaunch with DRED (Fast)
              </button>
            )}
            {ctx.crashDiagnosis.actions.includes("launch_dred") && (
              <button
                type="button"
                className="l-btn !min-h-[28px] !py-0 text-[12px]"
                onClick={() => void ctx.startGame("debugDred30s")}
              >
                Debug + DRED (Slow)
              </button>
            )}
            {ctx.crashDiagnosis.actions.includes("open_doctor") && (
              <button
                type="button"
                className="l-btn !min-h-[28px] !py-0 text-[12px]"
                onClick={() => ctx.setPage("doctor")}
              >
                Open System Check
              </button>
            )}
            {ctx.crashDiagnosis.actions.includes("open_graphics_stream") && (
              <button
                type="button"
                className="l-btn !min-h-[28px] !py-0 text-[12px]"
                onClick={() => ctx.jumpTo("stream_budget", "graphics", "start")}
              >
                Fix Stream Budget
              </button>
            )}
            {ctx.crashDiagnosis.actions.includes("save_zip") && (
              <button
                type="button"
                className="l-btn !min-h-[28px] !py-0 text-[12px]"
                onClick={() => openIncident(true)}
              >
                Fix or report a problem
              </button>
            )}
            <button
              type="button"
              className="l-btn !min-h-[28px] !py-0 text-[12px]"
              onClick={() => void handleCopySupportSummary()}
            >
              <Copy size={12} />
              {copiedSummary ? "Copied!" : "Copy Support Summary"}
            </button>
          </div>
        </div>
      )}

      {/* Defensive Banner: Active Manual Budget CLI Overrides in state.json */}
      {activeBudgetOverrides.length > 0 && (
        <div
          className="rounded-lg px-4 py-2.5 flex items-center justify-between gap-3 text-[12.5px]"
          role="alert"
          style={{
            background: "var(--warn-soft)",
            border: "1px solid var(--warn-line)",
            color: "var(--warn)",
          }}
        >
          <span className="flex items-center gap-2 min-w-0">
            <AlertTriangle size={15} className="flex-none" />
            <span>
              Active CLI override in state.json:{" "}
              <span className="mono-sm font-semibold">{activeBudgetOverrides.join(" · ")}</span>{" "}
              (overrides Graphics settings).
            </span>
          </span>
          <button
            type="button"
            className="l-btn !min-h-[26px] !py-0 text-[12px] flex-none whitespace-nowrap"
            disabled={clearingBudgetOverrides}
            onClick={() => void clearBudgetOverrides()}
          >
            Clear Override
          </button>
        </div>
      )}

      {/* Smart Startup System Check Alert Strip (renders nothing when healthy) */}
      {!ctx.running && !ctx.warming && !doctorAlertDismissed && doctorAlerts.first && (
        <div
          className="rounded-lg px-3.5 py-2 flex items-center justify-between gap-3 text-[12.5px]"
          role="status"
          style={{
            background: doctorAlerts.hasProblem ? "var(--danger-soft)" : "var(--warn-soft)",
            border: `1px solid ${doctorAlerts.hasProblem ? "var(--danger-line)" : "var(--warn-line)"}`,
            color: doctorAlerts.hasProblem ? "var(--danger)" : "var(--warn)",
          }}
        >
          <div className="flex items-center gap-2 min-w-0 truncate">
            <AlertTriangle size={14} className="flex-none" />
            <span className="font-semibold flex-none">
              {doctorAlerts.list.length} System {doctorAlerts.list.length === 1 ? "Check" : "Checks"}:
            </span>
            <span className="truncate opacity-95">
              {doctorAlerts.first.title} — {doctorAlerts.first.detail}
            </span>
          </div>
          <div className="flex items-center gap-1.5 flex-none">
            <button
              type="button"
              className="l-btn !min-h-[24px] !py-0 !px-2.5 text-[11.5px] whitespace-nowrap"
              onClick={() => ctx.setPage("doctor")}
            >
              Open System Check →
            </button>
            <button
              type="button"
              aria-label="Dismiss system check alert"
              className="l-btn l-btn-ghost !min-h-[24px] !w-[24px] !p-0"
              onClick={() => setDoctorAlertDismissed(true)}
            >
              <X size={13} />
            </button>
          </div>
        </div>
      )}

      {/* Triggered Hardware Warnings Only */}
      {(rebarOff || vramHigh) && (
        <div className="flex flex-col gap-2">
          {rebarOff && (
            <div
              className="rounded-lg px-4 py-2.5 flex items-center gap-2.5 text-[12.5px]"
              style={{
                background: "var(--warn-soft)",
                border: "1px solid var(--warn-line)",
                color: "var(--warn)",
              }}
            >
              <AlertTriangle size={15} className="flex-none" />
              <span>D3D12 did not report GPU Upload Heap support. This check cannot confirm BIOS ReBAR settings.</span>
            </div>
          )}
          {vramHigh && (
            <div
              className="rounded-lg px-4 py-2.5 flex items-center justify-between gap-2.5 text-[12.5px]"
              style={{
                background: "var(--danger-soft)",
                border: "1px solid var(--danger-line)",
                color: "var(--danger)",
              }}
            >
              <span className="flex items-center gap-2">
                <AlertTriangle size={15} className="flex-none" />
                Estimated VRAM ({formatGb(ctx.vramEstimate.estimatedMb)}) exceeds safe adapter budget ({formatGb(ctx.vramEstimate.budgetMb)}).
              </span>
              <button type="button" className="l-btn !min-h-[26px] !py-0 text-[12px]" onClick={() => ctx.setPage("graphics")}>
                Tune Graphics
              </button>
            </div>
          )}
        </div>
      )}

      {/* Slim 4-Card Real-Telemetry Strip (20px mono-lg, zero fake temps/clocks) */}
      <section className="grid grid-cols-2 lg:grid-cols-4 gap-3">
        <TelemetryCard
          label="Upscaler Stack"
          value={upscalerLabel}
          sub={`${fgLabel} · ${consoleProfile}`}
        />
        <TelemetryCard
          label="VRAM Headroom"
          value={`${formatGb(ctx.vramEstimate.estimatedMb)} / ${formatGb(ctx.vramEstimate.budgetMb)}`}
          sub={
            ctx.vramEstimate.headroomMb >= 0
              ? `Est. · ${formatGb(ctx.vramEstimate.headroomMb)} headroom · DXGI`
              : `Est. · ${formatGb(Math.abs(ctx.vramEstimate.headroomMb))} over budget`
          }
          tone={ctx.vramEstimate.status === "over" ? "danger" : ctx.vramEstimate.status === "warn" ? "warn" : "ok"}
        />
        <TelemetryCard
          label="Shader Cache"
          value={ctx.cacheInfo ? fmtBytes(cacheBytes) : ctx.extrasStatus.cache === "loading" ? "Scanning…" : "—"}
          sub={
            ctx.cacheInfo ? (
              <span className="inline-flex items-center gap-1.5 flex-wrap">
                <span>{`${cacheFiles.toLocaleString()} cached files · ${shadersReady ? "Ready" : "Empty"}`}</span>
                {(ctx.cacheInfo.staleBytes ?? 0) > 0 && (
                  <span
                    className="inline-flex items-center rounded px-1.5 py-0.5 text-[10.5px] font-semibold tnum"
                    style={{
                      color: "var(--warn)",
                      border: "1px solid var(--warn-line, var(--warn))",
                      background: "color-mix(in srgb, var(--warn) 12%, transparent)",
                    }}
                  >
                    {fmtBytes(ctx.cacheInfo.staleBytes ?? 0)} old cache
                  </span>
                )}
              </span>
            ) : (
              "Awaiting cache scan"
            )
          }
          footer={
            confirmCleanCache ? (
              <div className="mt-2 flex flex-col gap-1.5 pt-2" style={{ borderTop: "1px solid var(--border-subtle)" }}>
                <span className="text-[11px] leading-snug" style={{ color: "var(--warn)" }}>
                  Deletes compiled shaders/blobs &amp; warm-bad.txt; keeps saves and discovery lists
                </span>
                <div className="flex items-center gap-1.5">
                  <button
                    type="button"
                    className="l-btn !min-h-[28px] !px-2.5 text-[12px] font-medium"
                    style={{ borderColor: "var(--danger-line)", color: "var(--danger)" }}
                    disabled={cleaningCache || pruningCache || ctx.running || ctx.warming || ctx.benching || ctx.starting}
                    onClick={() => void handleCleanCache()}
                  >
                    {cleaningCache ? "Cleaning…" : "Confirm Clean"}
                  </button>
                  <button
                    type="button"
                    className="l-btn !min-h-[28px] !px-2.5 text-[12px]"
                    disabled={cleaningCache}
                    onClick={() => setConfirmCleanCache(false)}
                  >
                    Cancel
                  </button>
                </div>
              </div>
            ) : (
              <div className="mt-2 flex items-center gap-1.5 flex-wrap">
                <button
                  type="button"
                  className="l-btn !min-h-[28px] !px-2.5 text-[12px] font-medium"
                  style={
                    (ctx.cacheInfo?.staleBytes ?? 0) > 0
                      ? {
                          borderColor: "var(--warn-line, var(--warn))",
                          color: "var(--warn)",
                          background: "color-mix(in srgb, var(--warn) 10%, transparent)",
                        }
                      : undefined
                  }
                  disabled={
                    pruningCache ||
                    cleaningCache ||
                    ctx.running ||
                    ctx.warming ||
                    ctx.benching ||
                    ctx.starting ||
                    (ctx.cacheInfo?.staleBytes ?? 0) === 0
                  }
                  title={
                    (ctx.cacheInfo?.staleBytes ?? 0) > 0
                      ? `Safely remove ${(ctx.cacheInfo?.staleFiles ?? 0).toLocaleString()} stale driver/blob files without re-warming`
                      : "No old driver blobs or quarantined shaders found"
                  }
                  onClick={() => void handlePruneOldCache()}
                >
                  <Sparkles size={13} />{" "}
                  {pruningCache
                    ? "Pruning…"
                    : (ctx.cacheInfo?.staleBytes ?? 0) > 0
                      ? `Prune Old (${fmtBytes(ctx.cacheInfo?.staleBytes ?? 0)})`
                      : "Prune Old"}
                </button>
                <button
                  type="button"
                  className="l-btn !min-h-[28px] !px-2.5 text-[12px] font-medium"
                  style={{
                    borderColor: "var(--danger-line, var(--warn))",
                    color: "var(--danger)",
                    background: "color-mix(in srgb, var(--danger) 8%, transparent)",
                  }}
                  disabled={
                    cleaningCache ||
                    pruningCache ||
                    ctx.running ||
                    ctx.warming ||
                    ctx.benching ||
                    ctx.starting ||
                    !ctx.cacheInfo?.cache?.exists
                  }
                  onClick={() => setConfirmCleanCache(true)}
                >
                  <Trash2 size={13} /> Clean All
                </button>
              </div>
            )
          }
        />
        <TelemetryCard
          label="Latest Benchmark"
          value={latestBenchAvg != null ? `${latestBenchAvg.toFixed(2)} FPS` : "—"}
          sub={
            latestBench && latestBenchLow != null
              ? `1% low: ${latestBenchLow.toFixed(2)} · ${latestBench.routeName}`
              : "No runs yet · Ctrl+7"
          }
        />
      </section>

      {/* Balanced Lower Grid (items-start — zero hollow flex-1 voids) */}
      <section className="grid grid-cols-1 lg:grid-cols-12 gap-3 items-start">
        {/* Saves & Backups Compact Card */}
        <div className="l-card p-4 lg:col-span-5 flex flex-col gap-3">
          <div className="flex items-center justify-between gap-3">
            <div className="flex items-center gap-2 min-w-0">
              <History size={16} style={{ color: "var(--accent-2)" }} className="flex-none" />
              <div className="min-w-0">
                <h2 className="font-semibold text-[14px] leading-tight">Saves &amp; Backups</h2>
                <p className="text-[11.5px] whitespace-nowrap" style={{ color: "var(--text-muted)" }}>
                  {ctx.state?.activeProfile ?? "default"} · {ctx.slots.length} {ctx.slots.length === 1 ? "slot" : "slots"} · {ctx.snapshots.length} {ctx.snapshots.length === 1 ? "backup" : "backups"}
                </p>
              </div>
            </div>
            <button
              type="button"
              className="l-btn flex-none whitespace-nowrap"
              onClick={() => ctx.setPage("saves")}
            >
              Manage Saves <ArrowRight size={13} />
            </button>
          </div>
          {ctx.snapshots.length > 0 ? (
            <div
              className="px-3 py-2 rounded-md flex items-center justify-between gap-3 text-[12px]"
              style={{
                background: "var(--bg-card-2)",
                border: "var(--border-width) solid var(--border-subtle)",
              }}
            >
              <span className="truncate font-medium">
                Latest: {ctx.snapshots[0].trigger.replaceAll("_", " ")}
              </span>
              <span className="mono-sm flex-none" style={{ color: "var(--text-muted)" }}>
                {fmtEpoch(ctx.snapshots[0].createdEpoch, ctx.resolvedLocale)}
              </span>
            </div>
          ) : (
            <p className="text-[12px]" style={{ color: "var(--text-muted)" }}>
              Automatic snapshots run before launch, on save commits, and on clean exit.
            </p>
          )}
        </div>

        {/* Truthful Collapsible Paths Setup */}
        <div ref={pathsCardRef} className="l-card lg:col-span-7 overflow-hidden">
          <button
            type="button"
            aria-expanded={pathsOpen}
            onClick={() => setPathsOpen((o) => !o)}
            className="w-full px-4 py-3 flex items-center justify-between gap-3 text-left cursor-pointer hover:bg-[var(--bg-hover)] transition-colors duration-100"
          >
            <div className="flex items-center gap-2 min-w-0">
              {pathsOpen ? <ChevronDown size={15} /> : <ChevronRight size={15} />}
              <span className="font-semibold text-[14px]">Paths Setup</span>
              <span
                className="l-badge text-[10.5px]"
                style={
                  pathsReady
                    ? { color: "var(--ok)", borderColor: "var(--ok-line)", background: "var(--ok-soft)" }
                    : { color: "var(--warn)", borderColor: "var(--warn-line)", background: "var(--warn-soft)" }
                }
              >
                {pathsReady ? "All Verified" : "Action Needed"}
              </span>
            </div>
            <span className="mono-sm text-[11px] truncate hidden sm:inline" style={{ color: "var(--text-faint)" }}>
              {ctx.resolved?.gameExe ? "Game Exe · larp.exe · Cache · Data" : "Click to configure"}
            </span>
          </button>

          {pathsOpen && (
            <div className="px-4 pb-4 pt-1 flex flex-col gap-2.5" style={{ borderTop: "var(--border-width) solid var(--border-subtle)" }}>
              {PATH_FIELDS.map((field) => (
                <div key={field.key} className="flex flex-col gap-1">
                  <div className="flex items-center justify-between gap-2 text-[11.5px]">
                    <span className="font-medium" style={{ color: "var(--text-primary)" }}>{field.label}</span>
                    {validations[field.kind] && (
                      <span style={{ color: "var(--danger)" }}>{validations[field.kind]}</span>
                    )}
                  </div>
                  <div className="flex items-center gap-2">
                    <input
                      className="l-input flex-1 min-w-0 mono-sm text-[11.5px]"
                      value={paths[field.key] ?? ""}
                      placeholder={field.hint}
                      onChange={(e) => {
                        dirtyPathsRef.current[field.key] = true;
                        setPaths((prev) => ({ ...prev, [field.key]: e.target.value }));
                      }}
                    />
                    <button type="button" className="l-btn flex-none" onClick={() => void browsePath(field)}>
                      <FolderOpen size={13} /> Browse
                    </button>
                  </div>
                </div>
              ))}
              {ctx.resolved?.gameExe && (
                <div className="text-[11px] mono-sm truncate" style={{ color: "var(--text-muted)" }}>
                  Resolved executable: {ctx.resolved.gameExe}
                </div>
              )}
              <div className="flex items-center justify-end gap-2 pt-1">
                <button type="button" className="l-btn l-btn-primary" onClick={() => void savePaths()}>
                  Save Paths
                </button>
              </div>
            </div>
          )}
        </div>
      </section>

      {/* Collapsible Live Log Drawer */}
      <section className="l-card overflow-hidden">
        <div className="flex items-center justify-between px-4 py-2.5">
          <button
            type="button"
            aria-expanded={logOpen}
            onClick={() => setLogOpen((o) => !o)}
            className="flex items-center gap-2 text-[13px] font-semibold cursor-pointer"
          >
            {logOpen ? <ChevronDown size={15} /> : <ChevronRight size={15} />}
            <span>Live Log</span>
            <span className="mono-sm text-[11px]" style={{ color: "var(--text-faint)" }}>
              {ctx.logs.length} line(s)
            </span>
          </button>
          <div className="flex items-center gap-2 flex-wrap">
            <button
              type="button"
              className="l-btn l-btn-ghost !min-h-[26px] !px-2 text-[11.5px]"
              onClick={(e) => {
                e.stopPropagation();
                openIncident(Boolean(ctx.crashDiagnosis));
              }}
            >
              <MonitorDown size={12} /> Fix or Report
            </button>
            <button
              type="button"
              className="l-btn l-btn-ghost !min-h-[26px] !px-2 text-[11.5px]"
              onClick={(e) => {
                e.stopPropagation();
                void ipc.openFolder("logs").catch((err) => ctx.notify(errText(err)));
              }}
            >
              <FolderOpen size={12} /> Open Logs
            </button>
            {logOpen && (
              <>
                <label className="flex items-center gap-1.5 text-[11.5px]" style={{ color: "var(--text-muted)" }}>
                  <input
                    type="checkbox"
                    checked={autoScroll}
                    onChange={(e) => setAutoScroll(e.target.checked)}
                  />
                  Auto-scroll
                </label>
                <button type="button" className="l-btn l-btn-ghost !min-h-[26px] !px-2 text-[11.5px]" onClick={ctx.clearLogs}>
                  <Trash2 size={12} /> Clear
                </button>
              </>
            )}
          </div>
        </div>
        {logOpen && (
          <div
            ref={logRef}
            className="px-4 py-2.5 max-h-52 overflow-y-auto mono-sm text-[11px] leading-relaxed"
            style={{
              background: "var(--bg-lowest)",
              borderTop: "var(--border-width) solid var(--border-subtle)",
              color: "var(--text-muted)",
            }}
          >
            {ctx.logs.length === 0 ? (
              <div>No log output yet this session.</div>
            ) : (
              ctx.logs.map((line, i) => (
                <div key={i} className="whitespace-pre-wrap break-all">
                  {line}
                </div>
              ))
            )}
          </div>
        )}
      </section>
    </div>
  );
}

function TelemetryCard({
  label,
  value,
  sub,
  tone,
  footer,
}: {
  label: string;
  value: string;
  sub: React.ReactNode;
  tone?: "ok" | "warn" | "danger";
  footer?: React.ReactNode;
}) {
  const accentColor =
    tone === "danger"
      ? "var(--danger)"
      : tone === "warn"
        ? "var(--warn)"
        : tone === "ok"
          ? "var(--ok)"
          : "var(--text-primary)";
  return (
    <div className="l-card px-4 py-3 flex flex-col gap-0.5 min-w-0">
      <div className="text-[11px] font-medium uppercase tracking-[0.06em]" style={{ color: "var(--text-faint)" }}>
        {label}
      </div>
      <div className="mono-lg truncate" style={{ color: accentColor }}>
        {value}
      </div>
      <div className="text-[11.5px] leading-snug" style={{ color: "var(--text-muted)" }}>
        {sub}
      </div>
      {footer}
    </div>
  );
}
