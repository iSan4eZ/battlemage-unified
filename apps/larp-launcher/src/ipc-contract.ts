/**
 * Frozen TypeScript IPC Contract for `larp-launcher` (Tauri v2).
 *
 * Matches every `#[tauri::command]`, DTO, and event in
 * `apps/larp-launcher/src-tauri/src/` 1:1.
 * Frontend work in Commit 3 builds strictly against this contract.
 */

import { invoke } from "@tauri-apps/api/core";
import { listen, type UnlistenFn } from "@tauri-apps/api/event";

// ---------------------------------------------------------------------------
// Events
// ---------------------------------------------------------------------------

export const IPC_EVENTS = {
  STATUS: "larp://status",
  LOG: "larp://log",
  SESSION_ENDED: "larp://session-ended",
  CLOSE_REQUESTED: "larp://close-requested",
  SAVE_SNAPSHOT: "larp://save-snapshot",
  WARM_PROGRESS: "larp://warm-progress",
  BENCH_PROGRESS: "larp://bench-progress",
} as const;

export interface GameStatusPayload {
  running: boolean;
  pid: number | null;
  mode: LaunchMode | null;
  startedEpoch: number | null;
  message: string;
}

export interface LogLinePayload {
  stream: string;
  text: string;
}

export interface SessionEndedPayload {
  exitCode: number | null;
  durationSecs: number;
  lastSessionFps: number | null;
  telemetry: SessionTelemetry;
  settings: AllSettingsSnapshot | null;
  afterExitSnapshot: SnapshotInfo | null;
  error: string | null;
}

export interface CloseRequestedPayload {
  running: boolean;
  pid: number | null;
  message: string;
}

export type WarmStageKind =
  | "idle"
  | "shaders"
  | "pipelines"
  | "done"
  | "cancelled"
  | "error";

export interface WarmProgressPayload {
  running: boolean;
  stage: WarmStageKind;
  done: number;
  total: number;
  cached: number;
  built: number;
  failed: number;
  elapsedMs: number | null;
  message: string;
}

export type BenchRunStatus = "idle" | "running" | "done" | "cancelled" | "error";

export interface BenchZoneDto {
  index: number;
  name: string;
  samples: number;
  avgFps: number;
  low1pctFps: number;
  medianMs: number;
  p99Ms: number;
  minMs: number;
  maxMs: number;
  shotFile: string | null;
}

export interface BenchStatsDto {
  samples: number;
  avgFps: number;
  low1pctFps: number;
  medianMs: number;
  p99Ms: number;
  minMs: number;
  maxMs: number;
}

export interface BenchReportDto {
  id: string;
  fileName: string;
  path: string;
  schemaVersion: number;
  timestampUtc: string;
  commitSha: string;
  routeName: string;
  adapterName: string | null;
  driverVersion: string | null;
  consoleProfile: string;
  shotsEnabled: boolean;
  shotsDir: string | null;
  zones: BenchZoneDto[];
  total: BenchStatsDto | null;
}

export interface BenchRouteInfo {
  path: string;
  name: string;
  zoneCount: number;
  zoneNames: string[];
}

export interface BenchProgressPayload {
  running: boolean;
  status: BenchRunStatus;
  routeName: string;
  currentZoneIndex: number;
  totalZones: number;
  currentZoneName: string;
  completedZones: BenchZoneDto[];
  elapsedMs: number;
  shotsEnabled: boolean;
  reportPath: string | null;
  message: string;
}

export interface EventPayloads {
  [IPC_EVENTS.STATUS]: GameStatusPayload;
  [IPC_EVENTS.LOG]: LogLinePayload;
  [IPC_EVENTS.SESSION_ENDED]: SessionEndedPayload;
  [IPC_EVENTS.CLOSE_REQUESTED]: CloseRequestedPayload;
  [IPC_EVENTS.SAVE_SNAPSHOT]: SnapshotInfo;
  [IPC_EVENTS.WARM_PROGRESS]: WarmProgressPayload;
  [IPC_EVENTS.BENCH_PROGRESS]: BenchProgressPayload;
}

export function onLauncherEvent<K extends keyof EventPayloads>(
  event: K,
  handler: (payload: EventPayloads[K]) => void,
): Promise<UnlistenFn> {
  return listen<EventPayloads[K]>(event, (e) => handler(e.payload));
}

// ---------------------------------------------------------------------------
// Schema & Embedded Locales DTOs (`schema.rs`)
// ---------------------------------------------------------------------------

export type SettingPageDto = "picture" | "untested";

export type SettingWhenDto =
  | { kind: "now" }
  | { kind: "reset" }
  | { kind: "start"; reason: string };

export interface SettingChoiceDto {
  text: string;
  value: number;
}

export interface SettingDto {
  key: string;
  page: SettingPageDto;
  label: string;
  about: string;
  choices: SettingChoiceDto[];
  when: SettingWhenDto;
  env: string | null;
  defaultValue: string | null;
  inBlock: boolean;
  noReader: boolean;
  untestedTab: number | null;
}

export type StartStoreDto = "menu" | "controls";

export interface StartChoiceDto {
  value: string;
  labelKey: string;
}

export interface StartDto {
  key: string;
  store: StartStoreDto;
  values: StartChoiceDto[];
  defaultIndex: number;
  defaultValue: string;
  first: string | null;
}

export interface RenamedKeyDto {
  old: string;
  new: string;
}

export interface LayoutSectionDto {
  titleKey: string;
  keys: string[];
}

export interface LayoutTabDto {
  titleKey: string;
  sections: LayoutSectionDto[];
}

export interface LocaleCatalogDto {
  tag: string;
  name: string;
  aliases: string[];
  messages: Record<string, string>;
}

export interface QualityPresetEntryDto {
  key: string;
  value: string;
}

export interface QualityPresetDto {
  id: string;
  labelKey: string;
  aboutKey: string;
  entries: QualityPresetEntryDto[];
}

export interface SchemaBundle {
  settings: SettingDto[];
  starts: StartDto[];
  renamedKeys: RenamedKeyDto[];
  layout: LayoutTabDto[];
  untestedTabs: string[];
  layerKeys: string[];
  qualityPresets: QualityPresetDto[];
  locales: LocaleCatalogDto[];
}

// ---------------------------------------------------------------------------
// State & Paths DTOs (`state.rs`, `paths.rs`)
// ---------------------------------------------------------------------------

export interface ConfiguredPaths {
  gameDir: string | null;
  larpExe: string | null;
  dataDir: string | null;
  cacheDir: string | null;
  presentmonExe: string | null;
}

export interface UiPrefs {
  theme: string;
  font: string;
  uiScale: number;
  locale: string;
}

export interface LaunchPrefs {
  skipToIis: boolean;
  consoleOverride: string | null;
  streamBudgetOverride: number | null;
  cardBudgetOverride: number | null;
  liteRt?: boolean | null;
  dispatchOverlap?: "off" | "skinning" | "all" | null;
  cardCompact?: boolean;
  aliasShare?: "off" | "safe" | "full" | null;
}

export interface SessionTelemetry {
  launches: number;
  totalPlaySecs: number;
  lastPlayedEpoch: number | null;
  lastExitCode: number | null;
  lastError: string | null;
  lastSessionFps: number | null;
}

export interface LauncherState {
  schemaVersion?: number;
  paths: ConfiguredPaths;
  ui: UiPrefs;
  launch: LaunchPrefs;
  activeProfile: string;
  telemetry: SessionTelemetry;
  firstRunCompleted: boolean;
  setupChecklistDismissed: boolean;
  customHeroBannerPath: string | null;
}

export type SplashKind = "splash" | "logo";

export interface TitleManifest {
  titleId: string | null;
  displayName: string | null;
  publisher: string | null;
  executable: string | null;
  hasSplash: boolean;
  hasLogo: boolean;
}

export interface ResolvedPaths {
  gameDir: string | null;
  gameExe: string | null;
  larpExe: string | null;
  larpRoot: string | null;
  dataDir: string | null;
  cacheDir: string | null;
  presentmonExe: string | null;
  titleId: string | null;
  titleDataDir: string | null;
  settingsIni: string | null;
  menuStyleIni: string | null;
  controlsIni: string | null;
  controlsShadowed?: string[];
  savesDir: string | null;
  logsDir: string | null;
  manifest: TitleManifest;
}

export interface BootstrapPayload {
  appVersion: string;
  state: LauncherState;
  resolvedPaths: ResolvedPaths;
  schema: SchemaBundle;
  gameStatus: GameStatusPayload;
  activeEnv: Record<string, string>;
  notice: string | null;
}

export interface SavePathsResult {
  state: LauncherState;
  resolvedPaths: ResolvedPaths;
}

export type PathValidationKind =
  | "larpExe"
  | "dataDir"
  | "gameDir"
  | "cacheDir"
  | "presentmonExe";

export interface PathValidationResult {
  ok: boolean;
  error: string | null;
}

// ---------------------------------------------------------------------------
// Settings I/O & Presets DTOs (`settings_io.rs`)
// ---------------------------------------------------------------------------

export interface AllSettingsSnapshot {
  settings: Record<string, string>;
  layer: Record<string, string>;
  menu: Record<string, string>;
  controls: Record<string, string>;
  settingsExists: boolean;
  menuExists: boolean;
  controlsExists: boolean;
  controlsEffectiveProfile?: "classic" | "modern" | "custom";
  controlsEffectiveKeyboardDriving?: boolean;
}

export interface SettingsPatch {
  settings?: Record<string, string>;
  layer?: Record<string, string>;
  menu?: Record<string, string>;
  controls?: Record<string, string>;
}

export type PresetId = "b580Smooth" | "recommended" | "low" | "medium" | "high" | "ultra";

export interface PresetDiffRow {
  file: string;
  key: string;
  current: string;
  target: string;
  when: string;
}

export interface ImportSettingsIniResult {
  warnings: string[];
  settings: AllSettingsSnapshot;
}

// ---------------------------------------------------------------------------
// Saves, Profiles & Save History DTOs (`saves.rs`)
// ---------------------------------------------------------------------------

export interface SaveSlotInfo {
  xuid: string;
  scid: string;
  containerDir: string;
  containerName: string;
  displayName: string;
  label: string;
  version: number;
  sizeKib: number;
  modifiedEpoch: number;
  isSarc: boolean;
}

export interface PlayerProfileInfo {
  name: string;
  active: boolean;
  slotCount: number;
  lastModifiedEpoch: number;
}

export interface SnapshotInfo {
  id: string;
  titleId: string;
  trigger: string;
  createdEpoch: number;
  fileCount: number;
  totalBytes: number;
}

export interface SnapshotVerifyResult {
  id: string;
  ok: boolean;
  checkedFiles: number;
  missingFiles: string[];
  mismatchedFiles: string[];
  unexpectedFiles: string[];
}

export interface RestoreResult {
  snapshotId: string;
  backupSnapshotId: string | null;
  restoredContainers: number;
  restoredFiles: number;
}

export interface ImportSavesResult {
  backupSnapshotId: string | null;
  importedFiles: number;
  totalBytes: number;
  slotsFound: number;
}

export interface SwitchProfileResult {
  activeProfile: string;
  backupSnapshotId: string | null;
  profiles: PlayerProfileInfo[];
  slots: SaveSlotInfo[];
}

export interface ExportSavesResult {
  fileCount: number;
  totalBytes: number;
}

// ---------------------------------------------------------------------------
// Doctor, Hardware, Cache & SDK DTOs (`doctor.rs`, `sdk.rs`)
// ---------------------------------------------------------------------------

export type GpuVendor = "intel" | "nvidia" | "amd" | "unknown";

export interface HardwareInfo {
  gpuName: string | null;
  vendor: GpuVendor;
  vendorId: number;
  deviceId: number;
  vramMb: number;
  isUma?: boolean;
  localBudgetMb?: number;
  driverVersion: string;
  rebarStatus: string;
  logicalCores: number;
  totalRamMb: number;
  commitLimitMb: number;
  osVersion: string;
}

export type DoctorSeverity = "ok" | "warn" | "problem";

export interface DoctorCheck {
  id: string;
  title: string;
  severity: DoctorSeverity;
  detail: string;
  action: string | null;
}

export interface DoctorReport {
  hardware: HardwareInfo;
  devModeEnabled: boolean | null;
  powerPlanName: string;
  powerPlanGuid: string | null;
  proxyDllsFound: string[];
  checks: DoctorCheck[];
}

export interface CrashDiagnosis {
  kind: string;
  title: string;
  cause: string;
  fix: string;
  exitCode: number | null;
  evidenceLine: string | null;
  dredEnabled: boolean;
  actions: string[];
  reasonCode?: string;
  buildCommit?: string;
  vramSummary?: string;
  inFlightSummary?: string;
  hangingShader?: string;
}

export interface DevModeResult {
  enabled: boolean;
  cancelled: boolean;
  message: string;
}

export interface NvProfileResult {
  applied: boolean;
  cancelled: boolean;
  exitCode: number | null;
  message: string;
}

export interface CacheDirStats {
  path: string;
  exists: boolean;
  totalBytes: number;
  fileCount: number;
}

export interface CacheInfo {
  cache: CacheDirStats | null;
  pipelineCache: CacheDirStats | null;
  totalBytes: number;
  staleFiles?: number;
  staleBytes?: number;
}

export interface CleanCacheResult {
  removedFiles: number;
  freedBytes: number;
}

export type OpenFolderKind =
  | "cache"
  | "data"
  | "logs"
  | "snapshots"
  | "game"
  | "saves"
  | "xess"
  | "fsr"
  | "dlss";

export type SdkVendor = "intelXess" | "amdFsr" | "nvidiaDlss";
export type SdkOfficialLink = "intelXess" | "amdFsr" | "nvidiaDlss" | "nvidiaStreamline";

export interface SdkDllInfo {
  name: string;
  vendor: SdkVendor;
  found: boolean;
  path: string | null;
  sizeBytes: number | null;
  sha256: string | null;
  fileVersion: string | null;
  productName: string | null;
}

export interface SdkScanResult {
  dlls: SdkDllInfo[];
  xessSrReady: boolean;
  xessFgReady: boolean;
  fsrSrReady: boolean;
  fsrFgReady: boolean;
  dlssSrReady: boolean;
  dlssFgReady: boolean;
}

export interface SdkImportedFile {
  name: string;
  destPath: string;
  sizeBytes: number;
  sha256: string;
}

export interface SdkImportResult {
  vendor: SdkVendor;
  destDir: string;
  imported: SdkImportedFile[];
  skipped: string[];
}

// ---------------------------------------------------------------------------
// Runner & Diagnostics DTOs (`runner.rs`)
// ---------------------------------------------------------------------------

export type LaunchMode = "normal" | "cardTimes" | "dredOnly" | "debugDred30s" | "benchmark";

export interface PresentMonResult {
  outputCsv: string;
  pid: number;
}

export interface RecommendResult {
  exitCode: number | null;
  output: string;
}

// ---------------------------------------------------------------------------
// Typed Command Invokers (1:1 with `#[tauri::command]` in `src/main.rs`)
// ---------------------------------------------------------------------------

export const ipc = {
  // Bootstrap & State
  applyRepair: (proposalId: string) => invoke<void>("apply_repair", { proposalId }),
  copySupportSummary: (symptom: string) =>
    invoke<string>("copy_support_summary", { symptom }),
  clearReportReview: () => invoke<void>("clear_report_review"),
  previewReport: (symptom: string) => invoke<{
    repairs: Array<{
      proposal_id: string; rule_id: string; incident_id: string; target: string;
      expected_file_sha256: string; key: string; old: string; new: string; evidence: string; undo: boolean;
    }>;
    repairNotice: string | null;
    token: number; summary: string; files: string[]; bytes: number;
    snapshot: string | null; shotBytes: number; csvBytes: number;
    check: { status?: string; checks?: DoctorCheck[] };
  }>("preview_report", { symptom }),
  saveReport: (token: number, note: string, shot: boolean, metrics: boolean) =>
    invoke<string>("save_report", { token, note, shot, metrics }),
  bootstrap: () => invoke<BootstrapPayload>("bootstrap"),
  getState: () => invoke<LauncherState>("get_state"),
  savePaths: (paths: ConfiguredPaths) =>
    invoke<SavePathsResult>("save_paths", { paths }),
  saveUiPrefs: (ui: UiPrefs) => invoke<LauncherState>("save_ui_prefs", { ui }),
  setWindowChrome: (dark: boolean, captionRgb: [number, number, number] | null) =>
    invoke<void>("set_window_chrome", { dark, captionRgb }),
  saveLaunchPrefs: (launch: LaunchPrefs) =>
    invoke<LauncherState>("save_launch_prefs", { launch }),
  setOnboardingState: (
    firstRunCompleted?: boolean | null,
    setupChecklistDismissed?: boolean | null,
  ) =>
    invoke<LauncherState>("set_onboarding_state", {
      firstRunCompleted: firstRunCompleted ?? null,
      setupChecklistDismissed: setupChecklistDismissed ?? null,
    }),
  setCustomHeroBanner: (path: string | null) =>
    invoke<LauncherState>("set_custom_hero_banner", { path }),
  readCustomHeroBanner: () => invoke<string | null>("read_custom_hero_banner"),
  validatePathInput: (kind: PathValidationKind, path: string) =>
    invoke<PathValidationResult>("validate_path_input", { kind, path }),
  readSplash: (kind: SplashKind) =>
    invoke<string | null>("read_splash", { kind }),

  // Settings I/O & Presets
  loadAllSettings: () => invoke<AllSettingsSnapshot>("load_all_settings"),
  reloadAllSettings: () => invoke<AllSettingsSnapshot>("reload_all_settings"),
  saveSettingsPatch: (patch: SettingsPatch) =>
    invoke<AllSettingsSnapshot>("save_settings_patch", { patch }),
  applyControlsProfile: (profile: "classic" | "modern" | "custom") =>
    invoke<AllSettingsSnapshot>("apply_controls_profile", { profile }),
  presetPreview: (presetId: PresetId) =>
    invoke<PresetDiffRow[]>("preset_preview", { presetId }),
  applyPreset: (presetId: PresetId) =>
    invoke<AllSettingsSnapshot>("apply_preset", { presetId }),
  exportSettingsIni: (destPath: string) =>
    invoke<void>("export_settings_ini", { destPath }),
  importSettingsIni: (sourcePath: string) =>
    invoke<ImportSettingsIniResult>("import_settings_ini", { sourcePath }),

  // Saves, Profiles & Save History
  listSaveSlots: () => invoke<SaveSlotInfo[]>("list_save_slots"),
  listProfiles: () => invoke<PlayerProfileInfo[]>("list_profiles"),
  createProfile: (name: string) =>
    invoke<PlayerProfileInfo[]>("create_profile", { name }),
  switchProfile: (targetProfile: string) =>
    invoke<SwitchProfileResult>("switch_profile", { targetProfile }),
  listSnapshots: () => invoke<SnapshotInfo[]>("list_snapshots"),
  createManualSnapshot: (label?: string | null) =>
    invoke<SnapshotInfo | null>("create_manual_snapshot", {
      label: label ?? null,
    }),
  verifySnapshot: (snapshotId: string) =>
    invoke<SnapshotVerifyResult>("verify_snapshot", { snapshotId }),
  pruneOldAutoSnapshots: () => invoke<number>("prune_old_auto_snapshots"),
  restoreSnapshot: (snapshotId: string) =>
    invoke<RestoreResult>("restore_snapshot", { snapshotId }),
  importSavesZip: (zipPath: string) =>
    invoke<ImportSavesResult>("import_saves_zip", { zipPath }),
  importSavesFolder: (sourceDir: string) =>
    invoke<ImportSavesResult>("import_saves_folder", { sourceDir }),
  exportSavesZip: (destZip: string) =>
    invoke<ExportSavesResult>("export_saves_zip", { destZip }),

  // Doctor, Hardware, Cache & SDK
  hardwareInfo: () => invoke<HardwareInfo>("hardware_info"),
  doctorRun: () => invoke<DoctorReport>("doctor_run"),
  enableDevMode: () => invoke<DevModeResult>("enable_dev_mode"),
  fixNvProfile: (mb: 1024 | 2048) =>
    invoke<NvProfileResult>("fix_nv_profile", { mb }),
  cacheInfo: () => invoke<CacheInfo>("cache_info"),
  cleanCompiledCache: () => invoke<CleanCacheResult>("clean_compiled_cache"),
  pruneOldCache: () => invoke<CleanCacheResult>("prune_old_cache"),
  openFolder: (kind: OpenFolderKind) => invoke<string>("open_folder", { kind }),
  sdkScan: () => invoke<SdkScanResult>("sdk_scan"),
  sdkImportFolder: (vendor: SdkVendor, sourceDir: string) =>
    invoke<SdkImportResult>("sdk_import_folder", { vendor, sourceDir }),
  sdkOpenOfficialPage: (vendor: SdkOfficialLink) =>
    invoke<string>("sdk_open_official_page", { vendor }),

  // Runner & Diagnostics
  gameStatus: () => invoke<GameStatusPayload>("game_status"),
  startGame: (mode: LaunchMode) =>
    invoke<GameStatusPayload>("start_game", { mode }),
  stopGame: () => invoke<boolean>("stop_game"),
  startWarm: (shadersOnly?: boolean | null, jobs?: number | null) =>
    invoke<WarmProgressPayload>("start_warm", {
      shadersOnly: shadersOnly ?? null,
      jobs: jobs ?? null,
    }),
  stopWarm: () => invoke<boolean>("stop_warm"),
  discoverBenchRoute: () => invoke<BenchRouteInfo | null>("discover_bench_route"),
  validateBenchRoute: (routePath: string) =>
    invoke<BenchRouteInfo>("validate_bench_route", { routePath }),
  listBenchReports: () => invoke<BenchReportDto[]>("list_bench_reports"),
  readBenchReport: (reportPath: string) =>
    invoke<BenchReportDto>("read_bench_report", { reportPath }),
  readBenchScreenshot: (shotsDir: string, shotFile: string) =>
    invoke<string>("read_bench_screenshot", { shotsDir, shotFile }),
  benchStatus: () => invoke<BenchProgressPayload>("bench_status"),
  startBenchmark: (routePath: string, shotsEnabled: boolean) =>
    invoke<BenchProgressPayload>("start_benchmark", { routePath, shotsEnabled }),
  stopBenchmark: () => invoke<boolean>("stop_benchmark"),
  forceQuitApp: (stopRunningGame: boolean) =>
    invoke<void>("force_quit_app", { stopRunningGame }),
  startPresentmonCapture: () =>
    invoke<PresentMonResult>("start_presentmon_capture"),
  runLarpRecommend: () => invoke<RecommendResult>("run_larp_recommend"),
  diagnoseLastCrash: (exitCode?: number | null) =>
    invoke<CrashDiagnosis | null>("diagnose_last_crash", {
      exitCode: exitCode ?? null,
    }),
  buildTesterReport: () => invoke<string>("build_tester_report"),
} as const;
