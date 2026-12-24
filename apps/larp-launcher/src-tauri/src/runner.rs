//! Game process lifecycle: Win32 Job Object (`KILL_ON_JOB_CLOSE`), env hygiene,
//! `play.log` (`FILE_SHARE_READ`) streaming, live 2 s XGameSave watcher,
//! Carbon C3 `WM_SYSCOMMAND` + `SC_CLOSE` clean stop, PresentMon capture,
//! and `larp recommend`.

use std::fs::{self, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use tauri::{AppHandle, Emitter};

use crate::bench::{self, BenchLineEvent, BenchProgressPayload, BenchRunStatus};
use crate::doctor::hidden_command;
use crate::paths::{ResolvedPaths, resolve_paths, validate_larp_exe};
use crate::saves::{self, SnapshotInfo, save_history_root};
use crate::settings_io::{AllSettingsSnapshot, is_any_larp_running, load_all_settings};
use crate::state::{LauncherState, SessionTelemetry, save_state};

pub const EVENT_STATUS: &str = "larp://status";
pub const EVENT_LOG: &str = "larp://log";
pub const EVENT_SESSION_ENDED: &str = "larp://session-ended";
pub const EVENT_CLOSE_REQUESTED: &str = "larp://close-requested";
pub const EVENT_SAVE_SNAPSHOT: &str = "larp://save-snapshot";
pub const EVENT_WARM_PROGRESS: &str = "larp://warm-progress";
pub const EVENT_BENCH_PROGRESS: &str = "larp://bench-progress";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum WarmStageKind {
    Idle,
    Shaders,
    Pipelines,
    Done,
    Cancelled,
    Error,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WarmProgressPayload {
    pub running: bool,
    pub stage: WarmStageKind,
    pub done: usize,
    pub total: usize,
    pub cached: usize,
    pub built: usize,
    pub failed: usize,
    pub elapsed_ms: Option<u64>,
    pub message: String,
}

impl Default for WarmProgressPayload {
    fn default() -> Self {
        Self {
            running: false,
            stage: WarmStageKind::Idle,
            done: 0,
            total: 0,
            cached: 0,
            built: 0,
            failed: 0,
            elapsed_ms: None,
            message: String::new(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WarmLineEvent {
    Stage {
        stage: WarmStageKind,
        done: usize,
        total: usize,
        cached: usize,
        built: usize,
        failed: usize,
    },
    Done {
        shaders_done: usize,
        shaders_total: usize,
        pipelines_done: usize,
        pipelines_total: usize,
        elapsed_ms: u64,
    },
    NoCatalog {
        message: String,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum LaunchMode {
    Normal,
    CardTimes,
    DredOnly,
    DebugDred30s,
    Benchmark,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GameStatusPayload {
    pub running: bool,
    pub pid: Option<u32>,
    pub mode: Option<LaunchMode>,
    pub started_epoch: Option<u64>,
    pub message: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LogLinePayload {
    pub stream: String,
    pub text: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SessionEndedPayload {
    pub exit_code: Option<i32>,
    pub duration_secs: u64,
    pub last_session_fps: Option<f64>,
    pub telemetry: SessionTelemetry,
    pub settings: Option<AllSettingsSnapshot>,
    pub after_exit_snapshot: Option<SnapshotInfo>,
    pub error: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RecommendResult {
    pub exit_code: Option<i32>,
    pub output: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PresentMonResult {
    pub output_csv: String,
    pub pid: u32,
}

#[cfg(windows)]
struct JobHandle(usize);

#[cfg(windows)]
impl JobHandle {
    fn create_kill_on_close() -> Result<Self, String> {
        use windows::Win32::Foundation::CloseHandle;
        use windows::Win32::System::JobObjects::{
            CreateJobObjectW, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
            JOBOBJECT_EXTENDED_LIMIT_INFORMATION, JobObjectExtendedLimitInformation,
            SetInformationJobObject,
        };

        let job = unsafe { CreateJobObjectW(None, None) }
            .map_err(|e| format!("CreateJobObjectW failed: {e}"))?;
        let mut info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION::default();
        info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        let res = unsafe {
            SetInformationJobObject(
                job,
                JobObjectExtendedLimitInformation,
                &info as *const _ as *const std::ffi::c_void,
                std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
            )
        };
        if let Err(e) = res {
            unsafe {
                let _ = CloseHandle(job);
            }
            return Err(format!("SetInformationJobObject failed: {e}"));
        }
        Ok(Self(job.0 as usize))
    }

    fn assign_pid(&self, pid: u32) -> Result<(), String> {
        use windows::Win32::Foundation::{CloseHandle, HANDLE};
        use windows::Win32::System::JobObjects::AssignProcessToJobObject;
        use windows::Win32::System::Threading::{
            OpenProcess, PROCESS_SET_QUOTA, PROCESS_TERMINATE,
        };

        let proc = unsafe { OpenProcess(PROCESS_SET_QUOTA | PROCESS_TERMINATE, false, pid) }
            .map_err(|e| format!("OpenProcess({pid}) failed: {e}"))?;
        let assign =
            unsafe { AssignProcessToJobObject(HANDLE(self.0 as *mut std::ffi::c_void), proc) };
        unsafe {
            let _ = CloseHandle(proc);
        }
        assign.map_err(|e| format!("AssignProcessToJobObject failed: {e}"))
    }

    fn terminate(&self) {
        use windows::Win32::Foundation::HANDLE;
        use windows::Win32::System::JobObjects::TerminateJobObject;
        unsafe {
            let _ = TerminateJobObject(HANDLE(self.0 as *mut std::ffi::c_void), 1);
        }
    }
}

#[cfg(windows)]
impl Drop for JobHandle {
    fn drop(&mut self) {
        use windows::Win32::Foundation::{CloseHandle, HANDLE};
        if self.0 != 0 {
            unsafe {
                let _ = CloseHandle(HANDLE(self.0 as *mut std::ffi::c_void));
            }
        }
    }
}

struct RunningSession {
    pid: u32,
    mode: LaunchMode,
    started_epoch: u64,
    #[cfg(windows)]
    job: Option<JobHandle>,
    watcher_stop: Arc<AtomicBool>,
}

struct RunningWarm {
    pid: u32,
    cancel_requested: Arc<AtomicBool>,
    #[cfg(windows)]
    job: Option<JobHandle>,
}

#[derive(Clone, Default)]
pub struct GameRunner {
    active: Arc<Mutex<Option<RunningSession>>>,
    last_run: Arc<Mutex<Option<(u64, u32)>>>,
    warm: Arc<Mutex<Option<RunningWarm>>>,
    warm_progress: Arc<Mutex<WarmProgressPayload>>,
    bench_progress: Arc<Mutex<BenchProgressPayload>>,
    bench_cancel_requested: Arc<AtomicBool>,
}

impl GameRunner {
    pub fn last_run_meta(&self) -> Option<(u64, u32)> {
        *self.last_run.lock().unwrap()
    }
    pub fn is_tracked_running(&self) -> bool {
        self.active.lock().unwrap().is_some()
    }

    pub fn is_warm_running(&self) -> bool {
        self.warm.lock().unwrap().is_some()
    }

    pub fn is_tracked_busy(&self) -> bool {
        self.is_tracked_running() || self.is_warm_running()
    }

    pub fn is_busy(&self) -> bool {
        is_any_larp_running(self.is_tracked_busy())
    }

    /// Returns true only while shader pre-compilation or a benchmark run is active
    /// (hard-lock operations that must refuse even targeted settings patches).
    pub fn is_hard_locked(&self) -> bool {
        self.is_warm_running() || self.is_bench_running()
    }

    pub fn status(&self) -> GameStatusPayload {
        let guard = self.active.lock().unwrap();
        match guard.as_ref() {
            Some(sess) => GameStatusPayload {
                running: true,
                pid: Some(sess.pid),
                mode: Some(sess.mode),
                started_epoch: Some(sess.started_epoch),
                message: format!("larp.exe running (PID {})", sess.pid),
            },
            None => GameStatusPayload {
                running: false,
                pid: None,
                mode: None,
                started_epoch: None,
                message: "Idle".to_owned(),
            },
        }
    }

    pub fn bench_status(&self) -> BenchProgressPayload {
        self.bench_progress.lock().unwrap().clone()
    }

    pub fn is_bench_running(&self) -> bool {
        self.active
            .lock()
            .unwrap()
            .as_ref()
            .is_some_and(|s| s.mode == LaunchMode::Benchmark)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn start_game(
        &self,
        app: AppHandle,
        mode: LaunchMode,
        launcher_data_dir: PathBuf,
        state_lock: Arc<Mutex<LauncherState>>,
        settings_io_lock: Arc<Mutex<()>>,
    ) -> Result<GameStatusPayload, String> {
        self.start_game_inner(
            app,
            mode,
            None,
            false,
            launcher_data_dir,
            state_lock,
            settings_io_lock,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn start_benchmark(
        &self,
        app: AppHandle,
        route_path: PathBuf,
        shots_enabled: bool,
        launcher_data_dir: PathBuf,
        state_lock: Arc<Mutex<LauncherState>>,
        settings_io_lock: Arc<Mutex<()>>,
    ) -> Result<BenchProgressPayload, String> {
        let route_info = bench::validate_bench_route(&route_path)?;
        self.bench_cancel_requested.store(false, Ordering::Relaxed);
        self.start_game_inner(
            app,
            LaunchMode::Benchmark,
            Some((route_path, route_info)),
            shots_enabled,
            launcher_data_dir,
            state_lock,
            settings_io_lock,
        )?;
        Ok(self.bench_status())
    }

    #[allow(clippy::too_many_arguments)]
    fn start_game_inner(
        &self,
        app: AppHandle,
        mode: LaunchMode,
        bench_cfg: Option<(PathBuf, bench::BenchRouteInfo)>,
        bench_shots: bool,
        launcher_data_dir: PathBuf,
        state_lock: Arc<Mutex<LauncherState>>,
        settings_io_lock: Arc<Mutex<()>>,
    ) -> Result<GameStatusPayload, String> {
        let _io = settings_io_lock.lock().unwrap();
        let resolved = resolve_paths(&state_lock.lock().unwrap().paths);
        if self.is_busy() {
            return Err("Cannot start game while larp.exe or shader pre-compilation is running.".to_owned());
        }

        let larp_exe = resolved
            .larp_exe
            .as_deref()
            .map(PathBuf::from)
            .ok_or_else(|| "larp.exe path is not configured.".to_owned())?;
        validate_larp_exe(&larp_exe)?;
        if !larp_exe.is_file() {
            return Err(format!("larp.exe not found at {}", larp_exe.display()));
        }

        let game_exe = resolved
            .game_exe
            .as_deref()
            .map(PathBuf::from)
            .ok_or_else(|| {
                "Game executable not found. Select the ...\\Game\\ subfolder containing MicrosoftGame.config (not the outer parent folder)."
                    .to_owned()
            })?;
        if !game_exe.is_file() {
            return Err(format!("Game executable not found at {}", game_exe.display()));
        }

        let launch_prefs = state_lock.lock().unwrap().launch.clone();

        // 1. Run `before_launch` Save History snapshot
        if let (Some(saves_str), Some(tid)) =
            (resolved.saves_dir.as_deref(), resolved.title_id.as_deref())
        {
            let hist_root = save_history_root(&launcher_data_dir);
            let _ = emit_snapshot_or_warn(
                &app,
                "before_launch",
                saves::create_snapshot(Path::new(saves_str), &hist_root, tid, "before_launch"),
            );
        }

        // 2. Build argv
        let args = build_larp_run_args(
            &game_exe,
            launch_prefs.console_override.as_deref(),
            launch_prefs.stream_budget_override,
            launch_prefs.card_budget_override,
            launch_prefs.skip_to_iis,
        );

        let mut cmd = Command::new(&larp_exe);
        if let Some(root) = resolved.larp_root.as_deref() {
            cmd.current_dir(root);
        }
        cmd.args(&args);

        // 3. Env hygiene: scrub all existing `LARP_*`, set ONLY sanctioned vars + one-shot mode.
        scrub_larp_env(&mut cmd);
        for (key, val) in build_shared_larp_env(&resolved, &larp_exe) {
            cmd.env(key, val);
        }
        if let Some(exe_dir) = larp_exe.parent() {
            let fsr = exe_dir.join("fsr");
            if fsr.is_dir() {
                cmd.env("LARP_FSR_PATH", fsr);
            }
        }
        let hw = crate::doctor::detect_hardware();
        let rt_env = match launch_prefs.lite_rt {
            Some(true) => Some(("LARP_RT", "gi")),
            Some(false) => None,
            None => rt_env_for_launch(&launch_prefs, &hw),
        };
        if let Some((key, val)) = rt_env {
            cmd.env(key, val);
        }
        let overlap_hw = (hw.vendor_id != 0).then_some(&hw);
        if let Some((key, val)) = dispatch_overlap_env(&launch_prefs, overlap_hw) {
            cmd.env(key, val);
        }
        if let Some((key, val)) = card_compact_env(&launch_prefs) {
            cmd.env(key, val);
        }
        if let Some((key, val)) = alias_share_env(&launch_prefs) {
            cmd.env(key, val);
        }
        match mode {
            LaunchMode::Normal => {}
            LaunchMode::CardTimes => {
                cmd.env("LARP_CARD_TIMES", "1");
            }
            LaunchMode::DredOnly => {
                cmd.env("LARP_D3D12_DRED", "1");
            }
            LaunchMode::DebugDred30s => {
                cmd.env("LARP_D3D12_DEBUG", "1");
                cmd.env("LARP_D3D12_DRED", "1");
            }
            LaunchMode::Benchmark => {
                // Explicitly keep LARP_CARD_TIMES unset for clean apples-to-apples FPS.
                cmd.env_remove("LARP_CARD_TIMES");
                if let Some((ref route_path, _)) = bench_cfg {
                    cmd.env("LARP_BENCH_ROUTE", route_path);
                } else {
                    return Err("Benchmark mode requires a route JSON path.".to_owned());
                }
                if bench_shots {
                    cmd.env("LARP_BENCH_SHOTS", "1");
                } else {
                    cmd.env_remove("LARP_BENCH_SHOTS");
                }
            }
        }

        cmd.stdout(Stdio::piped());
        cmd.stderr(Stdio::piped());

        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            cmd.creation_flags(CREATE_NO_WINDOW);
        }

        // 4. Open play.log with FILE_SHARE_READ
        let logs_dir = resolved
            .logs_dir
            .as_deref()
            .map(PathBuf::from)
            .unwrap_or_else(|| launcher_data_dir.join("logs"));
        fs::create_dir_all(&logs_dir)
            .map_err(|e| format!("Failed creating logs dir {}: {e}", logs_dir.display()))?;
        let play_log_path = logs_dir.join("play.log");
        if let Err(e) = crate::incidents::finish(&launcher_data_dir, &logs_dir, &resolved, None) {
            eprintln!("Previous incident recovery failed: {e}");
            let _ = fs::remove_dir_all(logs_dir.join("incidents/active"));
        }
        let log_file = open_shared_log(&play_log_path)?;
        let shared_log = Arc::new(Mutex::new(log_file));

        let mut child = cmd
            .spawn()
            .map_err(|e| format!("Failed to spawn {}: {e}", larp_exe.display()))?;
        let pid = child.id();
        if let Err(e) = crate::incidents::begin(&launcher_data_dir, &logs_dir, &resolved, pid, launch_prefs.console_override.as_deref()) {
            eprintln!("Incident recording unavailable: {e}");
        }

        #[cfg(windows)]
        let job = match JobHandle::create_kill_on_close() {
            Ok(j) => match j.assign_pid(pid) {
                Ok(()) => Some(j),
                Err(e) => {
                    let _ = app.emit(
                        EVENT_LOG,
                        LogLinePayload {
                            stream: "launcher".to_owned(),
                            text: format!(
                                "Warning: kill-on-close job object could not attach to pid {pid}: {e}"
                            ),
                        },
                    );
                    None
                }
            },
            Err(_) => None,
        };

        let started_epoch = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
        let started_instant = Instant::now();
        let watcher_stop = Arc::new(AtomicBool::new(false));

        {
            let mut guard = self.active.lock().unwrap();
            *guard = Some(RunningSession {
                pid,
                mode,
                started_epoch,
                #[cfg(windows)]
                job,
                watcher_stop: watcher_stop.clone(),
            });
            *self.last_run.lock().unwrap() = Some((started_epoch, pid));
        }
        drop(_io);

        let bench_route_info = bench_cfg.as_ref().map(|(_, info)| info.clone());
        if mode == LaunchMode::Benchmark
            && let Some(ref info) = bench_route_info
        {
            let init_payload = BenchProgressPayload {
                running: true,
                status: BenchRunStatus::Running,
                route_name: info.name.clone(),
                current_zone_index: 0,
                total_zones: info.zone_count,
                current_zone_name: info.zone_names.first().cloned().unwrap_or_default(),
                completed_zones: Vec::new(),
                elapsed_ms: 0,
                shots_enabled: bench_shots,
                report_path: None,
                message: format!("Starting route '{}' ({} zones)…", info.name, info.zone_count),
            };
            *self.bench_progress.lock().unwrap() = init_payload.clone();
            let _ = app.emit(EVENT_BENCH_PROGRESS, &init_payload);
        }

        let status_payload = self.status();
        let _ = app.emit(EVENT_STATUS, &status_payload);

        // 5. Stream stdout & stderr to play.log + frontend `larp://log` (and live bench progress)
        let bench_hook = (mode == LaunchMode::Benchmark)
            .then(|| (self.bench_progress.clone(), started_instant));
        let mut pumps = Vec::new();
        if let Some(stdout) = child.stdout.take() {
            pumps.push(spawn_log_pump(logs_dir.clone(), stdout, "stdout", shared_log.clone(), app.clone(), bench_hook));
        }
        if let Some(stderr) = child.stderr.take() {
            pumps.push(spawn_log_pump(logs_dir.clone(), stderr, "stderr", shared_log.clone(), app.clone(), None));
        }

        // 6. Live 2 s XGameSave watcher (debounced 3 s after last commit)
        if let (Some(saves_str), Some(tid)) =
            (resolved.saves_dir.clone(), resolved.title_id.clone())
        {
            spawn_live_save_watcher(
                PathBuf::from(saves_str),
                save_history_root(&launcher_data_dir),
                tid,
                watcher_stop.clone(),
                app.clone(),
            );
        }

        // 7. Diagnostic banners for DRED-only and D3D12 Debug + DRED modes
        if mode == LaunchMode::DredOnly {
            let _ = app.emit(
                EVENT_LOG,
                LogLinePayload {
                    stream: "launcher".to_owned(),
                    text: "DRED-only mode active (LARP_D3D12_DRED=1; Debug layer off for playable FPS) — captures exact hung GPU op/shader/page-fault breadcrumbs.".to_owned(),
                },
            );
        } else if mode == LaunchMode::DebugDred30s {
            let _ = app.emit(
                EVENT_LOG,
                LogLinePayload {
                    stream: "launcher".to_owned(),
                    text: "D3D12 Debug + DRED active (LARP_D3D12_DEBUG=1, LARP_D3D12_DRED=1) — close the game manually once captured.".to_owned(),
                },
            );
        }

        // 8. Monitor child exit
        let runner_wait = self.clone();
        thread::spawn(move || {
            wait_for_session_end(
                child,
                runner_wait,
                app,
                mode,
                resolved,
                launcher_data_dir,
                pumps,
                play_log_path,
                started_epoch,
                started_instant,
                watcher_stop,
                state_lock,
                settings_io_lock,
            );
        });

        Ok(status_payload)
    }

    pub fn stop_benchmark(&self) -> Result<bool, String> {
        if !self.is_bench_running() {
            return Ok(false);
        }
        self.bench_cancel_requested.store(true, Ordering::Relaxed);
        self.stop_game()
    }

    /// Carbon C3 graceful stop: posts `WM_SYSCOMMAND` + `SC_CLOSE` (`0xF060`) to the child's
    /// window, waits up to 6 s for clean exit, then escalates to `TerminateJobObject`.
    pub fn stop_game(&self) -> Result<bool, String> {
        let pid = {
            let guard = self.active.lock().unwrap();
            match guard.as_ref() {
                Some(sess) => sess.pid,
                None => return Ok(false),
            }
        };

        #[cfg(windows)]
        {
            post_syscommand_sc_close(pid);
        }

        // Wait up to 6 seconds for graceful exit
        let deadline = Instant::now() + Duration::from_secs(6);
        while Instant::now() < deadline {
            if !self.is_tracked_running() {
                return Ok(true);
            }
            thread::sleep(Duration::from_millis(100));
        }

        // Escalate to Job Object termination
        let guard = self.active.lock().unwrap();
        if let Some(sess) = guard.as_ref()
            && sess.pid == pid
        {
            sess.watcher_stop.store(true, Ordering::Relaxed);
            #[cfg(windows)]
            if let Some(job) = &sess.job {
                job.terminate();
            }
        }
        Ok(true)
    }

    /// Spawns `<larp.exe> warm [--shaders-only] [--jobs N]` inside a Win32 Job Object
    /// (`CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW`) and streams progress over
    /// `larp://warm-progress` and `larp://log`.
    pub fn start_warm(
        &self,
        app: AppHandle,
        shaders_only: Option<bool>,
        jobs: Option<u32>,
        state_lock: Arc<Mutex<LauncherState>>,
        settings_io_lock: Arc<Mutex<()>>,
    ) -> Result<WarmProgressPayload, String> {
        let _io = settings_io_lock.lock().unwrap();
        let resolved = resolve_paths(&state_lock.lock().unwrap().paths);
        if self.is_busy() {
            return Err(
                "Cannot pre-compile shaders while larp.exe or another pre-compilation is running."
                    .to_owned(),
            );
        }

        let larp_exe = resolved
            .larp_exe
            .as_deref()
            .map(PathBuf::from)
            .ok_or_else(|| "larp.exe path is not configured.".to_owned())?;
        validate_larp_exe(&larp_exe)?;
        if !larp_exe.is_file() {
            return Err(format!("larp.exe not found at {}", larp_exe.display()));
        }

        let effective_jobs = jobs.filter(|&j| j > 0).or_else(|| {
            let hw = crate::doctor::detect_hardware();
            Some(recommended_warm_jobs(
                hw.total_ram_mb,
                hw.logical_cores.min(u32::MAX as usize) as u32,
            ))
        });
        let shaders_only_flag = shaders_only.unwrap_or(false);
        let cache_dir = resolved.cache_dir.as_deref().map(PathBuf::from);
        let args = build_larp_warm_args(shaders_only_flag, effective_jobs);
        let mut cmd = Command::new(&larp_exe);
        if let Some(root) = resolved.larp_root.as_deref() {
            cmd.current_dir(root);
        }
        cmd.args(&args);

        scrub_larp_env(&mut cmd);
        for (key, val) in build_shared_larp_env(&resolved, &larp_exe) {
            cmd.env(key, val);
        }

        cmd.stdout(Stdio::piped());
        cmd.stderr(Stdio::piped());

        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            const CREATE_NEW_PROCESS_GROUP: u32 = 0x0000_0200;
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            cmd.creation_flags(CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW);
        }

        if !shaders_only_flag && crate::doctor::clear_warm_bad(cache_dir.as_deref()) {
            let _ = app.emit(
                EVENT_LOG,
                LogLinePayload {
                    stream: "launcher".to_owned(),
                    text: "Cleared stale warm-bad.txt before full shader pre-compilation."
                        .to_owned(),
                },
            );
        }

        let mut child = cmd
            .spawn()
            .map_err(|e| format!("Failed to spawn {} warm: {e}", larp_exe.display()))?;
        let pid = child.id();

        #[cfg(windows)]
        let job = match JobHandle::create_kill_on_close() {
            Ok(j) => match j.assign_pid(pid) {
                Ok(()) => Some(j),
                Err(e) => {
                    let _ = app.emit(
                        EVENT_LOG,
                        LogLinePayload {
                            stream: "launcher".to_owned(),
                            text: format!(
                                "Warning: kill-on-close job object could not attach to pid {pid}: {e}"
                            ),
                        },
                    );
                    None
                }
            },
            Err(_) => None,
        };

        let cancel_requested = Arc::new(AtomicBool::new(false));
        let started_instant = Instant::now();

        let initial = WarmProgressPayload {
            running: true,
            stage: WarmStageKind::Shaders,
            done: 0,
            total: 0,
            cached: 0,
            built: 0,
            failed: 0,
            elapsed_ms: None,
            message: "Starting shader pre-compilation…".to_owned(),
        };

        {
            let mut warm_guard = self.warm.lock().unwrap();
            *warm_guard = Some(RunningWarm {
                pid,
                cancel_requested: cancel_requested.clone(),
                #[cfg(windows)]
                job,
            });
            *self.warm_progress.lock().unwrap() = initial.clone();
        }
        drop(_io);
        let _ = app.emit(EVENT_WARM_PROGRESS, &initial);

        let stdout_handle = child.stdout.take().map(|stdout| {
            let runner_p = self.clone();
            let app_p = app.clone();
            thread::spawn(move || pump_warm_stdout(stdout, runner_p, app_p))
        });

        let stderr_handle = child.stderr.take().map(|stderr| {
            let app_e = app.clone();
            thread::spawn(move || pump_warm_stderr(stderr, app_e))
        });

        let runner_wait = self.clone();
        thread::spawn(move || {
            wait_for_warm_end(
                child,
                runner_wait,
                app,
                started_instant,
                cancel_requested,
                stdout_handle,
                stderr_handle,
                cache_dir,
                shaders_only_flag,
            );
        });

        Ok(initial)
    }

    /// Gracefully stops an active `larp.exe warm` run: sends `CTRL_BREAK_EVENT` first so
    /// queued shader/pipeline caches flush atomically, escalating to Job termination after 4 s.
    pub fn stop_warm(&self) -> Result<bool, String> {
        let pid = {
            let guard = self.warm.lock().unwrap();
            match guard.as_ref() {
                Some(w) => {
                    w.cancel_requested.store(true, Ordering::SeqCst);
                    w.pid
                }
                None => return Ok(false),
            }
        };

        #[cfg(windows)]
        {
            let _ = send_ctrl_break(pid);
        }

        let deadline = Instant::now() + Duration::from_secs(4);
        while Instant::now() < deadline {
            if !self.is_warm_running() {
                return Ok(true);
            }
            thread::sleep(Duration::from_millis(100));
        }

        let guard = self.warm.lock().unwrap();
        if let Some(w) = guard.as_ref()
            && w.pid == pid
        {
            #[cfg(windows)]
            if let Some(job) = &w.job {
                job.terminate();
            }
        }
        Ok(true)
    }
}

/// Computes a RAM-safe default `--jobs` worker count for `larp.exe warm`
/// matching `crates/larp-gpu/src/pipeline/warm.rs`, reserving one logical
/// core on CPUs with at least 4 threads.
pub fn recommended_warm_jobs(total_ram_mb: u64, logical_cores: u32) -> u32 {
    let ram_cap = if total_ram_mb <= 12_288 {
        2
    } else if total_ram_mb <= 18_432 {
        4
    } else if total_ram_mb <= 26_624 {
        6
    } else if total_ram_mb <= 36_864 {
        8
    } else {
        12
    };
    let core_cap = if logical_cores >= 4 {
        logical_cores - 1
    } else {
        logical_cores.max(1)
    };
    ram_cap.clamp(1, core_cap)
}

/// Builds the `larp.exe warm` argument list.
pub fn build_larp_warm_args(shaders_only: bool, jobs: Option<u32>) -> Vec<String> {
    let mut args = vec!["warm".to_owned()];
    if shaders_only {
        args.push("--shaders-only".to_owned());
    }
    if let Some(n) = jobs
        && n > 0
    {
        args.push("--jobs".to_owned());
        args.push(n.to_string());
    }
    args
}

/// Auto-detects the `shader-replace` directory beside `larp.exe` (`<larp_exe_dir>\shader-replace`,
/// `<larp_root>\bin\shader-replace`, or `<larp_root>\shader-replace`).
fn detect_shader_replace_dir(larp_exe: &Path, larp_root: Option<&str>) -> Option<PathBuf> {
    let mut candidates = Vec::new();
    if let Some(exe_dir) = larp_exe.parent() {
        candidates.push(exe_dir.join("shader-replace"));
    }
    if let Some(root) = larp_root {
        let root_path = Path::new(root);
        candidates.push(root_path.join("bin").join("shader-replace"));
        candidates.push(root_path.join("shader-replace"));
    }
    candidates.into_iter().find(|p| p.is_dir())
}

/// Builds the manifest-affecting `LARP_*` environment pairs shared by `start_game` and
/// `start_warm` so Play and Warm always hash the exact same `warm-manifest-v1.bin` identity.
fn build_shared_larp_env(resolved: &ResolvedPaths, larp_exe: &Path) -> Vec<(&'static str, PathBuf)> {
    let mut vars = Vec::new();
    if let Some(cache) = resolved.cache_dir.as_deref() {
        vars.push(("LARP_CACHE_DIR", PathBuf::from(cache)));
    }
    if let Some(data) = resolved.data_dir.as_deref() {
        vars.push(("LARP_DATA_DIR", PathBuf::from(data)));
    }
    if let Some(game) = resolved.game_dir.as_deref() {
        vars.push(("LARP_GAME_DIR", PathBuf::from(game)));
    }
    if let Some(sr) = detect_shader_replace_dir(larp_exe, resolved.larp_root.as_deref()) {
        vars.push(("LARP_SHADER_REPLACE", sr));
    }
    vars
}

fn parse_slash_pair(token: &str) -> Option<(usize, usize)> {
    let (a, b) = token.split_once('/')?;
    Some((a.parse().ok()?, b.parse().ok()?))
}

/// Strips ANSI CSI escape sequences (`\x1b\[[0-9;?]*[ -/]*[@-~]`) from terminal output
/// so color codes from `larp.exe` never leak as `mERROR` / `mhost` fragments in UI cards
/// or the runner log tail.
pub fn strip_ansi(input: &str) -> String {
    let bytes = input.as_bytes();
    if !bytes.contains(&0x1B) {
        return input.to_owned();
    }
    let mut out = String::with_capacity(input.len());
    let mut start = 0;
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == 0x1B && i + 1 < bytes.len() && bytes[i + 1] == b'[' {
            let mut j = i + 2;
            while j < bytes.len() && (0x30..=0x3F).contains(&bytes[j]) {
                j += 1;
            }
            while j < bytes.len() && (0x20..=0x2F).contains(&bytes[j]) {
                j += 1;
            }
            if j < bytes.len() && (0x40..=0x7E).contains(&bytes[j]) {
                out.push_str(&input[start..i]);
                i = j + 1;
                start = i;
                continue;
            }
        }
        i += 1;
    }
    out.push_str(&input[start..]);
    out
}

/// Parses machine-readable stdout lines emitted by `apps/larp/src/warm.rs`:
/// - `WARM_STAGE shaders {done}/{total} (cached={cached} translated={translated} failed={failed})`
/// - `WARM_STAGE pipelines {done}/{total} (cached={cached} compiled={compiled} failed={failed})`
/// - `WARM_DONE shaders={sd}/{st} pipelines={pd}/{pt} elapsed_ms={ms}`
/// - `No shader catalog found yet — run the game once to record shaders.`
pub fn parse_warm_line(line: &str) -> Option<WarmLineEvent> {
    let cleaned = strip_ansi(line);
    let trimmed = cleaned.trim();
    if trimmed.is_empty() {
        return None;
    }

    if trimmed.starts_with("No shader catalog found yet") {
        return Some(WarmLineEvent::NoCatalog {
            message: trimmed.to_owned(),
        });
    }

    if let Some(rest) = trimmed.strip_prefix("WARM_STAGE ") {
        let mut parts = rest.splitn(3, ' ');
        let stage_tok = parts.next()?;
        let ratio_tok = parts.next()?;
        let detail_tok = parts.next()?.trim();

        let (stage, built_key) = match stage_tok {
            "shaders" => (WarmStageKind::Shaders, "translated"),
            "pipelines" => (WarmStageKind::Pipelines, "compiled"),
            _ => return None,
        };
        let (done, total) = parse_slash_pair(ratio_tok)?;
        let inner = detail_tok.strip_prefix('(')?.strip_suffix(')')?;

        let mut cached = None;
        let mut built = None;
        let mut failed = None;
        for kv in inner.split_whitespace() {
            let (k, v) = kv.split_once('=')?;
            let num = v.parse::<usize>().ok()?;
            match k {
                "cached" => cached = Some(num),
                key if key == built_key => built = Some(num),
                "failed" => failed = Some(num),
                _ => {}
            }
        }
        return Some(WarmLineEvent::Stage {
            stage,
            done,
            total,
            cached: cached?,
            built: built?,
            failed: failed?,
        });
    }

    if let Some(rest) = trimmed.strip_prefix("WARM_DONE ") {
        let mut shaders = None;
        let mut pipelines = None;
        let mut elapsed_ms = None;
        for kv in rest.split_whitespace() {
            let (k, v) = kv.split_once('=')?;
            match k {
                "shaders" => shaders = parse_slash_pair(v),
                "pipelines" => pipelines = parse_slash_pair(v),
                "elapsed_ms" => elapsed_ms = v.parse::<u64>().ok(),
                _ => {}
            }
        }
        let (shaders_done, shaders_total) = shaders?;
        let (pipelines_done, pipelines_total) = pipelines?;
        return Some(WarmLineEvent::Done {
            shaders_done,
            shaders_total,
            pipelines_done,
            pipelines_total,
            elapsed_ms: elapsed_ms?,
        });
    }

    None
}

#[derive(Default)]
struct WarmStdoutSummary {
    no_catalog: Option<String>,
    done: Option<(usize, usize, usize, usize, u64)>,
    last_stage: Option<(usize, usize, usize, usize, usize)>,
}

fn pump_warm_stdout<R: std::io::Read>(
    reader: R,
    runner: GameRunner,
    app: AppHandle,
) -> WarmStdoutSummary {
    let mut summary = WarmStdoutSummary::default();
    let mut buf = BufReader::new(reader);
    let mut line = String::new();
    while let Ok(n) = buf.read_line(&mut line) {
        if n == 0 {
            break;
        }
        let trimmed = strip_ansi(line.trim_end_matches(&['\r', '\n'][..]));
        let _ = app.emit(
            EVENT_LOG,
            LogLinePayload {
                stream: "warm".to_owned(),
                text: trimmed.clone(),
            },
        );
        if let Some(ev) = parse_warm_line(&trimmed) {
            match ev {
                WarmLineEvent::Stage {
                    stage,
                    done,
                    total,
                    cached,
                    built,
                    failed,
                } => {
                    summary.last_stage = Some((done, total, cached, built, failed));
                    let label = match stage {
                        WarmStageKind::Shaders => format!(
                            "Translating shaders ({done}/{total} · {cached} cached, {built} new)"
                        ),
                        WarmStageKind::Pipelines => format!(
                            "Compiling GPU pipelines ({done}/{total} · {cached} cached, {built} new)"
                        ),
                        _ => trimmed.clone(),
                    };
                    let payload = WarmProgressPayload {
                        running: true,
                        stage,
                        done,
                        total,
                        cached,
                        built,
                        failed,
                        elapsed_ms: None,
                        message: label,
                    };
                    *runner.warm_progress.lock().unwrap() = payload.clone();
                    let _ = app.emit(EVENT_WARM_PROGRESS, &payload);
                }
                WarmLineEvent::NoCatalog { message } => {
                    summary.no_catalog = Some(message);
                }
                WarmLineEvent::Done {
                    shaders_done,
                    shaders_total,
                    pipelines_done,
                    pipelines_total,
                    elapsed_ms,
                } => {
                    summary.done = Some((
                        shaders_done,
                        shaders_total,
                        pipelines_done,
                        pipelines_total,
                        elapsed_ms,
                    ));
                }
            }
        }
        line.clear();
    }
    summary
}

fn pump_warm_stderr<R: std::io::Read>(reader: R, app: AppHandle) -> Option<String> {
    let mut last_non_empty: Option<String> = None;
    let mut buf = BufReader::new(reader);
    let mut line = String::new();
    while let Ok(n) = buf.read_line(&mut line) {
        if n == 0 {
            break;
        }
        let trimmed = strip_ansi(line.trim_end_matches(&['\r', '\n'][..]));
        let trimmed_msg = trimmed.trim();
        if !trimmed_msg.is_empty() {
            last_non_empty = Some(trimmed_msg.to_owned());
        }
        let _ = app.emit(
            EVENT_LOG,
            LogLinePayload {
                stream: "warm-err".to_owned(),
                text: trimmed,
            },
        );
        line.clear();
    }
    last_non_empty
}

fn wait_for_warm_end(
    mut child: Child,
    runner: GameRunner,
    app: AppHandle,
    started_instant: Instant,
    cancel_requested: Arc<AtomicBool>,
    stdout_handle: Option<thread::JoinHandle<WarmStdoutSummary>>,
    stderr_handle: Option<thread::JoinHandle<Option<String>>>,
    cache_dir: Option<PathBuf>,
    shaders_only: bool,
) {
    let wait_res = child.wait();
    let stdout_summary = stdout_handle
        .and_then(|h| h.join().ok())
        .unwrap_or_default();
    let last_stderr = stderr_handle.and_then(|h| h.join().ok()).flatten();

    let (exit_code, wait_err) = match wait_res {
        Ok(status) => (status.code(), None),
        Err(e) => (None, Some(format!("Failed waiting on larp warm: {e}"))),
    };
    let was_cancelled = cancel_requested.load(Ordering::SeqCst);
    let wall_ms = started_instant.elapsed().as_millis() as u64;

    // Clear active warm handle BEFORE emitting final state so D4 lock & UI unlock cleanly.
    {
        let mut guard = runner.warm.lock().unwrap();
        *guard = None;
    }

    let (last_done, last_total, last_cached, last_built, last_failed) =
        stdout_summary.last_stage.unwrap_or((0, 0, 0, 0, 0));

    let should_prune = !shaders_only
        && !was_cancelled
        && wait_err.is_none()
        && exit_code == Some(0)
        && stdout_summary.no_catalog.is_none();

    let mut final_payload = if was_cancelled {
        WarmProgressPayload {
            running: false,
            stage: WarmStageKind::Cancelled,
            done: last_done,
            total: last_total,
            cached: last_cached,
            built: last_built,
            failed: last_failed,
            elapsed_ms: Some(stdout_summary.done.map_or(wall_ms, |d| d.4)),
            message: "Shader pre-compilation cancelled — partial progress was saved to cache."
                .to_owned(),
        }
    } else if wait_err.is_some() || exit_code != Some(0) {
        let msg = wait_err
            .or(last_stderr)
            .unwrap_or_else(|| {
                format!(
                    "larp warm exited with code {}",
                    exit_code.map_or_else(|| "?".to_owned(), |c| c.to_string())
                )
            });
        WarmProgressPayload {
            running: false,
            stage: WarmStageKind::Error,
            done: last_done,
            total: last_total,
            cached: last_cached,
            built: last_built,
            failed: last_failed,
            elapsed_ms: Some(wall_ms),
            message: msg,
        }
    } else if let Some(no_cat) = stdout_summary.no_catalog {
        WarmProgressPayload {
            running: false,
            stage: WarmStageKind::Done,
            done: 0,
            total: 0,
            cached: 0,
            built: 0,
            failed: 0,
            elapsed_ms: Some(0),
            message: no_cat,
        }
    } else if let Some((sd, st, pd, pt, elapsed_ms)) = stdout_summary.done {
        let (done, total) = if pt > 0 { (pd, pt) } else { (sd, st) };
        WarmProgressPayload {
            running: false,
            stage: WarmStageKind::Done,
            done,
            total,
            cached: last_cached,
            built: last_built,
            failed: last_failed,
            elapsed_ms: Some(elapsed_ms),
            message: format!(
                "Shaders {sd}/{st} · Pipelines {pd}/{pt} ({:.1}s)",
                (elapsed_ms as f64) / 1000.0
            ),
        }
    } else {
        WarmProgressPayload {
            running: false,
            stage: WarmStageKind::Done,
            done: last_done,
            total: last_total,
            cached: last_cached,
            built: last_built,
            failed: last_failed,
            elapsed_ms: Some(wall_ms),
            message: format!(
                "Shader pre-compilation complete ({:.1}s)",
                (wall_ms as f64) / 1000.0
            ),
        }
    };

    if should_prune {
        match crate::doctor::prune_old_cache_keep_quarantine(cache_dir.as_deref()) {
            Ok(res) if res.freed_bytes > 0 => {
                let mb = (res.freed_bytes as f64) / (1024.0 * 1024.0);
                let label = if mb >= 10.0 {
                    format!("{mb:.0} MB")
                } else {
                    format!("{mb:.1} MB")
                };
                final_payload
                    .message
                    .push_str(&format!(" · Auto-pruned {label} old driver cache"));
            }
            Ok(_) => {}
            Err(e) => {
                let _ = app.emit(
                    EVENT_LOG,
                    LogLinePayload {
                        stream: "launcher".to_owned(),
                        text: format!("Warning: old cache auto-prune skipped: {e}"),
                    },
                );
            }
        }
    }

    *runner.warm_progress.lock().unwrap() = final_payload.clone();
    let _ = app.emit(EVENT_WARM_PROGRESS, &final_payload);
}

#[cfg(windows)]
fn send_ctrl_break(pid: u32) -> bool {
    const CTRL_BREAK_EVENT: u32 = 1;
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GenerateConsoleCtrlEvent(dw_ctrl_event: u32, dw_process_group_id: u32) -> i32;
    }
    unsafe { GenerateConsoleCtrlEvent(CTRL_BREAK_EVENT, pid) != 0 }
}

/// Builds the exact `larp.exe run` argument list.
/// NEVER passes `--stream-budget 0` or `--card-budget 0`.
pub fn build_larp_run_args(
    game_exe: &Path,
    console_override: Option<&str>,
    stream_budget_override: Option<u64>,
    card_budget_override: Option<u64>,
    skip_to_iis: bool,
) -> Vec<String> {
    let mut args = vec![
        "run".to_owned(),
        game_exe.to_string_lossy().into_owned(),
        "--execute".to_owned(),
    ];
    if let Some(console) = console_override
        && matches!(console, "series-s" | "series-x")
    {
        args.push("--console".to_owned());
        args.push(console.to_owned());
    }
    if let Some(mb) = stream_budget_override
        && mb > 0
    {
        args.push("--stream-budget".to_owned());
        args.push(mb.to_string());
    }
    if let Some(mb) = card_budget_override
        && mb > 0
    {
        args.push("--card-budget".to_owned());
        args.push(mb.to_string());
    }
    if skip_to_iis {
        args.push("--".to_owned());
        args.push("-skipToIIS".to_owned());
    }
    args
}

fn scrub_larp_env(cmd: &mut Command) {
    for (k, _) in std::env::vars_os() {
        if let Some(s) = k.to_str()
            && s.to_ascii_uppercase().starts_with("LARP_")
        {
            cmd.env_remove(&k);
        }
    }
}

fn open_shared_log(path: &Path) -> Result<fs::File, String> {
    let mut opts = OpenOptions::new();
    opts.create(true).write(true).truncate(true);
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        const FILE_SHARE_READ: u32 = 0x0000_0001;
        opts.share_mode(FILE_SHARE_READ);
    }
    opts.open(path)
        .map_err(|e| format!("Failed opening {}: {e}", path.display()))
}

fn spawn_log_pump<R: std::io::Read + Send + 'static>(
    logs_dir: PathBuf,
    reader: R,
    stream_name: &'static str,
    log_file: Arc<Mutex<fs::File>>,
    app: AppHandle,
    bench_hook: Option<(Arc<Mutex<BenchProgressPayload>>, Instant)>,
) -> thread::JoinHandle<()> {
    thread::spawn(move || {
        let mut buf = BufReader::new(reader);
        let mut line = String::new();
        while let Ok(n) = buf.read_line(&mut line) {
            if n == 0 {
                break;
            }
            let trimmed = strip_ansi(line.trim_end_matches(&['\r', '\n'][..]));
            if let Ok(mut f) = log_file.lock() {
                let _ = writeln!(f, "{trimmed}");
                if trimmed.contains(", commit ") {
                    crate::incidents::record_header(&logs_dir, &trimmed);
                }
            }
            if let Some((ref progress, started)) = bench_hook
                && let Some(ev) = bench::parse_bench_line(&trimmed)
            {
                let snapshot = {
                    let mut p = progress.lock().unwrap();
                    p.elapsed_ms = started.elapsed().as_millis() as u64;
                    match ev {
                        BenchLineEvent::Started { route, total_zones } => {
                            p.route_name = route;
                            p.total_zones = total_zones;
                            p.message = format!("Benchmark started ({total_zones} zones)");
                        }
                        BenchLineEvent::ZoneReady { zone_name } => {
                            p.current_zone_name = zone_name.clone();
                            p.current_zone_index = (p.completed_zones.len() + 1).min(p.total_zones.max(1));
                            p.message = format!(
                                "Zone {}/{}: {zone_name}",
                                p.current_zone_index,
                                p.total_zones.max(1)
                            );
                        }
                        BenchLineEvent::ZoneStats { mut zone } => {
                            zone.index = p.completed_zones.len() + 1;
                            if let Some(existing) = p.completed_zones.iter_mut().find(|z| z.name == zone.name) {
                                zone.index = existing.index;
                                *existing = zone.clone();
                            } else {
                                p.completed_zones.push(zone.clone());
                            }
                            p.current_zone_index = p.completed_zones.len();
                            p.current_zone_name = zone.name.clone();
                            p.message = format!(
                                "Completed {}/{}: {} ({:.2} FPS)",
                                p.completed_zones.len(),
                                p.total_zones.max(p.completed_zones.len()),
                                zone.name,
                                zone.avg_fps
                            );
                        }
                        BenchLineEvent::Finished { route } => {
                            p.route_name = route;
                            p.message = "Finalizing benchmark report…".to_owned();
                        }
                        BenchLineEvent::ReportWritten { path } => {
                            p.report_path = Some(path);
                            p.message = "Benchmark report saved.".to_owned();
                        }
                    }
                    p.clone()
                };
                let _ = app.emit(EVENT_BENCH_PROGRESS, &snapshot);
            }
            let _ = app.emit(
                EVENT_LOG,
                LogLinePayload {
                    stream: stream_name.to_owned(),
                    text: trimmed,
                },
            );
            line.clear();
        }
    })
}

fn spawn_live_save_watcher(
    saves_dir: PathBuf,
    history_root: PathBuf,
    title_id: String,
    stop_flag: Arc<AtomicBool>,
    app: AppHandle,
) {
    const LIVE_COMMIT_COOLDOWN: Duration = Duration::from_secs(300);

    thread::spawn(move || {
        let mut baseline = saves::scan_live_sarc_versions(&saves_dir);
        let mut pending_since: Option<Instant> = None;
        let mut last_snapshot_at: Option<Instant> = None;

        while !stop_flag.load(Ordering::Relaxed) {
            thread::sleep(Duration::from_secs(2));
            if stop_flag.load(Ordering::Relaxed) {
                break;
            }
            let current = saves::scan_live_sarc_versions(&saves_dir);
            let advanced = current.iter().any(|(k, &v)| baseline.get(k).copied().unwrap_or(0) < v);
            if advanced {
                baseline = current;
                pending_since = Some(Instant::now());
            } else if let Some(since) = pending_since
                && since.elapsed() >= Duration::from_secs(3)
                && last_snapshot_at.is_none_or(|t| t.elapsed() >= LIVE_COMMIT_COOLDOWN)
            {
                pending_since = None;
                last_snapshot_at = Some(Instant::now());
                let _ = emit_snapshot_or_warn(
                    &app,
                    "live_commit",
                    saves::create_snapshot(&saves_dir, &history_root, &title_id, "live_commit"),
                );
            }
        }
    });
}

#[allow(clippy::too_many_arguments)]
fn wait_for_session_end(
    mut child: Child,
    runner: GameRunner,
    app: AppHandle,
    mode: LaunchMode,
    resolved: ResolvedPaths,
    launcher_data_dir: PathBuf,
    pumps: Vec<thread::JoinHandle<()>>,
    play_log_path: PathBuf,
    started_epoch: u64,
    started_instant: Instant,
    watcher_stop: Arc<AtomicBool>,
    state_lock: Arc<Mutex<LauncherState>>,
    settings_io_lock: Arc<Mutex<()>>,
) {
    let wait_res = child.wait();
    watcher_stop.store(true, Ordering::Relaxed);

    let (exit_code, wait_err) = match wait_res {
        Ok(status) => (status.code(), None),
        Err(e) => (None, Some(format!("Failed waiting on larp.exe: {e}"))),
    };

    for pump in pumps { let _ = pump.join(); }
    if let Err(e) = crate::incidents::finish(&launcher_data_dir, play_log_path.parent().unwrap(), &resolved, exit_code) {
        eprintln!("Incident finalization failed: {e}");
    }

    // Clear active session BEFORE emitting/reloading so D4 lock unlocks cleanly.
    {
        let mut guard = runner.active.lock().unwrap();
        *guard = None;
    }

    let duration_secs = started_instant.elapsed().as_secs();
    let last_fps = parse_last_fps_from_log(&play_log_path);

    let after_exit_snapshot = if exit_code == Some(0) {
        match (resolved.saves_dir.as_deref(), resolved.title_id.as_deref()) {
            (Some(s), Some(tid)) => emit_snapshot_or_warn(
                &app,
                "after_clean_exit",
                saves::create_snapshot(
                    Path::new(s),
                    &save_history_root(&launcher_data_dir),
                    tid,
                    "after_clean_exit",
                ),
            ),
            _ => None,
        }
    } else {
        None
    };

    let telemetry = {
        let mut st = state_lock.lock().unwrap();
        st.telemetry.launches = st.telemetry.launches.saturating_add(1);
        st.telemetry.total_play_secs = st.telemetry.total_play_secs.saturating_add(duration_secs);
        st.telemetry.last_played_epoch = Some(started_epoch);
        st.telemetry.last_exit_code = exit_code;
        st.telemetry.last_error = wait_err.clone().or_else(|| {
            exit_code
                .filter(|&c| c != 0)
                .map(|c| format!("larp.exe exited with code {c}"))
        });
        if last_fps.is_some() {
            st.telemetry.last_session_fps = last_fps;
        }
        let _ = save_state(&launcher_data_dir, &st);
        st.telemetry.clone()
    };

    // Automatically reload all 3 INI files so F10 in-game edits are never clobbered.
    let reloaded_settings = {
        let _io = settings_io_lock.lock().unwrap();
        load_all_settings(
            resolved.settings_ini.as_deref().map(Path::new),
            resolved.menu_style_ini.as_deref().map(Path::new),
            resolved.controls_ini.as_deref().map(Path::new),
        )
        .ok()
    };

    if mode == LaunchMode::Benchmark {
        let cancelled = runner.bench_cancel_requested.swap(false, Ordering::Relaxed);
        let final_bench = {
            let mut p = runner.bench_progress.lock().unwrap();
            p.running = false;
            p.elapsed_ms = started_instant.elapsed().as_millis() as u64;
            if cancelled {
                p.status = BenchRunStatus::Cancelled;
                p.message = "Benchmark cancelled.".to_owned();
            } else if wait_err.is_none() && (exit_code == Some(0) || p.report_path.is_some()) {
                p.status = BenchRunStatus::Done;
                if p.message.is_empty() || p.message.starts_with("Starting") || p.message.starts_with("Zone") {
                    p.message = "Benchmark completed.".to_owned();
                }
            } else {
                p.status = BenchRunStatus::Error;
                p.message = wait_err.clone().unwrap_or_else(|| {
                    format!(
                        "Benchmark exited before writing a report (code {:?}).",
                        exit_code
                    )
                });
            }
            p.clone()
        };
        let _ = app.emit(EVENT_BENCH_PROGRESS, &final_bench);
    }

    let _ = app.emit(EVENT_STATUS, runner.status());
    let _ = app.emit(
        EVENT_SESSION_ENDED,
        SessionEndedPayload {
            exit_code,
            duration_secs,
            last_session_fps: last_fps,
            telemetry,
            settings: reloaded_settings,
            after_exit_snapshot,
            error: wait_err,
        },
    );
}

/// Emits `EVENT_SAVE_SNAPSHOT` on success or surfaces automatic backup errors
/// as a launcher warning line via `EVENT_LOG` without blocking launch/exit.
fn emit_snapshot_or_warn(
    app: &AppHandle,
    reason: &str,
    res: Result<Option<SnapshotInfo>, String>,
) -> Option<SnapshotInfo> {
    match res {
        Ok(Some(snap)) => {
            let _ = app.emit(EVENT_SAVE_SNAPSHOT, &snap);
            Some(snap)
        }
        Ok(None) => None,
        Err(e) => {
            let _ = app.emit(
                EVENT_LOG,
                LogLinePayload {
                    stream: "launcher".to_owned(),
                    text: format!("Warning: automatic save backup ({reason}) failed: {e}"),
                },
            );
            None
        }
    }
}

/// Parses the last FPS readout from `play.log` (matches `larp_gpu::host: <N.N> fps, ...`).
pub fn parse_last_fps_from_log(path: &Path) -> Option<f64> {
    let bytes = fs::read(path).ok()?;
    let text = crate::doctor::decode_log_bytes(&bytes);
    parse_last_fps_from_text(&text)
}

pub fn parse_last_fps_from_text(text: &str) -> Option<f64> {
    let mut last: Option<f64> = None;
    for line in text.lines() {
        if let Some((before, _)) = line.split_once(" fps, ")
            && let Some(token) = before.split_whitespace().last()
            && let Ok(val) = token.parse::<f64>()
            && val.is_finite()
            && val > 0.0
            && val < 2000.0
        {
            last = Some(val);
        }
    }
    last
}

/// Posts `WM_SYSCOMMAND` with `SC_CLOSE` (`0xF060`) to every visible/top-level window owned by `pid`.
#[cfg(windows)]
fn post_syscommand_sc_close(target_pid: u32) {
    use windows::Win32::Foundation::{HWND, LPARAM, WPARAM};
    use windows::Win32::UI::WindowsAndMessaging::{
        EnumWindows, GetWindowThreadProcessId, PostMessageW, SC_CLOSE, WM_SYSCOMMAND,
    };
    use windows::core::BOOL;

    struct Ctx {
        pid: u32,
    }

    unsafe extern "system" fn enum_cb(hwnd: HWND, lparam: LPARAM) -> BOOL {
        let ctx = unsafe { &*(lparam.0 as *const Ctx) };
        let mut win_pid: u32 = 0;
        unsafe {
            GetWindowThreadProcessId(hwnd, Some(&mut win_pid));
        }
        if win_pid == ctx.pid {
            unsafe {
                let _ = PostMessageW(
                    Some(hwnd),
                    WM_SYSCOMMAND,
                    WPARAM(SC_CLOSE as usize),
                    LPARAM(0),
                );
            }
        }
        BOOL(1)
    }

    let ctx = Ctx { pid: target_pid };
    unsafe {
        let _ = EnumWindows(Some(enum_cb), LPARAM(&ctx as *const Ctx as isize));
    }
}

#[cfg(windows)]
fn spawn_presentmon_elevated_windows(
    presentmon_exe: &Path,
    output_csv: &Path,
) -> Result<u32, String> {
    use std::ffi::OsStr;
    use std::os::windows::ffi::OsStrExt;
    use windows::Win32::Foundation::{CloseHandle, ERROR_CANCELLED, GetLastError};
    use windows::Win32::System::Threading::GetProcessId;
    use windows::Win32::UI::Shell::{SEE_MASK_NOCLOSEPROCESS, SHELLEXECUTEINFOW, ShellExecuteExW};
    use windows::Win32::UI::WindowsAndMessaging::SW_HIDE;
    use windows::core::PCWSTR;

    let csv_escaped = output_csv.to_string_lossy().replace('"', "\\\"");
    let params = format!(
        "--process_name larp.exe --timed 30 --output_file \"{csv_escaped}\" --terminate_after_timed"
    );

    let verb_w: Vec<u16> = OsStr::new("runas").encode_wide().chain(Some(0)).collect();
    let file_w: Vec<u16> = presentmon_exe
        .as_os_str()
        .encode_wide()
        .chain(Some(0))
        .collect();
    let params_w: Vec<u16> = OsStr::new(&params).encode_wide().chain(Some(0)).collect();
    let dir_w: Option<Vec<u16>> = presentmon_exe
        .parent()
        .map(|p| p.as_os_str().encode_wide().chain(Some(0)).collect());

    let mut sei = SHELLEXECUTEINFOW {
        cbSize: std::mem::size_of::<SHELLEXECUTEINFOW>() as u32,
        fMask: SEE_MASK_NOCLOSEPROCESS,
        lpVerb: PCWSTR(verb_w.as_ptr()),
        lpFile: PCWSTR(file_w.as_ptr()),
        lpParameters: PCWSTR(params_w.as_ptr()),
        lpDirectory: dir_w
            .as_ref()
            .map_or(PCWSTR::null(), |v| PCWSTR(v.as_ptr())),
        nShow: SW_HIDE.0,
        ..Default::default()
    };

    if let Err(err) = unsafe { ShellExecuteExW(&mut sei) } {
        let last = unsafe { GetLastError() };
        if last == ERROR_CANCELLED || (err.code().0 as u32 & 0xFFFF) == ERROR_CANCELLED.0 {
            return Err("PresentMon elevation was cancelled by the user.".to_owned());
        }
        return Err(format!("Failed starting PresentMon elevated: {err}"));
    }

    let pid = if !sei.hProcess.is_invalid() {
        let p = unsafe { GetProcessId(sei.hProcess) };
        unsafe {
            let _ = CloseHandle(sei.hProcess);
        }
        p
    } else {
        0
    };
    Ok(pid)
}

/// Starts a timed 30-second PresentMon capture targeting `larp.exe`.
/// On Windows, launches elevated via `ShellExecuteExW` (`runas`) so ETW present capture succeeds.
pub fn start_presentmon_capture(
    presentmon_exe: &Path,
    logs_dir: &Path,
) -> Result<PresentMonResult, String> {
    if !presentmon_exe.is_file() {
        return Err(format!(
            "PresentMon executable not found at {}",
            presentmon_exe.display()
        ));
    }
    fs::create_dir_all(logs_dir)
        .map_err(|e| format!("Failed creating logs dir {}: {e}", logs_dir.display()))?;
    let epoch = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let output_csv = logs_dir.join(format!("presentmon-{epoch}.csv"));

    #[cfg(windows)]
    let pid = spawn_presentmon_elevated_windows(presentmon_exe, &output_csv)?;

    #[cfg(not(windows))]
    let pid = {
        let child = hidden_command(presentmon_exe)
            .args([
                "--process_name",
                "larp.exe",
                "--timed",
                "30",
                "--output_file",
                &output_csv.to_string_lossy(),
                "--terminate_after_timed",
            ])
            .spawn()
            .map_err(|e| format!("Failed starting PresentMon: {e}"))?;
        child.id()
    };

    Ok(PresentMonResult {
        output_csv: output_csv.to_string_lossy().into_owned(),
        pid,
    })
}

/// Runs `larp.exe recommend` (read-only, without `--apply`) and returns output.
pub fn run_larp_recommend(resolved: &ResolvedPaths) -> Result<RecommendResult, String> {
    let larp_exe = resolved
        .larp_exe
        .as_deref()
        .map(PathBuf::from)
        .ok_or_else(|| "larp.exe path is not configured.".to_owned())?;
    validate_larp_exe(&larp_exe)?;
    if !larp_exe.is_file() {
        return Err(format!("larp.exe not found at {}", larp_exe.display()));
    }

    let mut cmd = hidden_command(&larp_exe);
    if let Some(root) = resolved.larp_root.as_deref() {
        cmd.current_dir(root);
    }
    scrub_larp_env(&mut cmd);
    if let Some(cache) = resolved.cache_dir.as_deref() {
        cmd.env("LARP_CACHE_DIR", cache);
    }
    if let Some(data) = resolved.data_dir.as_deref() {
        cmd.env("LARP_DATA_DIR", data);
    }
    if let Some(game) = resolved.game_dir.as_deref() {
        cmd.env("LARP_GAME_DIR", game);
    }
    cmd.arg("recommend");
    if let Some(game_exe) = resolved.game_exe.as_deref() {
        cmd.arg(game_exe);
    }

    let out = cmd
        .output()
        .map_err(|e| format!("Failed running larp recommend: {e}"))?;
    let mut combined = String::from_utf8_lossy(&out.stdout).into_owned();
    let err = String::from_utf8_lossy(&out.stderr);
    if !err.trim().is_empty() {
        if !combined.is_empty() && !combined.ends_with('\n') {
            combined.push('\n');
        }
        combined.push_str(&err);
    }
    Ok(RecommendResult {
        exit_code: out.status.code(),
        output: combined,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn run_args_never_emit_zero_stream_budget() {
        let exe = Path::new(r"D:\Games\Title\game.exe");
        let args_uncapped = build_larp_run_args(exe, Some("series-s"), Some(0), None, true);
        assert!(!args_uncapped.contains(&"--stream-budget".to_owned()));
        assert!(args_uncapped.contains(&"--console".to_owned()));
        assert!(args_uncapped.contains(&"series-s".to_owned()));
        assert!(args_uncapped.contains(&"-skipToIIS".to_owned()));

        let args_capped = build_larp_run_args(exe, None, Some(3000), Some(8192), false);
        assert!(args_capped.contains(&"--stream-budget".to_owned()));
        assert!(args_capped.contains(&"3000".to_owned()));
        assert!(args_capped.contains(&"--card-budget".to_owned()));
        assert!(args_capped.contains(&"8192".to_owned()));
    }

    #[test]
    fn parses_last_fps_from_play_log() {
        let log = "\
2026-12-08T12:05:21Z INFO larp_gpu::host: 30.0 fps, 33.3 ms/frame (0.0 ms preparing)\n\
2026-12-08T12:05:29Z INFO larp_gpu::host: 48.6 fps, 20.5 ms/frame (4.2 ms preparing)\n";
        assert_eq!(parse_last_fps_from_text(log), Some(48.6));
    }

    #[test]
    fn parses_all_warm_stdout_formats() {
        assert_eq!(
            parse_warm_line("WARM_STAGE shaders 120/450 (cached=100 translated=18 failed=2)"),
            Some(WarmLineEvent::Stage {
                stage: WarmStageKind::Shaders,
                done: 120,
                total: 450,
                cached: 100,
                built: 18,
                failed: 2,
            })
        );

        assert_eq!(
            parse_warm_line("WARM_STAGE pipelines 500/1200 (cached=350 compiled=145 failed=5)"),
            Some(WarmLineEvent::Stage {
                stage: WarmStageKind::Pipelines,
                done: 500,
                total: 1200,
                cached: 350,
                built: 145,
                failed: 5,
            })
        );

        assert_eq!(
            parse_warm_line("WARM_DONE shaders=450/450 pipelines=1200/1200 elapsed_ms=14230"),
            Some(WarmLineEvent::Done {
                shaders_done: 450,
                shaders_total: 450,
                pipelines_done: 1200,
                pipelines_total: 1200,
                elapsed_ms: 14230,
            })
        );

        assert_eq!(
            parse_warm_line("No shader catalog found yet — run the game once to record shaders."),
            Some(WarmLineEvent::NoCatalog {
                message: "No shader catalog found yet — run the game once to record shaders."
                    .to_owned(),
            })
        );

        assert_eq!(parse_warm_line("   "), None);
        assert_eq!(parse_warm_line("INFO larp_gpu: unrelated log line"), None);
    }

    #[test]
    fn warm_args_builder_respects_optional_flags() {
        assert_eq!(build_larp_warm_args(false, None), vec!["warm"]);
        assert_eq!(
            build_larp_warm_args(true, Some(0)),
            vec!["warm", "--shaders-only"]
        );
        assert_eq!(
            build_larp_warm_args(false, Some(8)),
            vec!["warm", "--jobs", "8"]
        );
        assert_eq!(
            build_larp_warm_args(true, Some(4)),
            vec!["warm", "--shaders-only", "--jobs", "4"]
        );
    }

    #[test]
    fn recommended_warm_jobs_scales_with_ram_and_clamps_to_cores() {
        // <= 12_288 MiB (and unknown RAM 0 failing closed) -> 2
        assert_eq!(recommended_warm_jobs(0, 16), 2);
        assert_eq!(recommended_warm_jobs(8_192, 16), 2);
        assert_eq!(recommended_warm_jobs(12_288, 16), 2);
        // 16 GB (<= 18_432 MiB) -> 4
        assert_eq!(recommended_warm_jobs(16_384, 16), 4);
        assert_eq!(recommended_warm_jobs(18_432, 16), 4);
        // 24 GB (<= 26_624 MiB) -> 6
        assert_eq!(recommended_warm_jobs(24_576, 16), 6);
        assert_eq!(recommended_warm_jobs(26_624, 16), 6);
        // 32 GB (<= 36_864 MiB) -> 8
        assert_eq!(recommended_warm_jobs(32_768, 16), 8);
        assert_eq!(recommended_warm_jobs(36_864, 16), 8);
        // > 36_864 MiB -> 12
        assert_eq!(recommended_warm_jobs(36_865, 32), 12);
        assert_eq!(recommended_warm_jobs(65_536, 32), 12);
        // Core reserve (cores - 1 when >= 4) and clamping (0 -> 1)
        assert_eq!(recommended_warm_jobs(65_536, 8), 7);
        assert_eq!(recommended_warm_jobs(32_768, 4), 3);
        assert_eq!(recommended_warm_jobs(16_384, 3), 3);
        assert_eq!(recommended_warm_jobs(16_384, 2), 2);
        assert_eq!(recommended_warm_jobs(65_536, 0), 1);
    }

    #[test]
    fn strip_ansi_removes_color_csi_sequences_cleanly() {
        let tracing_err = "\x1b[2m2026-12-15T19:00:00.123Z\x1b[0m \x1b[31mERROR\x1b[0m \x1b[2mlarp_gpu::host\x1b[0m: shader compile failed";
        assert_eq!(
            strip_ansi(tracing_err),
            "2026-12-15T19:00:00.123Z ERROR larp_gpu::host: shader compile failed"
        );
        // Ensure private-mode CSI, intermediate bytes, and truecolor SGR are stripped cleanly
        assert_eq!(
            strip_ansi("\x1b[?25l\x1b[1;38;2;255;0;0mFAIL\x1b[0m \x1b[1 qok\x1b[?25h"),
            "FAIL ok"
        );
        // Plain text and UTF-8 em-dash remain intact
        assert_eq!(strip_ansi("plain text line"), "plain text line");
        assert_eq!(
            strip_ansi("\x1b[33mNo shader catalog found yet — run the game once to record shaders.\x1b[0m"),
            "No shader catalog found yet — run the game once to record shaders."
        );
        // parse_warm_line handles ANSI-colored stdout lines cleanly too
        assert_eq!(
            parse_warm_line("\x1b[32mWARM_STAGE shaders 10/20 (cached=5 translated=5 failed=0)\x1b[0m"),
            Some(WarmLineEvent::Stage {
                stage: WarmStageKind::Shaders,
                done: 10,
                total: 20,
                cached: 5,
                built: 5,
                failed: 0,
            })
        );
    }

    #[test]
    fn launch_mode_debug_dred_wire_round_trip() {
        let json = serde_json::to_string(&LaunchMode::DebugDred30s).unwrap();
        assert_eq!(json, "\"debugDred30s\"");
        let back: LaunchMode = serde_json::from_str(&json).unwrap();
        assert_eq!(back, LaunchMode::DebugDred30s);

        let dred_json = serde_json::to_string(&LaunchMode::DredOnly).unwrap();
        assert_eq!(dred_json, "\"dredOnly\"");
        let dred_back: LaunchMode = serde_json::from_str(&dred_json).unwrap();
        assert_eq!(dred_back, LaunchMode::DredOnly);
    }

    #[test]
    fn shared_larp_env_emits_game_dir_and_bin_shader_replace() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "larp-launcher-shared-env-{}-{nanos}",
            std::process::id()
        ));
        let bin_dir = root.join("bin");
        let bin_sr = bin_dir.join("shader-replace");
        let game_dir = root.join("game");
        fs::create_dir_all(&bin_sr).unwrap();
        fs::create_dir_all(&game_dir).unwrap();

        let larp_exe = bin_dir.join("larp.exe");
        let resolved = ResolvedPaths {
            larp_root: Some(root.to_string_lossy().into_owned()),
            game_dir: Some(game_dir.to_string_lossy().into_owned()),
            cache_dir: Some(root.join("cache").to_string_lossy().into_owned()),
            data_dir: Some(root.join("data").to_string_lossy().into_owned()),
            ..Default::default()
        };

        let env = build_shared_larp_env(&resolved, &larp_exe);
        assert!(env.contains(&("LARP_GAME_DIR", game_dir)));
        assert!(env.contains(&("LARP_SHADER_REPLACE", bin_sr)));

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn parse_last_fps_from_log_decodes_utf16_le_bom() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "larp-launcher-utf16-fps-{}-{nanos}.log",
            std::process::id()
        ));
        let text = "INFO larp_gpu::host: 42.5 fps, 23.5 ms/frame\r\nINFO larp_gpu::host: 61.2 fps, 16.3 ms/frame\r\n";
        let mut bytes = vec![0xFFu8, 0xFE];
        for unit in text.encode_utf16() {
            bytes.extend_from_slice(&unit.to_le_bytes());
        }
        fs::write(&path, bytes).unwrap();
        assert_eq!(parse_last_fps_from_log(&path), Some(61.2));
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn rt_env_for_launch_sets_larp_rt_gi_for_alchemist_8gb_and_explicit_toggle() {
        use crate::doctor::{GpuVendor, HardwareInfo};
        use crate::state::LaunchPrefs;

        let make_hw = |vendor_id: u32, device_id: u32, vram_mb: u64, is_uma: bool| HardwareInfo {
            gpu_name: None,
            vendor: GpuVendor::from_pci_id(vendor_id),
            vendor_id,
            device_id,
            vram_mb,
            is_uma,
            local_budget_mb: vram_mb,
            driver_version: "32.0.101.9175".to_owned(),
            rebar_status: "Enabled".to_owned(),
            logical_cores: 16,
            total_ram_mb: 32_768,
            commit_limit_mb: 40_960,
            os_version: "Windows 11".to_owned(),
        };

        let a750 = make_hw(0x8086, 0x56a1, 8192, false);
        let a770_16 = make_hw(0x8086, 0x56a0, 16_384, false);
        let b580 = make_hw(0x8086, 0xe20b, 12_288, false);
        let lnl = make_hw(0x8086, 0x64a0, 128, true);
        let rtx5060 = make_hw(0x10de, 0x2d05, 8192, false);
        let rx7600 = make_hw(0x1002, 0x7480, 8192, false);

        let default_prefs = LaunchPrefs::default();
        assert_eq!(rt_env_for_launch(&default_prefs, &a750), Some(("LARP_RT", "gi")));
        assert_eq!(rt_env_for_launch(&default_prefs, &a770_16), None);
        assert_eq!(rt_env_for_launch(&default_prefs, &b580), None);
        assert_eq!(rt_env_for_launch(&default_prefs, &lnl), None);
        assert_eq!(rt_env_for_launch(&default_prefs, &rtx5060), None);
        assert_eq!(rt_env_for_launch(&default_prefs, &rx7600), None);

        let force_on = LaunchPrefs { lite_rt: Some(true), ..LaunchPrefs::default() };
        assert_eq!(rt_env_for_launch(&force_on, &b580), Some(("LARP_RT", "gi")));
        assert_eq!(rt_env_for_launch(&force_on, &rtx5060), Some(("LARP_RT", "gi")));

        let force_off = LaunchPrefs { lite_rt: Some(false), ..LaunchPrefs::default() };
        assert_eq!(rt_env_for_launch(&force_off, &a750), None);
    }

    #[test]
    fn alias_share_is_off_unless_asked_and_survives_the_state_file() {
        use crate::state::LaunchPrefs;
        let of = |json: &str| serde_json::from_str::<LaunchPrefs>(json).unwrap();
        assert_eq!(alias_share_env(&LaunchPrefs::default()), None);
        assert_eq!(alias_share_env(&of(r#"{"aliasShare":"safe"}"#)), Some(("LARP_ALIAS_SHARE", "uav")));
        assert_eq!(alias_share_env(&of(r#"{"aliasShare":"full"}"#)), Some(("LARP_ALIAS_SHARE", "1")));
        for off in [r#"{"aliasShare":"off"}"#, r#"{"aliasShare":"bogus"}"#, r#"{"aliasShare":null}"#, r#"{"cardCompact":true}"#] {
            assert_eq!(alias_share_env(&of(off)), None, "{off}");
        }
        let kept = serde_json::to_string(&of(r#"{"aliasShare":"safe"}"#)).unwrap();
        assert!(kept.contains(r#""aliasShare":"safe""#));
    }

    #[test]
    fn card_compact_is_off_unless_asked_and_survives_the_state_file() {
        use crate::state::LaunchPrefs;
        assert_eq!(card_compact_env(&LaunchPrefs::default()), None);
        let on: LaunchPrefs = serde_json::from_str(r#"{"cardCompact":true}"#).unwrap();
        assert_eq!(card_compact_env(&on), Some(("LARP_CARD_COMPACT", "1")));
        assert!(serde_json::to_string(&on).unwrap().contains(r#""cardCompact":true"#));
        // A state file of an earlier launcher has no such key.
        let old: LaunchPrefs = serde_json::from_str(r#"{"skipToIis":true}"#).unwrap();
        assert!(!old.card_compact);
    }

    #[test]
    fn dispatch_overlap_env_gates_to_intel_and_never_guesses_without_hw() {
        use crate::doctor::{GpuVendor, HardwareInfo};
        use crate::state::LaunchPrefs;

        let make_hw = |vendor_id: u32, device_id: u32, vram_mb: u64, is_uma: bool| HardwareInfo {
            gpu_name: None,
            vendor: GpuVendor::from_pci_id(vendor_id),
            vendor_id,
            device_id,
            vram_mb,
            is_uma,
            local_budget_mb: vram_mb,
            driver_version: "32.0.101.9175".to_owned(),
            rebar_status: "Enabled".to_owned(),
            logical_cores: 16,
            total_ram_mb: 32_768,
            commit_limit_mb: 40_960,
            os_version: "Windows 11".to_owned(),
        };

        let b580 = make_hw(0x8086, 0xe20b, 12_288, false);
        let b570 = make_hw(0x8086, 0xe20c, 10_240, false);
        let a750 = make_hw(0x8086, 0x56a1, 8192, false);
        let lnl = make_hw(0x8086, 0x64a0, 128, true);
        let rtx5060 = make_hw(0x10de, 0x2d05, 8192, false);
        let rx7600 = make_hw(0x1002, 0x7480, 8192, false);

        let default_prefs = LaunchPrefs::default();
        let pref_all = LaunchPrefs { dispatch_overlap: Some("all".into()), ..LaunchPrefs::default() };
        let pref_skinning = LaunchPrefs { dispatch_overlap: Some("skinning".into()), ..LaunchPrefs::default() };
        let pref_off = LaunchPrefs { dispatch_overlap: Some("off".into()), ..LaunchPrefs::default() };
        let pref_invalid = LaunchPrefs { dispatch_overlap: Some("bogus".into()), ..LaunchPrefs::default() };

        // Intel defaults to "skinning" -> LARP_DISPATCH_OVERLAP=skinning.
        for hw in [&b580, &b570, &a750, &lnl] {
            assert_eq!(dispatch_overlap_env(&default_prefs, Some(hw)), Some(("LARP_DISPATCH_OVERLAP", "skinning")));
            assert_eq!(dispatch_overlap_env(&pref_all, Some(hw)), Some(("LARP_DISPATCH_OVERLAP", "1")));
            assert_eq!(dispatch_overlap_env(&pref_skinning, Some(hw)), Some(("LARP_DISPATCH_OVERLAP", "skinning")));
            assert_eq!(dispatch_overlap_env(&pref_off, Some(hw)), None);
            assert_eq!(dispatch_overlap_env(&pref_invalid, Some(hw)), Some(("LARP_DISPATCH_OVERLAP", "skinning")));
        }

        // Non-Intel always omits LARP_DISPATCH_OVERLAP regardless of preference.
        for hw in [&rtx5060, &rx7600] {
            assert_eq!(dispatch_overlap_env(&default_prefs, Some(hw)), None);
            assert_eq!(dispatch_overlap_env(&pref_all, Some(hw)), None);
            assert_eq!(dispatch_overlap_env(&pref_skinning, Some(hw)), None);
            assert_eq!(dispatch_overlap_env(&pref_off, Some(hw)), None);
        }

        // Unknown hardware (detection failed): only emit explicit "all" or "skinning".
        assert_eq!(dispatch_overlap_env(&default_prefs, None), None);
        assert_eq!(dispatch_overlap_env(&pref_off, None), None);
        assert_eq!(dispatch_overlap_env(&pref_invalid, None), None);
        assert_eq!(dispatch_overlap_env(&pref_skinning, None), Some(("LARP_DISPATCH_OVERLAP", "skinning")));
        assert_eq!(dispatch_overlap_env(&pref_all, None), Some(("LARP_DISPATCH_OVERLAP", "1")));
    }
}

/// Returns `Some(("LARP_RT", "gi"))` when Lite RT is enabled via `launch_prefs.lite_rt`
/// (or by default on discrete 8 GB Intel Arc Alchemist), else `None` (Full RT default).
pub fn rt_env_for_launch(
    launch_prefs: &crate::state::LaunchPrefs,
    hw: &crate::doctor::HardwareInfo,
) -> Option<(&'static str, &'static str)> {
    crate::state::effective_lite_rt(
        launch_prefs.lite_rt,
        hw.vendor_id,
        hw.device_id,
        hw.vram_mb,
        hw.is_uma,
    )
    .then_some(("LARP_RT", "gi"))
}

/// `LARP_ALIAS_SHARE` for "Share Texture Memory": `uav` for `"safe"` (buffers and 2D textures only
/// shaders write), `1` for `"full"` (render targets and 3D textures too), else `None`: the build's
/// default, off on a card with a budget of 10 GB or more. Runtime-only (`Cache: NONE`).
pub fn alias_share_env(launch_prefs: &crate::state::LaunchPrefs) -> Option<(&'static str, &'static str)> {
    match launch_prefs.alias_share.as_deref() {
        Some("safe") => Some(("LARP_ALIAS_SHARE", "uav")),
        Some("full") => Some(("LARP_ALIAS_SHARE", "1")),
        _ => None,
    }
}

/// `LARP_CARD_COMPACT=1` when "Card Compact" is on, else `None` (the build's default, off).
/// Runtime-only (`Cache: NONE`), so a warm needs no copy of it.
pub fn card_compact_env(launch_prefs: &crate::state::LaunchPrefs) -> Option<(&'static str, &'static str)> {
    launch_prefs.card_compact.then_some(("LARP_CARD_COMPACT", "1"))
}

/// Returns the `LARP_DISPATCH_OVERLAP` env var pair for a launch:
/// - `"all"` -> `Some(("LARP_DISPATCH_OVERLAP", "1"))`
/// - `"skinning"` -> `Some(("LARP_DISPATCH_OVERLAP", "skinning"))`
/// - `"off"` (or unknown/non-Intel) -> `None`
///
/// When `hw` is `None` (detection failed), only explicit `"all"` or `"skinning"` is emitted.
pub fn dispatch_overlap_env(
    launch_prefs: &crate::state::LaunchPrefs,
    hw: Option<&crate::doctor::HardwareInfo>,
) -> Option<(&'static str, &'static str)> {
    let mode = match hw {
        Some(info) => crate::state::effective_dispatch_overlap(
            launch_prefs.dispatch_overlap.as_deref(),
            info.vendor_id,
        ),
        None => crate::state::normalize_dispatch_overlap(
            launch_prefs.dispatch_overlap.as_deref(),
        )
        .unwrap_or("off"),
    };
    match mode {
        "all" => Some(("LARP_DISPATCH_OVERLAP", "1")),
        "skinning" => Some(("LARP_DISPATCH_OVERLAP", "skinning")),
        _ => None,
    }
}
