//! Persistent launcher state under `%LOCALAPPDATA%\larp-launcher\state.json`
//! with same-directory atomic writes (`tmp` + `sync_all` + atomic replace).

use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};

static TMP_COUNTER: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct ConfiguredPaths {
    pub game_dir: Option<String>,
    pub larp_exe: Option<String>,
    pub data_dir: Option<String>,
    pub cache_dir: Option<String>,
    pub presentmon_exe: Option<String>,
}

fn default_theme() -> String {
    "auto".to_owned()
}

fn default_font() -> String {
    "jakarta".to_owned()
}

fn default_ui_scale() -> f64 {
    1.0
}

fn default_locale() -> String {
    "auto".to_owned()
}

pub fn normalize_theme(raw: &str) -> String {
    match raw.trim().to_ascii_lowercase().as_str() {
        "auto" | "dark" | "emerald" | "obsidian-emerald" | "" => "auto".to_owned(),
        "graphite" => "graphite".to_owned(),
        "daylight" => "daylight".to_owned(),
        "high-contrast" | "colorblind" => "high-contrast".to_owned(),
        _ => "auto".to_owned(),
    }
}

pub fn normalize_font(raw: &str) -> String {
    match raw.trim().to_ascii_lowercase().as_str() {
        "geist" => "geist".to_owned(),
        _ => "jakarta".to_owned(),
    }
}

pub fn clamp_ui_scale(scale: f64) -> f64 {
    if scale.is_finite() {
        scale.clamp(0.75, 1.75)
    } else {
        1.0
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct UiPrefs {
    #[serde(default = "default_theme")]
    pub theme: String,
    #[serde(default = "default_font")]
    pub font: String,
    #[serde(default = "default_ui_scale")]
    pub ui_scale: f64,
    #[serde(default = "default_locale")]
    pub locale: String,
}

impl Default for UiPrefs {
    fn default() -> Self {
        Self {
            theme: default_theme(),
            font: default_font(),
            ui_scale: default_ui_scale(),
            locale: default_locale(),
        }
    }
}

impl UiPrefs {
    pub fn normalize(&mut self) {
        self.theme = normalize_theme(&self.theme);
        self.font = normalize_font(&self.font);
        self.ui_scale = clamp_ui_scale(self.ui_scale);
        if self.locale.trim().is_empty() {
            self.locale = default_locale();
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct LaunchPrefs {
    pub skip_to_iis: bool,
    pub console_override: Option<String>,
    pub stream_budget_override: Option<u64>,
    pub card_budget_override: Option<u64>,
    pub lite_rt: Option<bool>,
    #[serde(default)]
    pub dispatch_overlap: Option<String>,
    /// "Card Compact" (LARP_CARD_COMPACT=1): smaller placed-buffer heaps. Off unless asked for.
    #[serde(default)]
    pub card_compact: bool,
    /// "Share Texture Memory" (LARP_ALIAS_SHARE): `"safe"` or `"full"`; anything else is off,
    /// which leaves the choice to the build.
    #[serde(default)]
    pub alias_share: Option<String>,
}

/// Normalizes a user-supplied `dispatch_overlap` preference into `"off"`, `"skinning"`, or `"all"`.
/// Returns `None` for unset or unrecognized values so callers can fall back to the hardware default.
pub fn normalize_dispatch_overlap(pref: Option<&str>) -> Option<&'static str> {
    match pref.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("off") => Some("off"),
        Some("skinning") => Some("skinning"),
        Some("all") => Some("all"),
        _ => None,
    }
}

/// Intel Arc GPUs (`vendor_id == 0x8086`: Battlemage, Alchemist, Lunar Lake/UMA) default to
/// `"skinning"` for `LARP_DISPATCH_OVERLAP`; non-Intel GPUs always default to `"off"`.
pub fn default_dispatch_overlap_for_hardware(vendor_id: u32) -> &'static str {
    if vendor_id == 0x8086 {
        "skinning"
    } else {
        "off"
    }
}

/// Resolves the effective compute dispatch overlap mode (`"off"`, `"skinning"`, or `"all"`).
/// Non-Intel GPUs (`vendor_id != 0x8086`) ALWAYS return `"off"`.
pub fn effective_dispatch_overlap(pref: Option<&str>, vendor_id: u32) -> &'static str {
    if vendor_id != 0x8086 {
        return "off";
    }
    normalize_dispatch_overlap(pref).unwrap_or_else(|| default_dispatch_overlap_for_hardware(vendor_id))
}

/// Discrete 8 GB Intel Arc Alchemist (`Xe-HPG`, `0x56xx`, `<= 9216 MiB` VRAM, non-UMA)
/// defaults to Lite RT (`LARP_RT=gi`) when `LaunchPrefs::lite_rt` is unset (`None`).
/// Battlemage (B580/B570), Lunar Lake (UMA), A770 16 GB, NVIDIA, and AMD default to Full RT.
pub fn default_lite_rt_for_hardware(
    vendor_id: u32,
    device_id: u32,
    vram_mb: u64,
    is_uma: bool,
) -> bool {
    let is_alchemist = vendor_id == 0x8086 && (device_id & 0xff00) == 0x5600;
    is_alchemist && !is_uma && vram_mb > 0 && vram_mb <= 9216
}

/// Resolves whether Lite RT (`LARP_RT=gi`) is enabled for a launch given user preference and GPU.
pub fn effective_lite_rt(
    pref: Option<bool>,
    vendor_id: u32,
    device_id: u32,
    vram_mb: u64,
    is_uma: bool,
) -> bool {
    pref.unwrap_or_else(|| default_lite_rt_for_hardware(vendor_id, device_id, vram_mb, is_uma))
}

impl LaunchPrefs {
    /// Clears any stale console override when a preset explicitly writes a console profile.
    pub fn clear_console_override_for_preset(&mut self, preset_sets_console: bool) -> bool {
        if preset_sets_console && self.console_override.is_some() {
            self.console_override = None;
            return true;
        }
        false
    }

    /// Clears both hidden budget CLI overrides (`stream_budget_override` and `card_budget_override`).
    /// Returns `true` if either override was previously set.
    pub fn clear_budget_overrides(&mut self) -> bool {
        let cleared_stream = self.stream_budget_override.take().is_some();
        let cleared_card = self.card_budget_override.take().is_some();
        cleared_stream || cleared_card
    }

    /// Clears any CLI override whose corresponding INI key appears in `keys`
    /// (`"console"`, `"stream_budget"`, `"card_budget"`).
    /// Returns `true` if at least one override was cleared.
    pub fn clear_overrides_for_keys(&mut self, keys: &[&str]) -> bool {
        let mut changed = false;
        for &raw in keys {
            match raw.trim().to_ascii_lowercase().as_str() {
                "console" if self.console_override.take().is_some() => changed = true,
                "stream_budget" if self.stream_budget_override.take().is_some() => changed = true,
                "card_budget" if self.card_budget_override.take().is_some() => changed = true,
                _ => {}
            }
        }
        changed
    }
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct SessionTelemetry {
    pub launches: u64,
    pub total_play_secs: u64,
    pub last_played_epoch: Option<u64>,
    pub last_exit_code: Option<i32>,
    pub last_error: Option<String>,
    pub last_session_fps: Option<f64>,
}

pub const CURRENT_SCHEMA_VERSION: u32 = 3;

fn default_legacy_schema_version() -> u32 {
    0
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct LauncherState {
    #[serde(default = "default_legacy_schema_version")]
    pub schema_version: u32,
    pub paths: ConfiguredPaths,
    pub ui: UiPrefs,
    pub launch: LaunchPrefs,
    pub active_profile: String,
    pub telemetry: SessionTelemetry,
    pub first_run_completed: bool,
    pub setup_checklist_dismissed: bool,
    pub custom_hero_banner_path: Option<String>,
}

impl Default for LauncherState {
    fn default() -> Self {
        Self {
            schema_version: CURRENT_SCHEMA_VERSION,
            paths: ConfiguredPaths::default(),
            ui: UiPrefs::default(),
            launch: LaunchPrefs::default(),
            active_profile: "default".to_owned(),
            telemetry: SessionTelemetry::default(),
            first_run_completed: false,
            setup_checklist_dismissed: false,
            custom_hero_banner_path: None,
        }
    }
}

/// One-time migration for schema_version < 3: unconditionally clears hidden legacy
/// `stream_budget_override` and `card_budget_override` CLI overrides regardless of GPU VRAM or UMA,
/// since `settings.ini` / `menu_style.ini` is the single source of truth and there is no UI for
/// those CLI overrides. Keeps `console_override` and `skip_to_iis` intact.
pub fn migrate_legacy_state(state: &mut LauncherState, _is_uma: bool, _vram_mb: u64) -> bool {
    if state.schema_version >= CURRENT_SCHEMA_VERSION {
        return false;
    }
    state.launch.clear_budget_overrides();
    state.schema_version = CURRENT_SCHEMA_VERSION;
    true
}

/// Returns `%LOCALAPPDATA%\larp-launcher` (falling back to temp dir only if env is absent).
pub fn launcher_data_dir() -> PathBuf {
    if let Some(local) = std::env::var_os("LOCALAPPDATA")
        && !local.is_empty()
    {
        return PathBuf::from(local).join("larp-launcher");
    }
    if let Some(home) = std::env::var_os("USERPROFILE")
        && !home.is_empty()
    {
        return PathBuf::from(home)
            .join("AppData")
            .join("Local")
            .join("larp-launcher");
    }
    std::env::temp_dir().join("larp-launcher")
}

pub fn state_file_path(base_dir: &Path) -> PathBuf {
    base_dir.join("state.json")
}

pub fn load_state(base_dir: &Path) -> (LauncherState, Option<String>) {
    let path = state_file_path(base_dir);
    let bytes = match fs::read(&path) {
        Ok(b) => b,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return (LauncherState::default(), None);
        }
        Err(e) => {
            return (
                LauncherState::default(),
                Some(format!("Could not read {}: {e}", path.display())),
            );
        }
    };
    match serde_json::from_slice::<LauncherState>(&bytes) {
        Ok(mut state) => {
            state.ui.normalize();
            if state.active_profile.trim().is_empty() {
                state.active_profile = "default".to_owned();
            }
            (state, None)
        }
        Err(e) => (
            LauncherState::default(),
            Some(format!("Corrupt state.json reset to defaults: {e}")),
        ),
    }
}

pub fn save_state(base_dir: &Path, state: &LauncherState) -> Result<(), String> {
    let mut normalized = state.clone();
    normalized.ui.normalize();
    if normalized.active_profile.trim().is_empty() {
        normalized.active_profile = "default".to_owned();
    }
    let json = serde_json::to_vec_pretty(&normalized)
        .map_err(|e| format!("Failed to serialize launcher state: {e}"))?;
    atomic_write(&state_file_path(base_dir), &json)
}

/// Atomically writes `bytes` to `target` using a same-directory temporary file,
/// `sync_all`, and atomic rename/replace.
pub fn atomic_write(target: &Path, bytes: &[u8]) -> Result<(), String> {
    let parent = target
        .parent()
        .ok_or_else(|| format!("Target path has no parent: {}", target.display()))?;
    fs::create_dir_all(parent)
        .map_err(|e| format!("Failed to create directory {}: {e}", parent.display()))?;

    let seq = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let file_name = target
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("file");
    let tmp_path = parent.join(format!(".{file_name}.{pid}.{seq}.tmp"));

    let write_res = (|| -> std::io::Result<()> {
        let mut f = OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&tmp_path)?;
        f.write_all(bytes)?;
        f.sync_all()?;
        Ok(())
    })();

    if let Err(e) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(format!("Failed writing temp file {}: {e}", tmp_path.display()));
    }

    if let Err(e) = replace_file(&tmp_path, target) {
        let _ = fs::remove_file(&tmp_path);
        return Err(format!(
            "Failed replacing {} from {}: {e}",
            target.display(),
            tmp_path.display()
        ));
    }
    Ok(())
}

#[cfg(windows)]
fn replace_file(from: &Path, to: &Path) -> std::io::Result<()> {
    use std::os::windows::ffi::OsStrExt;
    use windows::Win32::Storage::FileSystem::{
        MOVEFILE_REPLACE_EXISTING, MOVEFILE_WRITE_THROUGH, MoveFileExW,
    };
    use windows::core::PCWSTR;

    let from_w: Vec<u16> = from.as_os_str().encode_wide().chain(Some(0)).collect();
    let to_w: Vec<u16> = to.as_os_str().encode_wide().chain(Some(0)).collect();
    unsafe {
        MoveFileExW(
            PCWSTR(from_w.as_ptr()),
            PCWSTR(to_w.as_ptr()),
            MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH,
        )
    }
    .map_err(|e| std::io::Error::from_raw_os_error(e.code().0))
}

#[cfg(not(windows))]
fn replace_file(from: &Path, to: &Path) -> std::io::Result<()> {
    fs::rename(from, to)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(label: &str) -> PathBuf {
        let seq = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "larp-launcher-state-{label}-{}-{seq}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn clear_console_override_for_preset_clears_only_when_preset_sets_console() {
        let mut prefs = LaunchPrefs {
            console_override: Some("series-x".to_owned()),
            ..LaunchPrefs::default()
        };
        assert!(!prefs.clear_console_override_for_preset(false));
        assert_eq!(prefs.console_override.as_deref(), Some("series-x"));

        assert!(prefs.clear_console_override_for_preset(true));
        assert!(prefs.console_override.is_none());
        assert!(!prefs.clear_console_override_for_preset(true));
    }

    #[test]
    fn atomic_state_round_trip() {
        let dir = temp_dir("rt");
        let mut st = LauncherState::default();
        st.paths.game_dir = Some(r"D:\Games\SampleTitle".to_owned());
        st.ui.theme = "graphite".to_owned();
        st.ui.font = "geist".to_owned();
        st.ui.ui_scale = 1.65;
        st.telemetry.launches = 3;
        st.first_run_completed = true;
        st.setup_checklist_dismissed = false;
        st.custom_hero_banner_path = Some(r"D:\Wallpapers\custom.png".to_owned());
        save_state(&dir, &st).expect("save succeeds");
        let (loaded, notice) = load_state(&dir);
        assert!(notice.is_none());
        assert_eq!(loaded, st);
        assert!(loaded.first_run_completed);
        assert_eq!(
            loaded.custom_hero_banner_path.as_deref(),
            Some(r"D:\Wallpapers\custom.png")
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn legacy_ui_prefs_normalize_and_scale_clamps_to_175() {
        let dir = temp_dir("legacy");
        let legacy_json = r#"{
            "ui": {
                "theme": "obsidian-emerald",
                "uiScale": 2.2,
                "locale": "en"
            }
        }"#;
        atomic_write(&state_file_path(&dir), legacy_json.as_bytes()).unwrap();
        let (loaded, notice) = load_state(&dir);
        assert!(notice.is_none());
        assert_eq!(loaded.ui.theme, "auto");
        assert_eq!(loaded.ui.font, "jakarta");
        assert_eq!(loaded.ui.ui_scale, 1.75);
        assert_eq!(loaded.ui.locale, "en");

        let colorblind_json = r#"{ "ui": { "theme": "colorblind", "font": "unknown", "uiScale": 0.5 } }"#;
        atomic_write(&state_file_path(&dir), colorblind_json.as_bytes()).unwrap();
        let (loaded2, _) = load_state(&dir);
        assert_eq!(loaded2.ui.theme, "high-contrast");
        assert_eq!(loaded2.ui.font, "jakarta");
        assert_eq!(loaded2.ui.ui_scale, 0.75);

        assert_eq!(normalize_theme("dark"), "auto");
        assert_eq!(normalize_theme("emerald"), "auto");
        assert_eq!(normalize_theme("daylight"), "daylight");
        assert_eq!(normalize_font("geist"), "geist");
        assert_eq!(clamp_ui_scale(f64::NAN), 1.0);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn clear_overrides_for_keys_and_clear_budget_overrides() {
        let mut prefs = LaunchPrefs {
            skip_to_iis: true,
            console_override: Some("series-x".to_owned()),
            stream_budget_override: Some(2048),
            card_budget_override: Some(4096),
            lite_rt: None,
            dispatch_overlap: None,
            card_compact: false,
            alias_share: None,
        };

        assert!(!prefs.clear_overrides_for_keys(&["resolution", "upscaler"]));
        assert_eq!(prefs.console_override.as_deref(), Some("series-x"));
        assert_eq!(prefs.stream_budget_override, Some(2048));
        assert_eq!(prefs.card_budget_override, Some(4096));
        assert!(prefs.skip_to_iis);

        assert!(prefs.clear_overrides_for_keys(&["stream_budget"]));
        assert_eq!(prefs.stream_budget_override, None);
        assert_eq!(prefs.console_override.as_deref(), Some("series-x"));
        assert_eq!(prefs.card_budget_override, Some(4096));
        assert!(!prefs.clear_overrides_for_keys(&["stream_budget"]));

        assert!(prefs.clear_overrides_for_keys(&["console", "card_budget"]));
        assert_eq!(prefs.console_override, None);
        assert_eq!(prefs.card_budget_override, None);
        assert!(prefs.skip_to_iis);
        assert!(!prefs.clear_overrides_for_keys(&["console", "card_budget"]));

        let mut budgets = LaunchPrefs {
            skip_to_iis: true,
            console_override: Some("series-s".to_owned()),
            stream_budget_override: Some(3400),
            card_budget_override: Some(8192),
            lite_rt: None,
            dispatch_overlap: None,
            card_compact: false,
            alias_share: None,
        };
        assert!(budgets.clear_budget_overrides());
        assert_eq!(budgets.stream_budget_override, None);
        assert_eq!(budgets.card_budget_override, None);
        assert_eq!(budgets.console_override.as_deref(), Some("series-s"));
        assert!(budgets.skip_to_iis);
        assert!(!budgets.clear_budget_overrides());
    }

    #[test]
    fn schema_v0_v1_v2_migration_clears_all_budget_overrides_unconditionally_and_preserves_v3_manual() {
        let dir = temp_dir("migrate-v3");
        let legacy_v0_json = r#"{
            "launch": {
                "skipToIis": true,
                "consoleOverride": "series-x",
                "streamBudgetOverride": 3400,
                "cardBudgetOverride": 6144
            }
        }"#;
        atomic_write(&state_file_path(&dir), legacy_v0_json.as_bytes()).unwrap();
        let (mut loaded, _) = load_state(&dir);
        assert_eq!(loaded.schema_version, 0);
        assert_eq!(loaded.launch.stream_budget_override, Some(3400));
        assert_eq!(loaded.launch.card_budget_override, Some(6144));

        // B580 (12 GiB discrete): clears both budget overrides, preserves console_override & skip_to_iis.
        assert!(migrate_legacy_state(&mut loaded, false, 12_288));
        assert_eq!(loaded.schema_version, CURRENT_SCHEMA_VERSION);
        assert_eq!(loaded.launch.stream_budget_override, None);
        assert_eq!(loaded.launch.card_budget_override, None);
        assert_eq!(loaded.launch.console_override.as_deref(), Some("series-x"));
        assert!(loaded.launch.skip_to_iis);

        // Schema v3 manual overrides stay until explicitly cleared.
        loaded.launch.stream_budget_override = Some(3072);
        loaded.launch.card_budget_override = Some(8192);
        assert!(!migrate_legacy_state(&mut loaded, false, 12_288));
        assert_eq!(loaded.launch.stream_budget_override, Some(3072));
        assert_eq!(loaded.launch.card_budget_override, Some(8192));

        // v0, v1, v2 states on B580 (12288 MB), B570 (10074 MB), 8 GB (8192 MB), and UMA (16384 MB)
        // all clear Some(2048), Some(3400), and card_budget_override unconditionally.
        let cases: &[(u32, bool, u64, u64, u64)] = &[
            (0, false, 12_288, 2048, 4096),
            (1, false, 10_074, 2048, 6144), // B570 10074 MB
            (2, false, 10_074, 2048, 6144), // B570 10074 MB already on v2
            (2, false, 12_288, 3400, 8192), // B580 on v2
            (1, false, 8_192, 3400, 4096),  // 8 GB discrete
            (2, false, 8_192, 2048, 4096),  // 8 GB discrete on v2
            (0, true, 16_384, 3400, 4096),  // UMA
            (2, true, 16_384, 2048, 6144),  // UMA on v2
        ];
        for &(ver, is_uma, vram_mb, stream_mb, card_mb) in cases {
            let mut st = LauncherState {
                schema_version: ver,
                ..LauncherState::default()
            };
            st.launch.skip_to_iis = true;
            st.launch.console_override = Some("series-s".to_owned());
            st.launch.stream_budget_override = Some(stream_mb);
            st.launch.card_budget_override = Some(card_mb);

            assert!(
                migrate_legacy_state(&mut st, is_uma, vram_mb),
                "expected migration for v{ver} is_uma={is_uma} vram={vram_mb}"
            );
            assert_eq!(st.schema_version, CURRENT_SCHEMA_VERSION);
            assert_eq!(st.launch.stream_budget_override, None);
            assert_eq!(st.launch.card_budget_override, None);
            assert_eq!(st.launch.console_override.as_deref(), Some("series-s"));
            assert!(st.launch.skip_to_iis);
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn lite_rt_defaults_only_for_discrete_8gb_alchemist_and_preserves_legacy_state_json() {
        // Legacy state JSON without `liteRt` deserializes cleanly to `None` (no schema bump).
        let legacy: LaunchPrefs =
            serde_json::from_str(r#"{"skipToIis":true,"consoleOverride":"series-s"}"#).unwrap();
        assert_eq!(legacy.lite_rt, None);
        assert!(legacy.skip_to_iis);

        // Discrete 8 GB Intel Arc Alchemist (A580 / A750 / A770 8 GB) defaults to Lite RT.
        assert!(default_lite_rt_for_hardware(0x8086, 0x56a1, 8192, false));
        assert!(default_lite_rt_for_hardware(0x8086, 0x56a2, 8192, false));
        assert!(default_lite_rt_for_hardware(0x8086, 0x56a0, 9216, false));

        // A770 16 GB, B580 12 GB, B570 10 GB, Lunar Lake UMA, NVIDIA 8 GB, AMD 8 GB stay Full RT.
        assert!(!default_lite_rt_for_hardware(0x8086, 0x56a0, 16_384, false));
        assert!(!default_lite_rt_for_hardware(0x8086, 0xe20b, 12_288, false));
        assert!(!default_lite_rt_for_hardware(0x8086, 0xe20c, 10_240, false));
        assert!(!default_lite_rt_for_hardware(0x8086, 0x64a0, 128, true));
        assert!(!default_lite_rt_for_hardware(0x8086, 0x56a1, 8192, true));
        assert!(!default_lite_rt_for_hardware(0x10de, 0x2d05, 8192, false));
        assert!(!default_lite_rt_for_hardware(0x1002, 0x7480, 8192, false));

        // Explicit user overrides take precedence over hardware defaults.
        assert!(!effective_lite_rt(Some(false), 0x8086, 0x56a1, 8192, false));
        assert!(effective_lite_rt(Some(true), 0x8086, 0xe20b, 12_288, false));
        assert!(effective_lite_rt(None, 0x8086, 0x56a1, 8192, false));
        assert!(!effective_lite_rt(None, 0x8086, 0xe20b, 12_288, false));
    }

    #[test]
    fn dispatch_overlap_defaults_and_gates_to_intel_and_preserves_legacy_state_json() {
        // Legacy state JSON without `dispatchOverlap` deserializes cleanly to `None`.
        let legacy: LaunchPrefs =
            serde_json::from_str(r#"{"skipToIis":true,"consoleOverride":"series-x"}"#).unwrap();
        assert_eq!(legacy.dispatch_overlap, None);
        assert!(legacy.skip_to_iis);

        // Hardware defaults: Intel Arc = "skinning", NVIDIA/AMD/unknown = "off".
        assert_eq!(default_dispatch_overlap_for_hardware(0x8086), "skinning");
        assert_eq!(default_dispatch_overlap_for_hardware(0x10de), "off");
        assert_eq!(default_dispatch_overlap_for_hardware(0x1002), "off");
        assert_eq!(default_dispatch_overlap_for_hardware(0), "off");

        // Intel honors explicit values (case-insensitive, trimmed) and falls back on invalid/unset.
        assert_eq!(effective_dispatch_overlap(None, 0x8086), "skinning");
        assert_eq!(effective_dispatch_overlap(Some("off"), 0x8086), "off");
        assert_eq!(effective_dispatch_overlap(Some(" OFF "), 0x8086), "off");
        assert_eq!(effective_dispatch_overlap(Some("skinning"), 0x8086), "skinning");
        assert_eq!(effective_dispatch_overlap(Some(" Skinning "), 0x8086), "skinning");
        assert_eq!(effective_dispatch_overlap(Some("all"), 0x8086), "all");
        assert_eq!(effective_dispatch_overlap(Some("ALL"), 0x8086), "all");
        assert_eq!(effective_dispatch_overlap(Some("invalid"), 0x8086), "skinning");
        assert_eq!(effective_dispatch_overlap(Some(""), 0x8086), "skinning");

        // Non-Intel ALWAYS resolves to "off" even when pref is explicitly "all" or "skinning".
        for vendor_id in [0x10de_u32, 0x1002_u32, 0_u32] {
            assert_eq!(effective_dispatch_overlap(None, vendor_id), "off");
            assert_eq!(effective_dispatch_overlap(Some("off"), vendor_id), "off");
            assert_eq!(effective_dispatch_overlap(Some("skinning"), vendor_id), "off");
            assert_eq!(effective_dispatch_overlap(Some("all"), vendor_id), "off");
        }
    }
}
