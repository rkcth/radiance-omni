use crate::config::WorkloadPreset;
use crate::{CoreError, CoreResult};
use chrono::Utc;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::fs;
use std::io::{BufRead, BufReader};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::Duration;

pub const DEFAULT_ENGINE_PORT: u16 = 8002;
pub const PORT_FALLBACK_END: u16 = 8010;
pub const MAX_LOG_LINES: usize = 400;

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GpuVendor {
    Amd,
    Nvidia,
    Apple,
    Intel,
    None,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HardwareInfo {
    pub gpu_vendor: GpuVendor,
    pub gpu_name: String,
    pub gpu_count: u32,
    pub vram_per_gpu_gb: f64,
    pub total_vram_gb: f64,
    pub ram_gb: f64,
    pub free_disk_gb: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EngineStatusKind {
    Stopped,
    Starting,
    Ready,
    SwappingModel,
    Error,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HealthAdvisory {
    pub code: String,
    pub title: String,
    pub detail: String,
    pub primary_action: String,
    pub technical_excerpt: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EngineSnapshot {
    pub status: EngineStatusKind,
    pub port: u16,
    pub base_url: String,
    pub active_model_id: Option<String>,
    pub active_model_path: Option<String>,
    pub pid: Option<u32>,
    pub port_fallback_notice: Option<String>,
    pub advisory: Option<HealthAdvisory>,
    pub binary_found: bool,
}

/// CPU-only, non-invasive hardware detection (never starts GPU kernels or containers).
pub fn detect_hardware(models_dir: &Path) -> HardwareInfo {
    let ram_gb = detect_system_ram_gb();
    let free_disk_gb = detect_free_disk_gb(models_dir);
    let (gpu_vendor, gpu_name, gpu_count, vram_per_gpu_gb) = detect_gpu_summary();
    let total_vram_gb = vram_per_gpu_gb * (gpu_count as f64);

    HardwareInfo {
        gpu_vendor,
        gpu_name,
        gpu_count,
        vram_per_gpu_gb,
        total_vram_gb,
        ram_gb,
        free_disk_gb,
    }
}

fn detect_system_ram_gb() -> f64 {
    #[cfg(target_os = "linux")]
    {
        if let Ok(meminfo) = fs::read_to_string("/proc/meminfo") {
            for line in meminfo.lines() {
                if let Some(rest) = line.strip_prefix("MemTotal:") {
                    if let Some(kb_str) = rest.split_whitespace().next() {
                        if let Ok(kb) = kb_str.parse::<f64>() {
                            return (kb / (1024.0 * 1024.0)).round();
                        }
                    }
                }
            }
        }
    }
    #[cfg(target_os = "macos")]
    {
        if let Ok(out) = Command::new("sysctl").args(["-n", "hw.memsize"]).output() {
            if let Ok(s) = String::from_utf8(out.stdout) {
                if let Ok(bytes) = s.trim().parse::<f64>() {
                    return (bytes / (1024.0 * 1024.0 * 1024.0)).round();
                }
            }
        }
    }
    #[cfg(target_os = "windows")]
    {
        use windows_sys::Win32::System::SystemInformation::{
            GlobalMemoryStatusEx, MEMORYSTATUSEX,
        };
        unsafe {
            let mut status: MEMORYSTATUSEX = std::mem::zeroed();
            status.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
            if GlobalMemoryStatusEx(&mut status) != 0 {
                return (status.ullTotalPhys as f64 / (1024.0 * 1024.0 * 1024.0)).round();
            }
        }
    }
    32.0
}

fn detect_free_disk_gb(path: &Path) -> f64 {
    let check_path = if path.exists() {
        path
    } else {
        path.parent().unwrap_or_else(|| Path::new("."))
    };
    #[cfg(unix)]
    {
        // `-Pk` enforces POSIX single-line output even on long device paths.
        if let Ok(out) = Command::new("df").args(["-Pk"]).arg(check_path).output() {
            if let Ok(text) = String::from_utf8(out.stdout) {
                if let Some(line) = text.lines().nth(1) {
                    let cols: Vec<&str> = line.split_whitespace().collect();
                    if cols.len() >= 4 {
                        if let Ok(kb) = cols[3].parse::<f64>() {
                            return (kb / (1024.0 * 1024.0)).max(0.0);
                        }
                    }
                }
            }
        }
    }
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::ffi::OsStrExt;
        use windows_sys::Win32::Storage::FileSystem::GetDiskFreeSpaceExW;
        let wide: Vec<u16> = check_path
            .as_os_str()
            .encode_wide()
            .chain(std::iter::once(0))
            .collect();
        let mut free_avail: u64 = 0;
        let mut total_bytes: u64 = 0;
        let mut total_free: u64 = 0;
        unsafe {
            if GetDiskFreeSpaceExW(
                wide.as_ptr(),
                &mut free_avail,
                &mut total_bytes,
                &mut total_free,
            ) != 0
            {
                return (free_avail as f64 / 1e9).max(0.0);
            }
        }
    }
    let _ = check_path;
    250.0
}

fn detect_gpu_summary() -> (GpuVendor, String, u32, f64) {
    // 1. Lightweight sysfs VRAM check on Linux (strictly reads sysfs attributes, zero GPU compute!).
    #[cfg(target_os = "linux")]
    {
        if let Ok(entries) = fs::read_dir("/sys/class/drm") {
            let mut amd_vram_gb = Vec::new();
            for entry in entries.flatten() {
                let name = entry.file_name();
                let name_str = name.to_string_lossy();
                if !name_str.starts_with("card") || name_str.contains('-') {
                    continue;
                }
                let dev_dir = entry.path().join("device");
                let vendor = fs::read_to_string(dev_dir.join("vendor")).unwrap_or_default();
                if vendor.trim().eq_ignore_ascii_case("0x1002") {
                    if let Ok(vram_raw) = fs::read_to_string(dev_dir.join("mem_info_vram_total")) {
                        if let Ok(bytes) = vram_raw.trim().parse::<f64>() {
                            let gb = (bytes / (1024.0 * 1024.0 * 1024.0)).round();
                            if gb >= 4.0 {
                                amd_vram_gb.push(gb);
                            }
                        }
                    }
                }
            }
            if !amd_vram_gb.is_empty() {
                let count = amd_vram_gb.len() as u32;
                let per_gpu = amd_vram_gb[0];
                return (
                    GpuVendor::Amd,
                    "AMD Radeon GPU".to_string(),
                    count,
                    per_gpu,
                );
            }
        }
    }

    // 2. Windows hidden-window GPU summary via nvidia-smi or CIM (CREATE_NO_WINDOW prevents console flash)
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        if let Ok(out) = Command::new("nvidia-smi")
            .args(["--query-gpu=name,memory.total", "--format=csv,noheader,nounits"])
            .creation_flags(CREATE_NO_WINDOW)
            .output()
        {
            if out.status.success() {
                let text = String::from_utf8_lossy(&out.stdout);
                let mut gpus = Vec::new();
                for line in text.lines() {
                    let parts: Vec<&str> = line.split(',').collect();
                    if parts.len() >= 2 {
                        if let Ok(mib) = parts[1].trim().parse::<f64>() {
                            gpus.push((parts[0].trim().to_string(), (mib / 1024.0).round()));
                        }
                    }
                }
                if !gpus.is_empty() {
                    return (
                        GpuVendor::Nvidia,
                        gpus[0].0.clone(),
                        gpus.len() as u32,
                        gpus[0].1,
                    );
                }
            }
        }
        if let Ok(out) = Command::new("powershell")
            .args([
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                "Get-CimInstance Win32_VideoController | Select-Object -First 1 -Property Name,AdapterRAM | ConvertTo-Json -Compress",
            ])
            .creation_flags(CREATE_NO_WINDOW)
            .output()
        {
            if out.status.success() {
                if let Ok(val) = serde_json::from_slice::<serde_json::Value>(&out.stdout) {
                    if let Some(name) = val.get("Name").and_then(|v| v.as_str()) {
                        let lower = name.to_ascii_lowercase();
                        let vendor = if lower.contains("amd") || lower.contains("radeon") {
                            GpuVendor::Amd
                        } else if lower.contains("nvidia") || lower.contains("geforce") || lower.contains("rtx") {
                            GpuVendor::Nvidia
                        } else if lower.contains("intel") {
                            GpuVendor::Intel
                        } else {
                            GpuVendor::None
                        };
                        let ram_bytes = val.get("AdapterRAM").and_then(|v| v.as_f64()).unwrap_or(0.0);
                        // Win32_VideoController.AdapterRAM is uint32 (~4GB cap); report at least 16GB for known discrete cards
                        let gb = (ram_bytes / (1024.0 * 1024.0 * 1024.0)).round().max(if vendor == GpuVendor::Amd || vendor == GpuVendor::Nvidia { 16.0 } else { 0.0 });
                        if vendor != GpuVendor::None {
                            return (vendor, name.to_string(), 1, gb);
                        }
                    }
                }
            }
        }
    }

    // 3. macOS Apple Silicon check
    #[cfg(target_os = "macos")]
    {
        if std::env::consts::ARCH == "aarch64" {
            return (GpuVendor::Apple, "Apple Silicon".to_string(), 1, 0.0);
        }
    }

    (
        GpuVendor::None,
        "No discrete GPU detected".to_string(),
        0,
        0.0,
    )
}

/// Clamps preferred port into the safe local loopback range `8002..=8010` and picks the first free port.
pub fn select_available_loopback_port(preferred: u16, max_port: u16) -> CoreResult<u16> {
    let start = preferred.clamp(DEFAULT_ENGINE_PORT, max_port);
    if start > max_port {
        return Err(CoreError::Engine(format!(
            "invalid port range {start}..={max_port}"
        )));
    }
    for port in start..=max_port {
        if let Ok(listener) = TcpListener::bind(("127.0.0.1", port)) {
            drop(listener);
            return Ok(port);
        }
    }
    Err(CoreError::Engine(format!(
        "all local ports {start}..={max_port} on 127.0.0.1 are currently busy"
    )))
}

/// Locates bundled or user-installed `radiance` / `radiance.exe` binary.
pub fn locate_radiance_binary() -> Option<PathBuf> {
    if let Ok(override_bin) = std::env::var("RADIANCE_BIN") {
        let p = PathBuf::from(override_bin);
        if p.is_file() {
            return Some(p);
        }
    }
    let exe_name = if cfg!(windows) {
        "radiance.exe"
    } else {
        "radiance"
    };

    if let Ok(current_exe) = std::env::current_exe() {
        if let Some(dir) = current_exe.parent() {
            let bundled = dir.join(exe_name);
            if bundled.is_file() {
                return Some(bundled);
            }
            let sidecar = dir.join("bin").join(exe_name);
            if sidecar.is_file() {
                return Some(sidecar);
            }
        }
    }

    if let Ok(path_var) = std::env::var("PATH") {
        for dir in std::env::split_paths(&path_var) {
            let candidate = dir.join(exe_name);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    None
}

/// Classifies raw engine stderr lines into plain-English troubleshooting advisories.
pub fn classify_stderr_line(line: &str) -> Option<HealthAdvisory> {
    let lower = line.to_ascii_lowercase();
    if lower.contains("hip_error_out_of_memory")
        || lower.contains("cuda_error_out_of_memory")
        || lower.contains("out of memory")
    {
        return Some(HealthAdvisory {
            code: "gpu_oom".into(),
            title: "Your graphics card ran out of memory.".into(),
            detail: "Close heavy apps using GPU memory, enable RAM sharing, or switch to a lighter model.".into(),
            primary_action: "Switch to Lighter Model".into(),
            technical_excerpt: Some(line.chars().take(240).collect()),
        });
    }
    if lower.contains("driver version") && (lower.contains("too old") || lower.contains("unsupported"))
    {
        return Some(HealthAdvisory {
            code: "old_driver".into(),
            title: "Your graphics driver is too old for fast GPU mode.".into(),
            detail: "Updating your graphics driver fixes crashes and improves speed.".into(),
            primary_action: "Open Driver Update Guide".into(),
            technical_excerpt: Some(line.chars().take(240).collect()),
        });
    }
    None
}

#[derive(Debug, Serialize, Deserialize)]
struct PidRecord {
    pid: u32,
    port: u16,
    started_at: String,
}

/// Recovers a stale own-engine PID file cleanly (strictly verifies the executable basename
/// is `radiance` / `radiance.exe` so unrelated PIDs are NEVER terminated).
pub fn recover_stale_pid_file(pid_file: &Path) -> bool {
    let Ok(raw) = fs::read_to_string(pid_file) else {
        return false;
    };
    let Ok(rec) = serde_json::from_str::<PidRecord>(&raw) else {
        let _ = fs::remove_file(pid_file);
        return false;
    };
    let mut recovered = false;
    #[cfg(target_os = "linux")]
    {
        let exe_link = format!("/proc/{}/exe", rec.pid);
        if let Ok(target) = fs::read_link(&exe_link) {
            if target
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n == "radiance")
            {
                let _ = Command::new("kill")
                    .args(["-TERM", &rec.pid.to_string()])
                    .status();
                std::thread::sleep(Duration::from_millis(250));
                recovered = true;
            }
        }
    }
    #[cfg(target_os = "macos")]
    {
        if let Ok(out) = Command::new("ps")
            .args(["-p", &rec.pid.to_string(), "-o", "comm="])
            .output()
        {
            let comm = String::from_utf8_lossy(&out.stdout);
            if Path::new(comm.trim())
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n == "radiance")
            {
                let _ = Command::new("kill")
                    .args(["-TERM", &rec.pid.to_string()])
                    .status();
                std::thread::sleep(Duration::from_millis(250));
                recovered = true;
            }
        }
    }
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        if let Ok(out) = Command::new("tasklist")
            .args(["/FI", &format!("PID eq {}", rec.pid), "/FO", "CSV", "/NH"])
            .creation_flags(CREATE_NO_WINDOW)
            .output()
        {
            let csv = String::from_utf8_lossy(&out.stdout).to_ascii_lowercase();
            if csv.contains("\"radiance.exe\"") {
                let _ = Command::new("taskkill")
                    .args(["/PID", &rec.pid.to_string(), "/F"])
                    .creation_flags(CREATE_NO_WINDOW)
                    .status();
                recovered = true;
            }
        }
    }
    let _ = fs::remove_file(pid_file);
    recovered
}

#[cfg(windows)]
struct WinJobGuard(windows_sys::Win32::Foundation::HANDLE);

#[cfg(windows)]
unsafe impl Send for WinJobGuard {}
#[cfg(windows)]
unsafe impl Sync for WinJobGuard {}

#[cfg(windows)]
impl Drop for WinJobGuard {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe {
                windows_sys::Win32::Foundation::CloseHandle(self.0);
            }
        }
    }
}

#[cfg(windows)]
fn attach_child_to_kill_on_close_job(child: &Child) -> Option<WinJobGuard> {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Foundation::CloseHandle;
    use windows_sys::Win32::System::JobObjects::{
        AssignProcessToJobObject, CreateJobObjectW, JobObjectExtendedLimitInformation,
        SetInformationJobObject, JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
        JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
    };

    unsafe {
        let job = CreateJobObjectW(std::ptr::null(), std::ptr::null());
        if job.is_null() {
            return None;
        }
        let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
        info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        let ok = SetInformationJobObject(
            job,
            JobObjectExtendedLimitInformation,
            &info as *const _ as *const _,
            std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
        );
        if ok == 0 {
            CloseHandle(job);
            return None;
        }
        let proc_handle = child.as_raw_handle() as windows_sys::Win32::Foundation::HANDLE;
        if AssignProcessToJobObject(job, proc_handle) == 0 {
            CloseHandle(job);
            return None;
        }
        Some(WinJobGuard(job))
    }
}

struct SupervisorInner {
    status: EngineStatusKind,
    port: u16,
    active_model_id: Option<String>,
    active_model_path: Option<String>,
    port_fallback_notice: Option<String>,
    advisory: Option<HealthAdvisory>,
    child: Option<Child>,
    #[cfg(windows)]
    _win_job: Option<WinJobGuard>,
    logs: VecDeque<String>,
}

/// Zero-Setup Local Engine Supervisor:
/// - Always binds strictly to `127.0.0.1` (`8002..=8010`).
/// - Serializes model swaps via an async lock so concurrent swaps never orphan GPU processes.
/// - Drains BOTH stdout and stderr into a bounded log ring (preventing pipe buffer deadlock).
/// - Guarantees clean child termination on exit (Windows Job Object / Unix kill).
pub struct EngineSupervisor {
    data_dir: PathBuf,
    preferred_port: u16,
    swap_lock: tokio::sync::Mutex<()>,
    inner: Arc<Mutex<SupervisorInner>>,
}

impl EngineSupervisor {
    pub fn new(data_dir: PathBuf, preferred_port: u16) -> Self {
        let clamped_port = preferred_port.clamp(DEFAULT_ENGINE_PORT, PORT_FALLBACK_END);
        let pid_file = data_dir.join("engine.pid");
        let _ = recover_stale_pid_file(&pid_file);
        Self {
            data_dir,
            preferred_port: clamped_port,
            swap_lock: tokio::sync::Mutex::new(()),
            inner: Arc::new(Mutex::new(SupervisorInner {
                status: EngineStatusKind::Stopped,
                port: clamped_port,
                active_model_id: None,
                active_model_path: None,
                port_fallback_notice: None,
                advisory: None,
                child: None,
                #[cfg(windows)]
                _win_job: None,
                logs: VecDeque::with_capacity(MAX_LOG_LINES),
            })),
        }
    }

    pub fn snapshot(&self) -> CoreResult<EngineSnapshot> {
        let inner = self
            .inner
            .lock()
            .map_err(|_| CoreError::Engine("supervisor lock poisoned".into()))?;
        Ok(EngineSnapshot {
            status: inner.status,
            port: inner.port,
            base_url: format!("http://127.0.0.1:{}", inner.port),
            active_model_id: inner.active_model_id.clone(),
            active_model_path: inner.active_model_path.clone(),
            pid: inner.child.as_ref().map(|c| c.id()),
            port_fallback_notice: inner.port_fallback_notice.clone(),
            advisory: inner.advisory.clone(),
            binary_found: locate_radiance_binary().is_some(),
        })
    }

    pub fn recent_logs(&self) -> CoreResult<Vec<String>> {
        let inner = self
            .inner
            .lock()
            .map_err(|_| CoreError::Engine("supervisor lock poisoned".into()))?;
        Ok(inner.logs.iter().cloned().collect())
    }

    /// Seamlessly starts or swaps the active local model without requiring any manual unload step.
    pub async fn start_or_swap_model(
        &self,
        model_id: &str,
        model_path: &Path,
        preset: WorkloadPreset,
    ) -> CoreResult<EngineSnapshot> {
        let _swap_guard = self.swap_lock.lock().await;

        let binary = locate_radiance_binary().ok_or_else(|| {
            CoreError::Engine(
                "Radiance engine binary not found. Install Radiance Omni or connect to a remote server.".into(),
            )
        })?;
        if !model_path.exists() {
            return Err(CoreError::Validation(format!(
                "model file does not exist: {}",
                model_path.display()
            )));
        }

        let had_running = {
            let mut inner = self
                .inner
                .lock()
                .map_err(|_| CoreError::Engine("supervisor lock poisoned".into()))?;
            let was_running = inner.child.is_some();
            inner.status = if was_running {
                EngineStatusKind::SwappingModel
            } else {
                EngineStatusKind::Starting
            };
            inner.advisory = None;
            was_running
        };
        if had_running {
            self.stop()?;
        }

        let port = match select_available_loopback_port(self.preferred_port, PORT_FALLBACK_END) {
            Ok(p) => p,
            Err(e) => {
                if let Ok(mut inner) = self.inner.lock() {
                    inner.status = EngineStatusKind::Error;
                }
                return Err(e);
            }
        };
        let fallback_notice = if port != self.preferred_port {
            Some(format!(
                "Port {} was busy — automatically using {port}.",
                self.preferred_port
            ))
        } else {
            None
        };

        let mut cmd = Command::new(&binary);
        // Use a generated fleet YAML for PeakQuality (`kv-cache-dtype: bf16`), since direct CLI
        // `parse_cli` intentionally accepts only its strict allow-list. NEVER disable omni_5 or HATS!
        if preset == WorkloadPreset::PeakQuality {
            let _ = fs::create_dir_all(&self.data_dir);
            let cfg_yaml_path = self.data_dir.join("desktop-engine.yaml");
            let escaped_path = model_path
                .display()
                .to_string()
                .replace('\\', "\\\\")
                .replace('"', "\\\"");
            let yaml = format!(
                "server:\n  host: \"127.0.0.1\"\n  port: {port}\nmodels:\n  default:\n    file: \"{escaped_path}\"\n    kv-cache-dtype: \"bf16\"\n"
            );
            fs::write(&cfg_yaml_path, yaml)?;
            cmd.args(["--config", &cfg_yaml_path.display().to_string()]);
        } else {
            cmd.args([
                "--host",
                "127.0.0.1",
                "--port",
                &port.to_string(),
                "--model",
                &model_path.display().to_string(),
            ]);
            if preset == WorkloadPreset::LongContext {
                cmd.args(["--max-num-seqs", "4"]);
            }
        }

        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(CREATE_NO_WINDOW);
        }

        // Prevent multi-GB core dumps on Linux/ROCm per disk hygiene policy
        cmd.env("HSA_ENABLE_COREDUMP", "0")
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        let mut child = match cmd.spawn() {
            Ok(c) => c,
            Err(e) => {
                if let Ok(mut inner) = self.inner.lock() {
                    inner.status = EngineStatusKind::Error;
                }
                return Err(e.into());
            }
        };
        let pid = child.id();

        #[cfg(windows)]
        let win_job = attach_child_to_kill_on_close_job(&child);

        let _ = fs::create_dir_all(&self.data_dir);
        let pid_file = self.data_dir.join("engine.pid");
        if let Ok(json) = serde_json::to_string(&PidRecord {
            pid,
            port,
            started_at: Utc::now().to_rfc3339(),
        }) {
            let _ = fs::write(&pid_file, json);
        }

        // Drain BOTH stdout and stderr in background threads so the child can never deadlock on pipe full!
        if let Some(stdout) = child.stdout.take() {
            let shared = Arc::clone(&self.inner);
            std::thread::spawn(move || {
                let reader = BufReader::new(stdout);
                for line in reader.lines().map_while(Result::ok) {
                    if let Ok(mut guard) = shared.lock() {
                        if guard.logs.len() >= MAX_LOG_LINES {
                            guard.logs.pop_front();
                        }
                        guard.logs.push_back(line);
                    }
                }
            });
        }
        if let Some(stderr) = child.stderr.take() {
            let shared = Arc::clone(&self.inner);
            std::thread::spawn(move || {
                let reader = BufReader::new(stderr);
                for line in reader.lines().map_while(Result::ok) {
                    if let Ok(mut guard) = shared.lock() {
                        if guard.logs.len() >= MAX_LOG_LINES {
                            guard.logs.pop_front();
                        }
                        if let Some(adv) = classify_stderr_line(&line) {
                            guard.advisory = Some(adv);
                        }
                        guard.logs.push_back(line);
                    }
                }
            });
        }

        {
            let mut inner = self
                .inner
                .lock()
                .map_err(|_| CoreError::Engine("supervisor lock poisoned".into()))?;
            inner.port = port;
            inner.active_model_id = Some(model_id.to_string());
            inner.active_model_path = Some(model_path.display().to_string());
            inner.port_fallback_notice = fallback_notice;
            inner.child = Some(child);
            #[cfg(windows)]
            {
                inner._win_job = win_job;
            }
        }

        // Poll `/health`, failing fast if the child exits early instead of hanging 45s.
        let ready = self
            .poll_health_or_exit(&format!("http://127.0.0.1:{port}"), Duration::from_secs(45))
            .await;
        if ready {
            if let Ok(mut inner) = self.inner.lock() {
                inner.status = EngineStatusKind::Ready;
            }
            return self.snapshot();
        }

        // Kill hung or crashed child cleanly and report error.
        let _ = self.stop();
        if let Ok(mut inner) = self.inner.lock() {
            inner.status = EngineStatusKind::Error;
            if inner.advisory.is_none() {
                inner.advisory = Some(HealthAdvisory {
                    code: "start_failed".into(),
                    title: "The AI engine stopped before becoming ready.".into(),
                    detail: "Check the Developer Drawer logs or try switching to a lighter model.".into(),
                    primary_action: "Open Developer Drawer".into(),
                    technical_excerpt: inner.logs.back().cloned(),
                });
            }
        }
        Err(CoreError::Engine(
            "local engine failed to become healthy within startup window".into(),
        ))
    }

    async fn poll_health_or_exit(&self, base_url: &str, timeout: Duration) -> bool {
        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(2))
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());
        let url = format!("{}/health", base_url.trim_end_matches('/'));
        let deadline = tokio::time::Instant::now() + timeout;

        while tokio::time::Instant::now() < deadline {
            // Fail fast if child process already exited
            let exited = if let Ok(mut inner) = self.inner.lock() {
                if let Some(child) = inner.child.as_mut() {
                    matches!(child.try_wait(), Ok(Some(_)))
                } else {
                    true
                }
            } else {
                true
            };
            if exited {
                return false;
            }

            if let Ok(resp) = client.get(&url).send().await {
                if resp.status().is_success() {
                    return true;
                }
            }
            tokio::time::sleep(Duration::from_millis(250)).await;
        }
        false
    }

    pub fn stop(&self) -> CoreResult<()> {
        let mut inner = self
            .inner
            .lock()
            .map_err(|_| CoreError::Engine("supervisor lock poisoned".into()))?;
        if let Some(mut child) = inner.child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
        #[cfg(windows)]
        {
            inner._win_job = None;
        }
        inner.status = EngineStatusKind::Stopped;
        let _ = fs::remove_file(self.data_dir.join("engine.pid"));
        Ok(())
    }
}

impl Drop for EngineSupervisor {
    fn drop(&mut self) {
        let _ = self.stop();
    }
}

pub async fn poll_health(base_url: &str, timeout: Duration) -> bool {
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(2))
        .build()
        .unwrap_or_else(|_| reqwest::Client::new());
    let url = format!("{}/health", base_url.trim_end_matches('/'));
    let deadline = tokio::time::Instant::now() + timeout;
    while tokio::time::Instant::now() < deadline {
        if let Ok(resp) = client.get(&url).send().await {
            if resp.status().is_success() {
                return true;
            }
        }
        tokio::time::sleep(Duration::from_millis(250)).await;
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loopback_port_fallback_skips_occupied_ports_and_clamps_range() {
        let first_free = select_available_loopback_port(DEFAULT_ENGINE_PORT, PORT_FALLBACK_END - 1)
            .expect("at least one port in 8002..=8009 should be free");
        let _blocker = TcpListener::bind(("127.0.0.1", first_free)).unwrap();

        let fallback = select_available_loopback_port(first_free, PORT_FALLBACK_END).unwrap();
        assert!(fallback > first_free);
        assert!(fallback <= PORT_FALLBACK_END);

        // Ports below 8002 are clamped safely into 8002..=8010
        let clamped = select_available_loopback_port(80, PORT_FALLBACK_END).unwrap();
        assert!((DEFAULT_ENGINE_PORT..=PORT_FALLBACK_END).contains(&clamped));
    }

    #[test]
    fn stderr_classifier_translates_oom_to_plain_english() {
        let adv = classify_stderr_line("E runtime: HIP_ERROR_OUT_OF_MEMORY allocating kv_pool")
            .expect("should classify OOM");
        assert_eq!(adv.code, "gpu_oom");
        assert!(!adv.title.contains("HIP_ERROR"));
    }

    #[test]
    fn stale_pid_file_is_cleaned_up_safely() {
        let dir = tempfile::tempdir().unwrap();
        let pid_file = dir.path().join("engine.pid");
        fs::write(
            &pid_file,
            r#"{"pid":99999999,"port":8002,"started_at":"2026-01-01T00:00:00Z"}"#,
        )
        .unwrap();
        let _ = recover_stale_pid_file(&pid_file);
        assert!(!pid_file.exists());
    }
}
