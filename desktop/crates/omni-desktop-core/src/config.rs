use crate::{CoreError, CoreResult};
use rand::Rng;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, RwLock};
use uuid::Uuid;

pub const KEYCHAIN_SERVICE: &str = "ai.radiance.omni.desktop";
pub const LOCAL_EXTERNAL_KEY_ACCOUNT: &str = "local-external-apps-key";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConnectionMode {
    Local,
    Remote,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WorkloadPreset {
    Balanced,
    PeakQuality,
    LongContext,
}

impl Default for WorkloadPreset {
    fn default() -> Self {
        Self::Balanced
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ThinkingLevel {
    Off,
    Normal,
    Deep,
}

impl Default for ThinkingLevel {
    fn default() -> Self {
        Self::Normal
    }
}

impl ThinkingLevel {
    pub fn to_reasoning_effort(self) -> &'static str {
        match self {
            // Matches Radiance Omni `think_guard_effort_is_off` ("none" / "off").
            Self::Off => "none",
            Self::Normal => "medium",
            Self::Deep => "high",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RemoteServerConfig {
    pub name: String,
    pub base_url: String,
    pub keychain_account: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AppConfig {
    pub onboarding_completed: bool,
    pub connection_mode: ConnectionMode,
    pub preferred_port: u16,
    pub allow_external_apps: bool,
    pub active_model_id: Option<String>,
    pub active_model_path: Option<String>,
    pub models_dir: PathBuf,
    pub mode_profile: String,
    pub thinking_level: ThinkingLevel,
    pub workload_preset: WorkloadPreset,
    pub remote_server: Option<RemoteServerConfig>,
    pub offline_mode: bool,
    pub developer_drawer_open: bool,
}

impl Default for AppConfig {
    fn default() -> Self {
        Self {
            onboarding_completed: false,
            connection_mode: ConnectionMode::Local,
            preferred_port: 8002,
            allow_external_apps: true,
            active_model_id: None,
            active_model_path: None,
            models_dir: default_models_dir(),
            mode_profile: "auto".to_string(),
            thinking_level: ThinkingLevel::Normal,
            workload_preset: WorkloadPreset::Balanced,
            remote_server: None,
            offline_mode: false,
            developer_drawer_open: false,
        }
    }
}

pub fn default_data_dir() -> PathBuf {
    if let Ok(custom) = std::env::var("RADIANCE_DESKTOP_DATA_DIR") {
        if !custom.trim().is_empty() {
            return PathBuf::from(custom);
        }
    }
    #[cfg(target_os = "windows")]
    {
        if let Ok(appdata) = std::env::var("LOCALAPPDATA") {
            return PathBuf::from(appdata).join("RadianceOmni");
        }
    }
    #[cfg(target_os = "macos")]
    {
        if let Ok(home) = std::env::var("HOME") {
            return PathBuf::from(home)
                .join("Library")
                .join("Application Support")
                .join("RadianceOmni");
        }
    }
    if let Ok(xdg) = std::env::var("XDG_DATA_HOME") {
        if !xdg.trim().is_empty() {
            return PathBuf::from(xdg).join("radiance-omni-desktop");
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        return PathBuf::from(home)
            .join(".local")
            .join("share")
            .join("radiance-omni-desktop");
    }
    std::env::temp_dir().join("radiance-omni-desktop")
}

pub fn default_models_dir() -> PathBuf {
    default_data_dir().join("models")
}

/// Atomically writes sensitive files using a unique temp file created with `0o600` on Unix
/// *before* writing any bytes (zero world-readable TOCTOU window).
pub fn write_private_atomic(path: &Path, bytes: &[u8]) -> CoreResult<()> {
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent)?;
    let tmp = parent.join(format!(".tmp-{}.json", Uuid::new_v4()));
    let mut opts = OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let mut file = opts.open(&tmp)?;
    file.write_all(bytes)?;
    file.sync_all()?;
    drop(file);
    fs::rename(&tmp, path)?;
    Ok(())
}

impl AppConfig {
    pub fn load_or_default(path: &Path) -> CoreResult<Self> {
        if !path.exists() {
            return Ok(Self::default());
        }
        let raw = fs::read_to_string(path)?;
        let cfg: Self = serde_json::from_str(&raw)?;
        Ok(cfg)
    }

    pub fn save(&self, path: &Path) -> CoreResult<()> {
        let json = serde_json::to_string_pretty(self)?;
        write_private_atomic(path, json.as_bytes())
    }
}

/// Abstract secret storage backed by OS Keychain on Windows/macOS and a 0600-protected
/// local store on headless Linux environments.
pub trait SecretStore: Send + Sync {
    fn get_secret(&self, account: &str) -> CoreResult<Option<String>>;
    fn set_secret(&self, account: &str, value: &str) -> CoreResult<()>;
    fn delete_secret(&self, account: &str) -> CoreResult<()>;
}

/// In-memory secret store for deterministic unit testing.
#[derive(Default)]
pub struct MemorySecretStore {
    inner: RwLock<HashMap<String, String>>,
}

impl SecretStore for MemorySecretStore {
    fn get_secret(&self, account: &str) -> CoreResult<Option<String>> {
        let guard = self
            .inner
            .read()
            .map_err(|_| CoreError::Config("secret store lock poisoned".into()))?;
        Ok(guard.get(account).cloned())
    }

    fn set_secret(&self, account: &str, value: &str) -> CoreResult<()> {
        let mut guard = self
            .inner
            .write()
            .map_err(|_| CoreError::Config("secret store lock poisoned".into()))?;
        guard.insert(account.to_string(), value.to_string());
        Ok(())
    }

    fn delete_secret(&self, account: &str) -> CoreResult<()> {
        let mut guard = self
            .inner
            .write()
            .map_err(|_| CoreError::Config("secret store lock poisoned".into()))?;
        guard.remove(account);
        Ok(())
    }
}

/// OS-keychain-safe store: uses Windows Credential Manager on Windows, macOS Keychain
/// on macOS, and a strict 0600 owner-only fallback store on Linux / non-interactive hosts.
pub struct OsKeychainStore {
    fallback_path: PathBuf,
    fallback_lock: Mutex<()>,
}

impl OsKeychainStore {
    pub fn new(data_dir: &Path) -> Self {
        Self {
            fallback_path: data_dir.join("secrets.json"),
            fallback_lock: Mutex::new(()),
        }
    }

    fn read_fallback_locked(&self) -> CoreResult<HashMap<String, String>> {
        if !self.fallback_path.exists() {
            return Ok(HashMap::new());
        }
        let raw = fs::read_to_string(&self.fallback_path)?;
        Ok(serde_json::from_str(&raw)?)
    }

    fn write_fallback_locked(&self, map: &HashMap<String, String>) -> CoreResult<()> {
        let json = serde_json::to_string_pretty(map)?;
        write_private_atomic(&self.fallback_path, json.as_bytes())
    }
}

impl SecretStore for OsKeychainStore {
    fn get_secret(&self, account: &str) -> CoreResult<Option<String>> {
        #[cfg(any(target_os = "windows", target_os = "macos"))]
        {
            if let Ok(entry) = keyring::Entry::new(KEYCHAIN_SERVICE, account) {
                if let Ok(secret) = entry.get_password() {
                    return Ok(Some(secret));
                }
            }
        }
        let _guard = self
            .fallback_lock
            .lock()
            .map_err(|_| CoreError::Config("secret store lock poisoned".into()))?;
        Ok(self.read_fallback_locked()?.get(account).cloned())
    }

    fn set_secret(&self, account: &str, value: &str) -> CoreResult<()> {
        #[cfg(any(target_os = "windows", target_os = "macos"))]
        {
            if let Ok(entry) = keyring::Entry::new(KEYCHAIN_SERVICE, account) {
                if entry.set_password(value).is_ok() {
                    return Ok(());
                }
            }
        }
        let _guard = self
            .fallback_lock
            .lock()
            .map_err(|_| CoreError::Config("secret store lock poisoned".into()))?;
        let mut map = self.read_fallback_locked()?;
        map.insert(account.to_string(), value.to_string());
        self.write_fallback_locked(&map)
    }

    fn delete_secret(&self, account: &str) -> CoreResult<()> {
        #[cfg(any(target_os = "windows", target_os = "macos"))]
        {
            if let Ok(entry) = keyring::Entry::new(KEYCHAIN_SERVICE, account) {
                let _ = entry.delete_credential();
            }
        }
        let _guard = self
            .fallback_lock
            .lock()
            .map_err(|_| CoreError::Config("secret store lock poisoned".into()))?;
        let mut map = self.read_fallback_locked()?;
        map.remove(account);
        self.write_fallback_locked(&map)
    }
}

/// Auto-generates and persists a local key behind the scenes strictly for external
/// IDE configs (Cursor, Cline, OpenCode, Pi, Claude Code) that reject empty API keys.
/// Loopback chat itself never asks the user for a key.
pub fn ensure_local_external_key(store: &dyn SecretStore) -> CoreResult<String> {
    if let Some(existing) = store.get_secret(LOCAL_EXTERNAL_KEY_ACCOUNT)? {
        if !existing.trim().is_empty() {
            return Ok(existing);
        }
    }
    let mut bytes = [0u8; 16];
    rand::thread_rng().fill(&mut bytes);
    let generated = format!("omni-local-{}", hex::encode(bytes));
    store.set_secret(LOCAL_EXTERNAL_KEY_ACCOUNT, &generated)?;
    Ok(generated)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn config_roundtrip_and_defaults() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("config.json");
        let mut cfg = AppConfig::load_or_default(&path).unwrap();
        assert_eq!(cfg.preferred_port, 8002);
        assert_eq!(cfg.mode_profile, "auto");
        assert!(!cfg.developer_drawer_open);
        assert_eq!(ThinkingLevel::Off.to_reasoning_effort(), "none");

        cfg.onboarding_completed = true;
        cfg.active_model_id = Some("muse-glimmer-1.5-30b".to_string());
        cfg.save(&path).unwrap();

        let loaded = AppConfig::load_or_default(&path).unwrap();
        assert!(loaded.onboarding_completed);
        assert_eq!(
            loaded.active_model_id.as_deref(),
            Some("muse-glimmer-1.5-30b")
        );
    }

    #[test]
    fn auto_local_key_is_stable_once_created() {
        let store = MemorySecretStore::default();
        let k1 = ensure_local_external_key(&store).unwrap();
        let k2 = ensure_local_external_key(&store).unwrap();
        assert_eq!(k1, k2);
        assert!(k1.starts_with("omni-local-"));
        assert!(k1.len() >= 32);
    }
}
