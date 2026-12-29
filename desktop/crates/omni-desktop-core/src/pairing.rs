use crate::config::SecretStore;
use crate::{CoreError, CoreResult};
use chrono::{DateTime, Duration, Utc};
use rand::Rng;
use serde::{Deserialize, Serialize};
use std::net::{IpAddr, Ipv4Addr};
use std::sync::Mutex;

pub const PAIRING_TTL_SECONDS: i64 = 300;
pub const PAIRING_MAX_ATTEMPTS: u32 = 5;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PairingSessionInfo {
    pub display_code: String,
    pub expires_at: DateTime<Utc>,
    pub attempts_remaining: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PairingExchangeResult {
    pub server_url: String,
    pub keychain_account: Option<String>,
    pub device_name: String,
    pub paired_at: DateTime<Utc>,
}

struct ActivePairing {
    code_digits: String,
    issued_token: String,
    expires_at: DateTime<Utc>,
    failed_attempts: u32,
    consumed: bool,
}

/// Manages 1-time 6-digit pairing codes (5-minute TTL, constant-time compare,
/// attempt lockout) so LAN/Tailscale clients never copy-paste 48-char tokens.
pub struct PairingManager {
    active: Mutex<Option<ActivePairing>>,
}

impl Default for PairingManager {
    fn default() -> Self {
        Self::new()
    }
}

impl PairingManager {
    pub fn new() -> Self {
        Self {
            active: Mutex::new(None),
        }
    }

    pub fn start_pairing(&self, now: DateTime<Utc>) -> CoreResult<PairingSessionInfo> {
        let mut rng = rand::thread_rng();
        let code_num: u32 = rng.gen_range(0..1_000_000);
        let code_digits = format!("{code_num:06}");
        let mut token_bytes = [0u8; 24];
        rng.fill(&mut token_bytes);
        let issued_token = format!("omni-pair-{}", hex::encode(token_bytes));
        let expires_at = now + Duration::seconds(PAIRING_TTL_SECONDS);

        let info = PairingSessionInfo {
            display_code: format!("{} {}", &code_digits[..3], &code_digits[3..]),
            expires_at,
            attempts_remaining: PAIRING_MAX_ATTEMPTS,
        };

        let mut guard = self
            .active
            .lock()
            .map_err(|_| CoreError::Pairing("pairing lock poisoned".into()))?;
        *guard = Some(ActivePairing {
            code_digits,
            issued_token,
            expires_at,
            failed_attempts: 0,
            consumed: false,
        });
        Ok(info)
    }

    /// Validates a 6-digit code (accepts spaces or hyphens like "482 917" or "482-917").
    /// Consumes the pairing session on success and returns the exchanged bearer token.
    pub fn exchange_code(&self, submitted: &str, now: DateTime<Utc>) -> CoreResult<String> {
        let normalized = normalize_pairing_code(submitted)?;
        let mut guard = self
            .active
            .lock()
            .map_err(|_| CoreError::Pairing("pairing lock poisoned".into()))?;
        let session = guard.as_mut().ok_or_else(|| {
            CoreError::Pairing("no active pairing code; generate a new 6-digit code first".into())
        })?;

        if session.consumed {
            return Err(CoreError::Pairing(
                "this 6-digit pairing code has already been used".into(),
            ));
        }
        if now > session.expires_at {
            return Err(CoreError::Pairing(
                "this 6-digit pairing code expired; generate a fresh code".into(),
            ));
        }
        if session.failed_attempts >= PAIRING_MAX_ATTEMPTS {
            return Err(CoreError::Pairing(
                "too many incorrect pairing attempts; generate a new code".into(),
            ));
        }

        if constant_time_eq(session.code_digits.as_bytes(), normalized.as_bytes()) {
            session.consumed = true;
            Ok(session.issued_token.clone())
        } else {
            session.failed_attempts += 1;
            let remaining = PAIRING_MAX_ATTEMPTS.saturating_sub(session.failed_attempts);
            Err(CoreError::Pairing(format!(
                "incorrect pairing code ({remaining} attempts remaining)"
            )))
        }
    }

    /// Stores an optional exchanged remote server bearer key into the OS-keychain-safe store
    /// and returns a non-secret summary safe to persist in `config.json`.
    pub fn save_paired_remote(
        store: &dyn SecretStore,
        raw_server_url: &str,
        device_name: &str,
        bearer_token: Option<&str>,
        now: DateTime<Utc>,
    ) -> CoreResult<PairingExchangeResult> {
        let server_url = normalize_server_url(raw_server_url)?;
        let token_opt = bearer_token
            .map(str::trim)
            .filter(|t| !t.is_empty());

        if token_opt.is_some() {
            validate_transport_for_bearer_token(&server_url)?;
        }

        let keychain_account = if let Some(tok) = token_opt {
            let account = format!("remote-server::{server_url}");
            store.set_secret(&account, tok)?;
            Some(account)
        } else {
            None
        };

        Ok(PairingExchangeResult {
            server_url,
            keychain_account,
            device_name: if device_name.trim().is_empty() {
                "Home GPU Server".to_string()
            } else {
                device_name.trim().to_string()
            },
            paired_at: now,
        })
    }
}

/// Normalizes a user-typed 6-digit code ("482 917", "482-917", "482917") to 6 ASCII digits.
pub fn normalize_pairing_code(raw: &str) -> CoreResult<String> {
    let digits: String = raw
        .chars()
        .filter(|c| !c.is_whitespace() && *c != '-')
        .collect();
    if digits.len() != 6 || !digits.chars().all(|c| c.is_ascii_digit()) {
        return Err(CoreError::Pairing(
            "pairing code must be exactly 6 digits (e.g. 482 917)".into(),
        ));
    }
    Ok(digits)
}

/// Normalizes user-entered server addresses like `home-rig:8002`, `100.64.0.12:8002/v1/`,
/// or `https://ai.local/` into a clean base URL without credentials, query, fragment, or `/v1`.
pub fn normalize_server_url(raw: &str) -> CoreResult<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(CoreError::Validation("server address cannot be empty".into()));
    }
    let with_scheme = if trimmed.contains("://") {
        trimmed.to_string()
    } else {
        format!("http://{trimmed}")
    };
    let parsed = reqwest::Url::parse(&with_scheme)
        .map_err(|e| CoreError::Validation(format!("invalid server URL: {e}")))?;
    match parsed.scheme() {
        "http" | "https" => {}
        other => {
            return Err(CoreError::Validation(format!(
                "unsupported URL scheme '{other}'; use http:// or https://"
            )))
        }
    }
    if parsed.host_str().is_none() {
        return Err(CoreError::Validation("server URL must include a host".into()));
    }
    if !parsed.username().is_empty() || parsed.password().is_some() {
        return Err(CoreError::Validation(
            "embedded URL credentials are not allowed; use pairing or keychain auth".into(),
        ));
    }
    if parsed.query().is_some() || parsed.fragment().is_some() {
        return Err(CoreError::Validation(
            "server URL must not include query parameters or fragments".into(),
        ));
    }
    let mut normalized = parsed.to_string();
    while normalized.ends_with('/') {
        normalized.pop();
    }
    if let Some(stripped) = normalized.strip_suffix("/v1") {
        normalized = stripped.to_string();
    }
    Ok(normalized)
}

/// Refuses sending bearer tokens over cleartext `http://` to public internet IP addresses.
/// Allows `https://` anywhere, and allows `http://` on loopback, RFC1918 LAN, Tailscale
/// (`100.64.0.0/10`), and local hostnames (no public IP literal).
pub fn validate_transport_for_bearer_token(normalized_url: &str) -> CoreResult<()> {
    let parsed = reqwest::Url::parse(normalized_url)
        .map_err(|e| CoreError::Validation(format!("invalid URL: {e}")))?;
    if parsed.scheme() == "https" {
        return Ok(());
    }
    if let Some(host) = parsed.host_str() {
        if let Ok(ip) = host.trim_matches(['[', ']']).parse::<IpAddr>() {
            if !is_private_or_tailscale_ip(ip) {
                return Err(CoreError::Validation(
                    "refusing to send bearer token over cleartext http:// to a public IP; use https:// or Tailscale".into(),
                ));
            }
        }
    }
    Ok(())
}

/// Returns true if an IP is loopback, RFC1918 LAN, or Tailscale CGNAT (`100.64.0.0/10`).
pub fn is_private_or_tailscale_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => is_private_or_tailscale_v4(v4),
        IpAddr::V6(v6) => {
            v6.is_loopback()
                || (v6.segments()[0] & 0xfe00) == 0xfc00
                || (v6.segments()[0] & 0xffc0) == 0xfe80
        }
    }
}

fn is_private_or_tailscale_v4(ip: Ipv4Addr) -> bool {
    let [a, b, _, _] = ip.octets();
    ip.is_loopback()
        || ip.is_private()
        || (a == 100 && (64..=127).contains(&b))
        || ip.is_link_local()
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::MemorySecretStore;

    #[test]
    fn pairing_code_happy_path_single_use_and_expiry() {
        let mgr = PairingManager::new();
        let t0 = Utc::now();
        let info = mgr.start_pairing(t0).unwrap();
        assert_eq!(info.display_code.len(), 7);

        let token = mgr
            .exchange_code(&info.display_code, t0 + Duration::seconds(30))
            .unwrap();
        assert!(token.starts_with("omni-pair-"));

        assert!(mgr
            .exchange_code(&info.display_code, t0 + Duration::seconds(31))
            .is_err());

        let info2 = mgr.start_pairing(t0).unwrap();
        assert!(mgr
            .exchange_code(
                &info2.display_code,
                t0 + Duration::seconds(PAIRING_TTL_SECONDS + 5),
            )
            .is_err());
    }

    #[test]
    fn pairing_code_locks_out_after_max_failed_attempts() {
        let mgr = PairingManager::new();
        let t0 = Utc::now();
        let info = mgr.start_pairing(t0).unwrap();
        let wrong = if info.display_code == "123 456" {
            "654 321"
        } else {
            "123 456"
        };
        for _ in 0..PAIRING_MAX_ATTEMPTS {
            assert!(mgr.exchange_code(wrong, t0).is_err());
        }
        let locked = mgr.exchange_code(&info.display_code, t0);
        assert!(locked.is_err());
        assert!(locked.unwrap_err().to_string().contains("too many"));
    }

    #[test]
    fn server_url_normalization_rejects_bad_parts_and_protects_public_http_tokens() {
        assert_eq!(
            normalize_server_url("home-rig:8002/v1/").unwrap(),
            "http://home-rig:8002"
        );
        assert_eq!(
            normalize_server_url("https://gpu.tail.ts.net/v1").unwrap(),
            "https://gpu.tail.ts.net"
        );
        assert!(normalize_server_url("file:///etc/passwd").is_err());
        assert!(normalize_server_url("http://user:pass@host:8002").is_err());
        assert!(normalize_server_url("http://host:8002?foo=bar").is_err());

        let store = MemorySecretStore::default();
        // Public IP over http with bearer token rejected
        assert!(PairingManager::save_paired_remote(
            &store,
            "http://8.8.8.8:8002",
            "Public",
            Some("omni-pair-secret"),
            Utc::now(),
        )
        .is_err());

        // Tailscale IP over http with bearer token succeeds
        let res = PairingManager::save_paired_remote(
            &store,
            "100.64.0.12:8002/v1",
            "Basement GPU",
            Some("omni-pair-secret"),
            Utc::now(),
        )
        .unwrap();
        assert_eq!(res.server_url, "http://100.64.0.12:8002");
        let acc = res.keychain_account.as_deref().unwrap();
        assert_eq!(
            store.get_secret(acc).unwrap().as_deref(),
            Some("omni-pair-secret")
        );
    }

    #[test]
    fn tailscale_and_private_ip_classification() {
        assert!(is_private_or_tailscale_ip("127.0.0.1".parse().unwrap()));
        assert!(is_private_or_tailscale_ip("192.168.1.42".parse().unwrap()));
        assert!(is_private_or_tailscale_ip("100.64.10.2".parse().unwrap()));
        assert!(is_private_or_tailscale_ip("100.127.255.1".parse().unwrap()));
        assert!(!is_private_or_tailscale_ip("8.8.8.8".parse().unwrap()));
    }
}
