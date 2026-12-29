use crate::config::write_private_atomic;
use crate::{CoreError, CoreResult};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExternalAppKind {
    Cursor,
    Cline,
    OpenCode,
    Pi,
    ClaudeCode,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AppIntegrationSnippet {
    pub app: ExternalAppKind,
    pub display_name: String,
    pub subtitle: String,
    pub base_url: String,
    pub model_id: String,
    pub api_key: String,
    pub config_format: String,
    pub snippet: String,
    pub default_config_path: Option<String>,
    pub supports_one_click_write: bool,
    pub preserves_omni_tools_and_hats: bool,
    pub trust_note: String,
}

const TRUST_NOTE: &str = "Built-in offline documentation (omni_5) and HATS/CAST steering stay active automatically — never stripped for external coding apps.";

/// Escapes a value safely inside POSIX single quotes (`'...'` -> `'\''`).
fn shell_single_quote(raw: &str) -> String {
    format!("'{}'", raw.replace('\'', "'\\''"))
}

/// Generates ready-to-apply / 1-click-copy configs for Cursor, Cline, OpenCode, Pi, and Claude Code.
/// Explicitly preserves `omni_5` offline tools and HATS/CAST steering (never disabling them).
pub fn generate_all_app_snippets(
    endpoint_base: &str,
    model_id: &str,
    auto_local_key: &str,
) -> Vec<AppIntegrationSnippet> {
    let base = endpoint_base.trim_end_matches('/');
    let openai_v1 = format!("{base}/v1");
    let model = if model_id.trim().is_empty() {
        "default"
    } else {
        model_id.trim()
    };
    let key = if auto_local_key.trim().is_empty() {
        "omni-local"
    } else {
        auto_local_key.trim()
    };

    vec![
        generate_cursor(&openai_v1, model, key),
        generate_cline(&openai_v1, model, key),
        generate_opencode(&openai_v1, model, key),
        generate_pi(&openai_v1, model, key),
        generate_claude_code(base, model, key),
    ]
}

fn generate_cursor(openai_v1: &str, model: &str, key: &str) -> AppIntegrationSnippet {
    let snippet = serde_json::to_string_pretty(&json!({
        "provider": "OpenAI Compatible",
        "overrideOpenAIBaseURL": openai_v1,
        "apiKey": key,
        "model": model
    }))
    .unwrap_or_default();

    AppIntegrationSnippet {
        app: ExternalAppKind::Cursor,
        display_name: "Cursor".into(),
        subtitle: "OpenAI-compatible local endpoint with auto-filled key".into(),
        base_url: openai_v1.to_string(),
        model_id: model.to_string(),
        api_key: key.to_string(),
        config_format: "json".into(),
        snippet,
        default_config_path: None,
        supports_one_click_write: false,
        preserves_omni_tools_and_hats: true,
        trust_note: TRUST_NOTE.into(),
    }
}

fn generate_cline(openai_v1: &str, model: &str, key: &str) -> AppIntegrationSnippet {
    let snippet = serde_json::to_string_pretty(&json!({
        "apiProvider": "openai",
        "openAiBaseUrl": openai_v1,
        "openAiApiKey": key,
        "openAiModelId": model
    }))
    .unwrap_or_default();

    AppIntegrationSnippet {
        app: ExternalAppKind::Cline,
        display_name: "Cline".into(),
        subtitle: "VS Code agent settings (OpenAI Compatible provider)".into(),
        base_url: openai_v1.to_string(),
        model_id: model.to_string(),
        api_key: key.to_string(),
        config_format: "json".into(),
        snippet,
        default_config_path: None,
        supports_one_click_write: false,
        preserves_omni_tools_and_hats: true,
        trust_note: TRUST_NOTE.into(),
    }
}

fn generate_opencode(openai_v1: &str, model: &str, key: &str) -> AppIntegrationSnippet {
    let cfg = json!({
        "$schema": "https://opencode.ai/config.json",
        "provider": {
            "radiance-omni": {
                "npm": "@ai-sdk/openai-compatible",
                "name": "Radiance Omni",
                "options": {
                    "baseURL": openai_v1,
                    "apiKey": key
                },
                "models": {
                    model: {
                        "name": model
                    }
                }
            }
        }
    });
    let snippet = serde_json::to_string_pretty(&cfg).unwrap_or_default();

    AppIntegrationSnippet {
        app: ExternalAppKind::OpenCode,
        display_name: "OpenCode".into(),
        subtitle: "1-click config for ~/.config/opencode/opencode.json".into(),
        base_url: openai_v1.to_string(),
        model_id: model.to_string(),
        api_key: key.to_string(),
        config_format: "json".into(),
        snippet,
        default_config_path: default_opencode_config_path().map(|p| p.display().to_string()),
        supports_one_click_write: true,
        preserves_omni_tools_and_hats: true,
        trust_note: TRUST_NOTE.into(),
    }
}

fn generate_pi(openai_v1: &str, model: &str, key: &str) -> AppIntegrationSnippet {
    let cfg = json!({
        "providers": {
            "radiance-omni": {
                "api": "openai-completions",
                "baseUrl": openai_v1,
                "apiKey": key,
                "models": [
                    {
                        "id": model,
                        "name": model
                    }
                ]
            }
        }
    });
    let snippet = serde_json::to_string_pretty(&cfg).unwrap_or_default();

    AppIntegrationSnippet {
        app: ExternalAppKind::Pi,
        display_name: "Pi".into(),
        subtitle: "1-click provider config for ~/.pi/agent/models.json".into(),
        base_url: openai_v1.to_string(),
        model_id: model.to_string(),
        api_key: key.to_string(),
        config_format: "json".into(),
        snippet,
        default_config_path: default_pi_config_path().map(|p| p.display().to_string()),
        supports_one_click_write: true,
        preserves_omni_tools_and_hats: true,
        trust_note: TRUST_NOTE.into(),
    }
}

fn generate_claude_code(base: &str, model: &str, key: &str) -> AppIntegrationSnippet {
    // Radiance Omni exposes native Anthropic `/v1/messages` at `base` (no trailing `/v1`).
    let snippet = format!(
        "export ANTHROPIC_BASE_URL={}\nexport ANTHROPIC_API_KEY={}\nexport ANTHROPIC_MODEL={}",
        shell_single_quote(base),
        shell_single_quote(key),
        shell_single_quote(model),
    );

    AppIntegrationSnippet {
        app: ExternalAppKind::ClaudeCode,
        display_name: "Claude Code".into(),
        subtitle: "Native /v1/messages endpoint — zero manual API key setup".into(),
        base_url: base.to_string(),
        model_id: model.to_string(),
        api_key: key.to_string(),
        config_format: "shell".into(),
        snippet,
        default_config_path: None,
        supports_one_click_write: false,
        preserves_omni_tools_and_hats: true,
        trust_note: TRUST_NOTE.into(),
    }
}

pub fn default_opencode_config_path() -> Option<PathBuf> {
    home_dir().map(|h| h.join(".config").join("opencode").join("opencode.json"))
}

pub fn default_pi_config_path() -> Option<PathBuf> {
    home_dir().map(|h| h.join(".pi").join("agent").join("models.json"))
}

fn home_dir() -> Option<PathBuf> {
    #[cfg(target_os = "windows")]
    {
        if let Ok(p) = std::env::var("USERPROFILE") {
            return Some(PathBuf::from(p));
        }
    }
    std::env::var("HOME").ok().map(PathBuf::from)
}

/// Safely merges a `radiance-omni` provider entry into an existing JSON config file
/// (creating a 0600 `.bak` backup first). Refuses to overwrite invalid/JSONC files.
pub fn apply_json_provider_config(
    target_path: &Path,
    app: ExternalAppKind,
    endpoint_base: &str,
    model_id: &str,
    auto_local_key: &str,
) -> CoreResult<PathBuf> {
    if !matches!(app, ExternalAppKind::OpenCode | ExternalAppKind::Pi) {
        return Err(CoreError::Validation(format!(
            "one-click file write is supported for OpenCode and Pi (got {app:?})"
        )));
    }
    let snippets = generate_all_app_snippets(endpoint_base, model_id, auto_local_key);
    let snippet = snippets
        .into_iter()
        .find(|s| s.app == app)
        .ok_or_else(|| CoreError::Validation("missing snippet".into()))?;
    let patch: Value = serde_json::from_str(&snippet.snippet)?;

    let mut root = if target_path.exists() {
        let existing = fs::read_to_string(target_path)?;
        let parsed: Value = serde_json::from_str(&existing).map_err(|e| {
            CoreError::Validation(format!(
                "refusing to overwrite existing config {} because it is not strict JSON ({e}); please copy the snippet manually",
                target_path.display()
            ))
        })?;
        if !parsed.is_object() {
            return Err(CoreError::Validation(format!(
                "existing config {} must be a JSON object",
                target_path.display()
            )));
        }
        let backup = target_path.with_extension("json.bak");
        write_private_atomic(&backup, existing.as_bytes())?;
        parsed
    } else {
        json!({})
    };

    merge_json_objects(&mut root, &patch);
    let serialized = serde_json::to_string_pretty(&root)?;
    write_private_atomic(target_path, serialized.as_bytes())?;
    Ok(target_path.to_path_buf())
}

fn merge_json_objects(dst: &mut Value, src: &Value) {
    if let (Some(dst_map), Some(src_map)) = (dst.as_object_mut(), src.as_object()) {
        for (k, v) in src_map {
            match dst_map.get_mut(k) {
                Some(existing) if existing.is_object() && v.is_object() => {
                    merge_json_objects(existing, v);
                }
                _ => {
                    dst_map.insert(k.clone(), v.clone());
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn generates_all_five_apps_and_never_disables_omni_tools_or_hats() {
        let snippets = generate_all_app_snippets(
            "http://127.0.0.1:8003",
            "muse-glimmer-1.5-30b",
            "omni-local-abc123",
        );
        assert_eq!(snippets.len(), 5);
        for s in &snippets {
            assert!(s.preserves_omni_tools_and_hats);
            assert!(s.snippet.contains("http://127.0.0.1:8003"));
            assert!(s.snippet.contains("muse-glimmer-1.5-30b"));
            assert!(s.snippet.contains("omni-local-abc123"));
            // Policy invariant: never strip omni_5 tools or disable HATS/CAST
            assert!(!s.snippet.contains("hats-tools-neutral"));
            assert!(!s.snippet.contains("client-tools-exclusive"));
            assert!(!s.snippet.contains("cast_suppress_steer_on_tools"));
            assert!(!s.snippet.contains("--omni-tools off"));
        }

        // Claude Code uses base URL without /v1 and safe single quotes
        let cc = snippets
            .iter()
            .find(|s| s.app == ExternalAppKind::ClaudeCode)
            .unwrap();
        assert_eq!(cc.base_url, "http://127.0.0.1:8003");
        assert!(cc
            .snippet
            .contains("ANTHROPIC_BASE_URL='http://127.0.0.1:8003'"));
    }

    #[test]
    fn one_click_apply_merges_existing_config_with_backup_and_rejects_malformed() {
        let dir = tempdir().unwrap();
        let cfg_path = dir.path().join("opencode.json");
        fs::write(
            &cfg_path,
            r#"{"theme":"dark","provider":{"other":{"name":"Other"}}}"#,
        )
        .unwrap();

        apply_json_provider_config(
            &cfg_path,
            ExternalAppKind::OpenCode,
            "http://127.0.0.1:8002",
            "qwen4-35b-a3b",
            "omni-local-xyz",
        )
        .unwrap();

        assert!(dir.path().join("opencode.json.bak").exists());
        let merged: Value = serde_json::from_str(&fs::read_to_string(&cfg_path).unwrap()).unwrap();
        assert_eq!(merged["theme"], "dark");
        assert_eq!(merged["provider"]["other"]["name"], "Other");
        assert_eq!(
            merged["provider"]["radiance-omni"]["options"]["baseURL"],
            "http://127.0.0.1:8002/v1"
        );

        // Malformed / JSONC config MUST NOT be wiped
        let bad_path = dir.path().join("jsonc.json");
        fs::write(&bad_path, "// comment\n{\"theme\":\"dark\"}").unwrap();
        assert!(apply_json_provider_config(
            &bad_path,
            ExternalAppKind::OpenCode,
            "http://127.0.0.1:8002",
            "qwen4-35b-a3b",
            "omni-local-xyz",
        )
        .is_err());
        assert!(fs::read_to_string(&bad_path).unwrap().contains("// comment"));
    }
}
