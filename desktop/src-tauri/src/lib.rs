use chrono::Utc;
use omni_desktop_core::config::{
    default_data_dir, ensure_local_external_key, AppConfig, ConnectionMode, OsKeychainStore,
    RemoteServerConfig, SecretStore, ThinkingLevel, WorkloadPreset,
};
use omni_desktop_core::connect_apps::{
    apply_json_provider_config, default_opencode_config_path, default_pi_config_path,
    generate_all_app_snippets, AppIntegrationSnippet, ExternalAppKind,
};
use omni_desktop_core::db::{
    AttachmentRecord, ConversationSummary, Database, MessageRecord, ToolPillLog,
};
use omni_desktop_core::engine::{
    detect_hardware, EngineSnapshot, EngineSupervisor, HardwareInfo,
};
use omni_desktop_core::models::{
    builtin_default_manifest, classify_catalog, download_model_resumable, ClassifiedModel,
    DownloadProgress,
};
use omni_desktop_core::pairing::{
    normalize_pairing_code, normalize_server_url, PairingManager, PairingSessionInfo,
};
use omni_desktop_core::sse::{
    stream_chat_completion, ChatMessageParam, ChatStreamRequest, SseParsedEvent,
};
use omni_desktop_core::steering::{HoldMode, RunState, SteerOutcome, SteeringCoordinator};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tauri::{AppHandle, Emitter, Manager, State};
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

pub struct AppState {
    pub data_dir: PathBuf,
    pub config_path: PathBuf,
    pub config: Mutex<AppConfig>,
    pub db: Database,
    pub secrets: OsKeychainStore,
    pub supervisor: EngineSupervisor,
    pub steering: Arc<SteeringCoordinator>,
    pub pairing: PairingManager,
    /// Long-lived streaming/download client: NO total timeout (uses connect + idle read timeouts).
    pub http_stream: reqwest::Client,
    /// Short-timeout client strictly for `/health`, `/stats`, `/server_info`, and pairing handshakes.
    pub http_short: reqwest::Client,
    pub active_downloads: Mutex<HashMap<String, (u64, CancellationToken)>>,
    pub next_download_seq: Mutex<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BootstrapPayload {
    pub config: AppConfig,
    pub hardware: HardwareInfo,
    pub engine: EngineSnapshot,
    pub catalog: Vec<ClassifiedModel>,
    pub conversations: Vec<ConversationSummary>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SendMessageInput {
    pub conversation_id: String,
    pub content: String,
    pub model_id: String,
    pub mode_profile: String,
    pub thinking_level: ThinkingLevel,
    pub attachments: Vec<AttachmentInput>,
    pub steer_if_active: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AttachmentInput {
    pub filename: String,
    pub mime_type: String,
    pub kind: String,
    pub size_bytes: u64,
    pub excerpt_text: String,
    pub image_base64_preview: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StreamEventPayload {
    pub conversation_id: String,
    pub message_id: String,
    pub run_id: String,
    pub context_revision: u64,
    pub event: SseParsedEvent,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SendMessageResponse {
    pub user_message: MessageRecord,
    pub assistant_message: MessageRecord,
    pub run_id: String,
    pub context_revision: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TelemetrySnapshot {
    pub healthy: bool,
    pub base_url: String,
    pub health_json: Option<Value>,
    pub stats_json: Option<Value>,
    pub server_info_json: Option<Value>,
    pub logs: Vec<String>,
}

fn map_err<E: std::fmt::Display>(err: E) -> String {
    err.to_string()
}

fn active_endpoint_and_key(state: &AppState) -> Result<(String, Option<String>), String> {
    let cfg = state.config.lock().map_err(map_err)?.clone();
    match cfg.connection_mode {
        ConnectionMode::Local => {
            let snap = state.supervisor.snapshot().map_err(map_err)?;
            Ok((snap.base_url, None))
        }
        ConnectionMode::Remote => {
            let remote = cfg
                .remote_server
                .ok_or_else(|| "no remote server configured".to_string())?;
            let key = match remote.keychain_account {
                Some(ref acc) => state.secrets.get_secret(acc).map_err(map_err)?,
                None => None,
            };
            Ok((remote.base_url, key))
        }
    }
}

fn resolve_valid_mode_for_model(model_id: &str, requested_mode: &str) -> String {
    let manifest = builtin_default_manifest();
    if let Some(entry) = manifest.models.iter().find(|m| m.id == model_id) {
        if entry.profiles.iter().any(|p| p == requested_mode) {
            return requested_mode.to_string();
        }
        return entry
            .profiles
            .first()
            .cloned()
            .unwrap_or_else(|| "auto".to_string());
    }
    requested_mode.to_string()
}

#[tauri::command]
fn get_bootstrap(state: State<'_, AppState>) -> Result<BootstrapPayload, String> {
    let cfg = state.config.lock().map_err(map_err)?.clone();
    let hw = detect_hardware(&cfg.models_dir);
    let engine = state.supervisor.snapshot().map_err(map_err)?;
    let manifest = builtin_default_manifest();
    let catalog = classify_catalog(&manifest, &hw, &cfg.models_dir);
    let conversations = state.db.list_conversations(None).map_err(map_err)?;
    Ok(BootstrapPayload {
        config: cfg,
        hardware: hw,
        engine,
        catalog,
        conversations,
    })
}

#[tauri::command]
fn update_config(state: State<'_, AppState>, config: AppConfig) -> Result<AppConfig, String> {
    config.save(&state.config_path).map_err(map_err)?;
    let mut guard = state.config.lock().map_err(map_err)?;
    *guard = config.clone();
    Ok(config)
}

#[tauri::command]
async fn switch_model(
    state: State<'_, AppState>,
    model_id: String,
    model_path: String,
    preset: Option<WorkloadPreset>,
) -> Result<EngineSnapshot, String> {
    let chosen_preset = {
        let cfg = state.config.lock().map_err(map_err)?;
        preset.unwrap_or(cfg.workload_preset)
    };

    // Validate & boot BEFORE persisting config so failed swaps never corrupt config.json!
    let snap = state
        .supervisor
        .start_or_swap_model(&model_id, &PathBuf::from(&model_path), chosen_preset)
        .await
        .map_err(map_err)?;

    {
        let mut cfg = state.config.lock().map_err(map_err)?;
        cfg.active_model_id = Some(model_id.clone());
        cfg.active_model_path = Some(model_path);
        cfg.onboarding_completed = true;
        cfg.workload_preset = chosen_preset;
        cfg.mode_profile = resolve_valid_mode_for_model(&model_id, &cfg.mode_profile);
        cfg.save(&state.config_path).map_err(map_err)?;
    }

    Ok(snap)
}

#[tauri::command]
fn create_conversation(
    state: State<'_, AppState>,
    title: Option<String>,
) -> Result<ConversationSummary, String> {
    let cfg = state.config.lock().map_err(map_err)?.clone();
    let thinking_str = match cfg.thinking_level {
        ThinkingLevel::Off => "off",
        ThinkingLevel::Normal => "normal",
        ThinkingLevel::Deep => "deep",
    };
    state
        .db
        .create_conversation(
            title.as_deref().unwrap_or("New Chat"),
            cfg.active_model_id.as_deref(),
            &cfg.mode_profile,
            thinking_str,
        )
        .map_err(map_err)
}

#[tauri::command]
fn list_conversations(
    state: State<'_, AppState>,
    query: Option<String>,
) -> Result<Vec<ConversationSummary>, String> {
    state
        .db
        .list_conversations(query.as_deref())
        .map_err(map_err)
}

#[tauri::command]
fn delete_conversation(state: State<'_, AppState>, conversation_id: String) -> Result<(), String> {
    state
        .db
        .delete_conversation(&conversation_id)
        .map_err(map_err)
}

#[tauri::command]
fn get_messages(
    state: State<'_, AppState>,
    conversation_id: String,
) -> Result<Vec<MessageRecord>, String> {
    state.db.get_messages(&conversation_id).map_err(map_err)
}

#[tauri::command]
async fn send_or_steer_message(
    app: AppHandle,
    state: State<'_, AppState>,
    input: SendMessageInput,
) -> Result<SendMessageResponse, String> {
    // 1. Validate active endpoint BEFORE mutating L05 steering or SQLite!
    let (base_url, bearer_token) = active_endpoint_and_key(&state)?;
    let validated_mode = resolve_valid_mode_for_model(&input.model_id, &input.mode_profile);

    let gate = state
        .steering
        .gate(&input.conversation_id)
        .map_err(map_err)?;

    let target_revision = if input.steer_if_active && (gate.current_run_id.is_some() || gate.hold.is_some()) {
        let outcome = state
            .steering
            .steer_mid_flight(&input.conversation_id, "User steered conversation mid-flight")
            .map_err(map_err)?;
        // Synchronously flush preserved partial assistant text before reading DB history!
        let _ = state.db.flush_streaming_assistant_partial(
            &input.conversation_id,
            &outcome.preserved_partial_text,
            "steered",
        );
        outcome.new_context_revision
    } else {
        // Respect hold semantics: if held and not steering, begin_run will refuse cleanly.
        gate.context_revision
    };

    let run_handle = state
        .steering
        .begin_run(&input.conversation_id, Some(target_revision), None)
        .map_err(map_err)?;

    let now = Utc::now().to_rfc3339();
    let user_id = Uuid::new_v4().to_string();
    let attachments: Vec<AttachmentRecord> = input
        .attachments
        .iter()
        .map(|a| AttachmentRecord {
            id: Uuid::new_v4().to_string(),
            conversation_id: input.conversation_id.clone(),
            message_id: Some(user_id.clone()),
            filename: a.filename.clone(),
            mime_type: a.mime_type.clone(),
            kind: a.kind.clone(),
            size_bytes: a.size_bytes,
            excerpt_text: a.excerpt_text.clone(),
            image_base64_preview: a.image_base64_preview.clone(),
            created_at: now.clone(),
        })
        .collect();

    let thinking_str = match input.thinking_level {
        ThinkingLevel::Off => "off",
        ThinkingLevel::Normal => "normal",
        ThinkingLevel::Deep => "deep",
    };

    let user_msg = MessageRecord {
        id: user_id,
        conversation_id: input.conversation_id.clone(),
        role: "user".into(),
        content: input.content.clone(),
        thinking: String::new(),
        thinking_duration_ms: 0,
        tool_pills: vec![],
        attachments,
        status: "completed".into(),
        model_id: Some(input.model_id.clone()),
        mode: Some(validated_mode.clone()),
        thinking_level: Some(thinking_str.into()),
        context_revision: run_handle.context_revision,
        created_at: now.clone(),
    };
    if let Err(e) = state.db.insert_message(&user_msg) {
        let _ = state.steering.fail_run(&run_handle.run_id);
        return Err(map_err(e));
    }

    let history = match state.db.get_messages(&input.conversation_id) {
        Ok(h) => h,
        Err(e) => {
            let _ = state.steering.fail_run(&run_handle.run_id);
            return Err(map_err(e));
        }
    };
    if history.len() == 1 {
        let auto_title: String = input.content.trim().chars().take(48).collect();
        if !auto_title.is_empty() {
            let _ = state
                .db
                .rename_conversation(&input.conversation_id, &auto_title);
        }
    }

    let asst_id = Uuid::new_v4().to_string();
    let assistant_msg = MessageRecord {
        id: asst_id.clone(),
        conversation_id: input.conversation_id.clone(),
        role: "assistant".into(),
        content: String::new(),
        thinking: String::new(),
        thinking_duration_ms: 0,
        tool_pills: vec![],
        attachments: vec![],
        status: "streaming".into(),
        model_id: Some(input.model_id.clone()),
        mode: Some(validated_mode.clone()),
        thinking_level: Some(thinking_str.into()),
        context_revision: run_handle.context_revision,
        created_at: Utc::now().to_rfc3339(),
    };
    if let Err(e) = state.db.insert_message(&assistant_msg) {
        let _ = state.steering.fail_run(&run_handle.run_id);
        return Err(map_err(e));
    }

    // Build OpenAI message history (multimodal content arrays when images are attached;
    // excludes any empty in-flight assistant placeholders).
    let api_messages: Vec<ChatMessageParam> = history
        .iter()
        .filter(|m| !(m.role == "assistant" && m.status == "streaming" && m.content.trim().is_empty()))
        .map(build_api_message_param)
        .collect();

    let req = ChatStreamRequest {
        base_url,
        bearer_token,
        model: input.model_id.clone(),
        messages: api_messages,
        control_vector: validated_mode,
        thinking_level: input.thinking_level,
        conversation_id: input.conversation_id.clone(),
        run_id: run_handle.run_id.clone(),
        context_revision: run_handle.context_revision,
    };

    let http = state.http_stream.clone();
    let coordinator = Arc::clone(&state.steering);
    let cancel_token = run_handle.cancel_token.clone();
    let run_id_task = run_handle.run_id.clone();
    let conv_id_task = input.conversation_id.clone();
    let asst_id_task = asst_id.clone();
    let rev_task = run_handle.context_revision;

    tokio::spawn(async move {
        let mut thinking_started: Option<Instant> = None;
        let mut thinking_duration_ms: u64 = 0;
        let mut content_acc = String::new();
        let mut thinking_acc = String::new();
        let mut pills_acc: Vec<ToolPillLog> = Vec::new();

        let res = stream_chat_completion(
            &http,
            Arc::clone(&coordinator),
            req,
            cancel_token.clone(),
            |ev| {
                match &ev {
                    SseParsedEvent::ThinkingDelta { text } => {
                        if thinking_started.is_none() {
                            thinking_started = Some(Instant::now());
                        }
                        thinking_acc.push_str(text);
                    }
                    SseParsedEvent::ContentDelta { text } => {
                        if let Some(t0) = thinking_started.take() {
                            thinking_duration_ms = t0.elapsed().as_millis().max(1) as u64;
                        }
                        content_acc.push_str(text);
                    }
                    SseParsedEvent::OmniToolPill { pill } => {
                        if let Some(existing) = pills_acc.iter_mut().find(|p| p.id == pill.id) {
                            *existing = pill.clone();
                        } else {
                            pills_acc.push(pill.clone());
                        }
                    }
                    _ => {}
                }
                let _ = app.emit(
                    "chat-stream-event",
                    StreamEventPayload {
                        conversation_id: conv_id_task.clone(),
                        message_id: asst_id_task.clone(),
                        run_id: run_id_task.clone(),
                        context_revision: rev_task,
                        event: ev,
                    },
                );
            },
        )
        .await;

        if let Some(t0) = thinking_started.take() {
            thinking_duration_ms = t0.elapsed().as_millis().max(1) as u64;
        }

        let (final_status, err_msg) = match res {
            Ok(RunState::Held) => ("held", None),
            Ok(RunState::Interrupted) => ("stopped", None),
            Ok(RunState::Failed) => ("error", Some("generation failed".to_string())),
            Ok(_) => ("completed", None),
            Err(e) => ("error", Some(e.to_string())),
        };

        if let Some(app_state) = app.try_state::<AppState>() {
            let _ = app_state.db.update_message_output(
                &asst_id_task,
                &content_acc,
                &thinking_acc,
                thinking_duration_ms,
                &pills_acc,
                final_status,
            );
        }
        let _ = app.emit(
            "chat-stream-finished",
            json!({
                "conversation_id": conv_id_task,
                "message_id": asst_id_task,
                "run_id": run_id_task,
                "context_revision": rev_task,
                "status": final_status,
                "thinking_duration_ms": thinking_duration_ms,
                "error": err_msg,
            }),
        );
    });

    Ok(SendMessageResponse {
        user_message: user_msg,
        assistant_message: assistant_msg,
        run_id: run_handle.run_id,
        context_revision: run_handle.context_revision,
    })
}

fn build_api_message_param(m: &MessageRecord) -> ChatMessageParam {
    let mut text = m.content.clone();
    let mut image_urls = Vec::new();
    for att in &m.attachments {
        if let Some(ref data_url) = att.image_base64_preview {
            if !data_url.trim().is_empty() {
                image_urls.push(data_url.clone());
                continue;
            }
        }
        if !att.excerpt_text.is_empty() {
            text.push_str(&format!(
                "\n\n[Attached file: {} ({})]\n{}",
                att.filename, att.kind, att.excerpt_text
            ));
        }
    }
    if image_urls.is_empty() {
        ChatMessageParam {
            role: m.role.clone(),
            content: Value::String(text),
        }
    } else {
        let mut parts = vec![json!({ "type": "text", "text": text })];
        for url in image_urls {
            parts.push(json!({ "type": "image_url", "image_url": { "url": url } }));
        }
        ChatMessageParam {
            role: m.role.clone(),
            content: Value::Array(parts),
        }
    }
}

#[tauri::command]
fn hold_conversation(
    state: State<'_, AppState>,
    conversation_id: String,
    mode: HoldMode,
    reason: Option<String>,
) -> Result<Vec<String>, String> {
    state
        .steering
        .hold(
            &conversation_id,
            mode,
            reason.as_deref().unwrap_or("User requested hold"),
        )
        .map_err(map_err)
}

#[tauri::command]
fn release_conversation_hold(
    state: State<'_, AppState>,
    conversation_id: String,
) -> Result<(), String> {
    let _ = state
        .steering
        .release_hold(&conversation_id)
        .map_err(map_err)?;
    Ok(())
}

#[tauri::command]
fn steer_conversation(
    state: State<'_, AppState>,
    conversation_id: String,
    reason: String,
) -> Result<SteerOutcome, String> {
    state
        .steering
        .steer_mid_flight(&conversation_id, &reason)
        .map_err(map_err)
}

#[tauri::command]
fn get_connect_apps_snippets(
    state: State<'_, AppState>,
) -> Result<Vec<AppIntegrationSnippet>, String> {
    let cfg = state.config.lock().map_err(map_err)?.clone();
    let (base_url, remote_key) = active_endpoint_and_key(&state)?;
    let key = match cfg.connection_mode {
        ConnectionMode::Local => ensure_local_external_key(&state.secrets).map_err(map_err)?,
        ConnectionMode::Remote => remote_key.unwrap_or_else(|| "omni-remote".to_string()),
    };
    let model = cfg
        .active_model_id
        .unwrap_or_else(|| "muse-glimmer-1.5-30b-32g".to_string());
    Ok(generate_all_app_snippets(&base_url, &model, &key))
}

#[tauri::command]
fn apply_connect_app_config(
    state: State<'_, AppState>,
    app: ExternalAppKind,
) -> Result<String, String> {
    let cfg = state.config.lock().map_err(map_err)?.clone();
    let (base_url, remote_key) = active_endpoint_and_key(&state)?;
    let key = match cfg.connection_mode {
        ConnectionMode::Local => ensure_local_external_key(&state.secrets).map_err(map_err)?,
        ConnectionMode::Remote => remote_key.unwrap_or_else(|| "omni-remote".to_string()),
    };
    let model = cfg
        .active_model_id
        .unwrap_or_else(|| "muse-glimmer-1.5-30b-32g".to_string());
    let path = match app {
        ExternalAppKind::OpenCode => default_opencode_config_path(),
        ExternalAppKind::Pi => default_pi_config_path(),
        _ => None,
    }
    .ok_or_else(|| "could not determine default config path for this app".to_string())?;
    let written =
        apply_json_provider_config(&path, app, &base_url, &model, &key).map_err(map_err)?;
    Ok(written.display().to_string())
}

#[tauri::command]
fn start_lan_pairing(state: State<'_, AppState>) -> Result<PairingSessionInfo, String> {
    state.pairing.start_pairing(Utc::now()).map_err(map_err)
}

#[tauri::command]
async fn complete_remote_pairing(
    state: State<'_, AppState>,
    server_url: String,
    device_name: String,
    pairing_code: Option<String>,
    manual_api_key: Option<String>,
) -> Result<AppConfig, String> {
    let normalized_url = normalize_server_url(&server_url).map_err(map_err)?;

    let resolved_token: Option<String> = if let Some(code) =
        pairing_code.filter(|c| !c.trim().is_empty())
    {
        let digits = normalize_pairing_code(&code).map_err(map_err)?;
        // Perform remote HTTP pairing exchange against the target server.
        let exchange_url = format!("{normalized_url}/v1/pairing/exchange");
        let resp = state
            .http_short
            .post(&exchange_url)
            .json(&json!({ "code": digits, "device_name": device_name }))
            .send()
            .await
            .map_err(|e| format!("could not reach remote pairing endpoint {exchange_url}: {e}"))?;
        if !resp.status().is_success() {
            return Err(format!(
                "remote server rejected pairing code (HTTP {})",
                resp.status().as_u16()
            ));
        }
        let body: Value = resp
            .json()
            .await
            .map_err(|e| format!("invalid pairing response from remote server: {e}"))?;
        let token = body
            .get("token")
            .or_else(|| body.get("api_key"))
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|t| !t.is_empty())
            .ok_or_else(|| "remote pairing response did not include a token".to_string())?;
        Some(token.to_string())
    } else {
        manual_api_key
            .map(|k| k.trim().to_string())
            .filter(|k| !k.is_empty())
    };

    let res = PairingManager::save_paired_remote(
        &state.secrets,
        &normalized_url,
        &device_name,
        resolved_token.as_deref(),
        Utc::now(),
    )
    .map_err(map_err)?;

    let mut cfg = state.config.lock().map_err(map_err)?;
    cfg.connection_mode = ConnectionMode::Remote;
    cfg.onboarding_completed = true;
    cfg.remote_server = Some(RemoteServerConfig {
        name: res.device_name,
        base_url: res.server_url,
        keychain_account: res.keychain_account,
    });
    cfg.save(&state.config_path).map_err(map_err)?;
    Ok(cfg.clone())
}

#[tauri::command]
async fn start_model_download(
    app: AppHandle,
    state: State<'_, AppState>,
    model_id: String,
) -> Result<String, String> {
    let manifest = builtin_default_manifest();
    let entry = manifest
        .models
        .into_iter()
        .find(|m| m.id == model_id)
        .ok_or_else(|| format!("model '{model_id}' not found in catalog"))?;
    let models_dir = state.config.lock().map_err(map_err)?.models_dir.clone();
    let hw = detect_hardware(&models_dir);
    let avail_bytes = (hw.free_disk_gb * 1e9) as u64;
    let cancel = CancellationToken::new();

    // Enforce single-flight download per model_id so two tasks never corrupt the same .part file.
    let download_seq = {
        let mut seq_guard = state.next_download_seq.lock().map_err(map_err)?;
        *seq_guard += 1;
        let seq = *seq_guard;
        let mut guard = state.active_downloads.lock().map_err(map_err)?;
        if guard.contains_key(&model_id) {
            return Err(format!("download for '{model_id}' is already in progress"));
        }
        guard.insert(model_id.clone(), (seq, cancel.clone()));
        seq
    };

    let res = download_model_resumable(
        &state.http_stream,
        &entry,
        &models_dir,
        avail_bytes,
        cancel,
        |progress: DownloadProgress| {
            let _ = app.emit("model-download-progress", progress);
        },
    )
    .await;

    if let Ok(mut guard) = state.active_downloads.lock() {
        if guard.get(&model_id).is_some_and(|(seq, _)| *seq == download_seq) {
            guard.remove(&model_id);
        }
    }
    res.map(|p| p.display().to_string()).map_err(map_err)
}

#[tauri::command]
fn pause_model_download(state: State<'_, AppState>, model_id: String) -> Result<(), String> {
    let guard = state.active_downloads.lock().map_err(map_err)?;
    if let Some((_, tok)) = guard.get(&model_id) {
        tok.cancel();
    }
    Ok(())
}

#[tauri::command]
async fn fetch_telemetry(state: State<'_, AppState>) -> Result<TelemetrySnapshot, String> {
    let (base_url, bearer) = active_endpoint_and_key(&state)?;
    let base = base_url.trim_end_matches('/').to_string();

    let build_req = |path: &str| {
        let mut req = state
            .http_short
            .get(format!("{base}{path}"))
            .timeout(Duration::from_secs(3));
        if let Some(ref tok) = bearer {
            if !tok.trim().is_empty() {
                req = req.bearer_auth(tok);
            }
        }
        req.send()
    };

    let (health_res, stats_res, info_res) = tokio::join!(
        build_req("/health"),
        build_req("/stats"),
        build_req("/server_info"),
    );

    let healthy = matches!(&health_res, Ok(r) if r.status().is_success());
    let health_json = match health_res {
        Ok(r) => r.json::<Value>().await.ok(),
        Err(_) => None,
    };
    let stats_json = match stats_res {
        Ok(r) if r.status().is_success() => r.json::<Value>().await.ok(),
        _ => None,
    };
    let server_info_json = match info_res {
        Ok(r) if r.status().is_success() => r.json::<Value>().await.ok(),
        _ => None,
    };
    let logs = state.supervisor.recent_logs().unwrap_or_default();

    Ok(TelemetrySnapshot {
        healthy,
        base_url,
        health_json,
        stats_json,
        server_info_json,
        logs,
    })
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let data_dir = default_data_dir();
    let config_path = data_dir.join("config.json");
    let config = AppConfig::load_or_default(&config_path).unwrap_or_default();
    let db = Database::open(&data_dir.join("desktop.sqlite3"))
        .expect("failed to initialize local SQLite store");
    let secrets = OsKeychainStore::new(&data_dir);
    let supervisor = EngineSupervisor::new(data_dir.clone(), config.preferred_port);

    // No total request deadline on stream/download client; connect + idle read timeouts only.
    let http_stream = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(15))
        .read_timeout(Duration::from_secs(120))
        .build()
        .expect("failed to create streaming HTTP client");

    let http_short = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(3))
        .timeout(Duration::from_secs(5))
        .build()
        .expect("failed to create telemetry HTTP client");

    let app_state = AppState {
        data_dir,
        config_path,
        config: Mutex::new(config),
        db,
        secrets,
        supervisor,
        steering: Arc::new(SteeringCoordinator::new()),
        pairing: PairingManager::new(),
        http_stream,
        http_short,
        active_downloads: Mutex::new(HashMap::new()),
        next_download_seq: Mutex::new(0),
    };

    let app = tauri::Builder::default()
        .manage(app_state)
        .invoke_handler(tauri::generate_handler![
            get_bootstrap,
            update_config,
            switch_model,
            create_conversation,
            list_conversations,
            delete_conversation,
            get_messages,
            send_or_steer_message,
            hold_conversation,
            release_conversation_hold,
            steer_conversation,
            get_connect_apps_snippets,
            apply_connect_app_config,
            start_lan_pairing,
            complete_remote_pairing,
            start_model_download,
            pause_model_download,
            fetch_telemetry,
        ])
        .build(tauri::generate_context!())
        .expect("error while building Radiance Omni Desktop");

    app.run(|handle, event| {
        if matches!(
            event,
            tauri::RunEvent::ExitRequested { .. } | tauri::RunEvent::Exit
        ) {
            if let Some(state) = handle.try_state::<AppState>() {
                let _ = state.supervisor.stop();
            }
        }
    });
}
