export type ConnectionMode = "local" | "remote";
export type WorkloadPreset = "balanced" | "peak_quality" | "long_context";
export type ThinkingLevel = "off" | "normal" | "deep";
export type FitTier = "fast_gpu" | "smart_gpu_ram" | "lightweight" | "too_large";
export type HoldMode = "finish_and_hold" | "cancel";
export type ExternalAppKind = "cursor" | "cline" | "open_code" | "pi" | "claude_code";

export interface RemoteServerConfig {
  name: string;
  base_url: string;
  keychain_account: string | null;
}

export interface AppConfig {
  onboarding_completed: boolean;
  connection_mode: ConnectionMode;
  preferred_port: number;
  allow_external_apps: boolean;
  active_model_id: string | null;
  active_model_path: string | null;
  models_dir: string;
  mode_profile: string;
  thinking_level: ThinkingLevel;
  workload_preset: WorkloadPreset;
  remote_server: RemoteServerConfig | null;
  offline_mode: boolean;
  developer_drawer_open: boolean;
}

export interface HardwareInfo {
  gpu_vendor: "amd" | "nvidia" | "apple" | "intel" | "none";
  gpu_name: string;
  gpu_count: number;
  vram_per_gpu_gb: number;
  total_vram_gb: number;
  ram_gb: number;
  free_disk_gb: number;
}

export interface HealthAdvisory {
  code: string;
  title: string;
  detail: string;
  primary_action: string;
  technical_excerpt: string | null;
}

export interface EngineSnapshot {
  status: "stopped" | "starting" | "ready" | "swapping_model" | "error";
  port: number;
  base_url: string;
  active_model_id: string | null;
  active_model_path: string | null;
  pid: number | null;
  port_fallback_notice: string | null;
  advisory: HealthAdvisory | null;
  binary_found: boolean;
}

export interface CatalogModelEntry {
  id: string;
  display_name: string;
  family: string;
  tagline: string;
  filename: string;
  download_url: string;
  sha256: string;
  size_bytes: number;
  min_vram_gb: number;
  recommended_vram_gb: number;
  min_total_memory_gb: number;
  supports_vision: boolean;
  supports_tools: boolean;
  profiles: string[];
  priority_rank: number;
}

export interface ClassifiedModel {
  entry: CatalogModelEntry;
  fit_tier: FitTier;
  fit_badge: string;
  is_hero: boolean;
  installed: boolean;
  installed_path: string | null;
}

export interface ToolPillLog {
  id: string;
  tool_name: string;
  label: string;
  summary: string;
  detail: string | null;
  duration_ms: number | null;
  status: string;
}

export interface AttachmentRecord {
  id: string;
  conversation_id: string;
  message_id: string | null;
  filename: string;
  mime_type: string;
  kind: string;
  size_bytes: number;
  excerpt_text: string;
  image_base64_preview: string | null;
  created_at: string;
}

export interface AttachmentInput {
  filename: string;
  mime_type: string;
  kind: string;
  size_bytes: number;
  excerpt_text: string;
  image_base64_preview: string | null;
}

export interface MessageRecord {
  id: string;
  conversation_id: string;
  role: "user" | "assistant" | "system";
  content: string;
  thinking: string;
  thinking_duration_ms: number;
  tool_pills: ToolPillLog[];
  attachments: AttachmentRecord[];
  status: "streaming" | "completed" | "stopped" | "steered" | "held" | "error";
  model_id: string | null;
  mode: string | null;
  thinking_level: string | null;
  context_revision: number;
  created_at: string;
}

export interface ConversationSummary {
  id: string;
  title: string;
  model_id: string | null;
  mode: string;
  thinking_level: string;
  pinned: boolean;
  created_at: string;
  updated_at: string;
  message_count: number;
}

export interface BootstrapPayload {
  config: AppConfig;
  hardware: HardwareInfo;
  engine: EngineSnapshot;
  catalog: ClassifiedModel[];
  conversations: ConversationSummary[];
}

export interface AppIntegrationSnippet {
  app: ExternalAppKind;
  display_name: string;
  subtitle: string;
  base_url: string;
  model_id: string;
  api_key: string;
  config_format: string;
  snippet: string;
  default_config_path: string | null;
  supports_one_click_write: boolean;
  preserves_omni_tools_and_hats: boolean;
  trust_note: string;
}

export interface PairingSessionInfo {
  display_code: string;
  expires_at: string;
  attempts_remaining: number;
}

export interface DownloadProgress {
  model_id: string;
  downloaded_bytes: number;
  total_bytes: number;
  phase: string;
  resumed: boolean;
}

export interface TelemetrySnapshot {
  healthy: boolean;
  base_url: string;
  health_json: Record<string, unknown> | null;
  stats_json: Record<string, unknown> | null;
  server_info_json: Record<string, unknown> | null;
  logs: string[];
}

export type SseParsedEvent =
  | { kind: "content_delta"; text: string }
  | { kind: "thinking_delta"; text: string }
  | { kind: "tool_call_delta"; id: string; name: string | null; arguments_delta: string; done: boolean }
  | { kind: "omni_tool_pill"; pill: ToolPillLog }
  | { kind: "done"; finish_reason: string | null }
  | { kind: "parse_warning"; message: string };

export interface StreamEventPayload {
  conversation_id: string;
  message_id: string;
  run_id: string;
  context_revision: number;
  event: SseParsedEvent;
}
