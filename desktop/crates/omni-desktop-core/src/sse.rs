use crate::config::ThinkingLevel;
use crate::db::ToolPillLog;
use crate::steering::{ChunkVerdict, RunState, SteeringCoordinator, ToolCallDelta};
use crate::{CoreError, CoreResult};
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::sync::Arc;
use tokio_util::sync::CancellationToken;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessageParam {
    pub role: String,
    pub content: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatStreamRequest {
    pub base_url: String,
    pub bearer_token: Option<String>,
    pub model: String,
    pub messages: Vec<ChatMessageParam>,
    pub control_vector: String,
    pub thinking_level: ThinkingLevel,
    pub conversation_id: String,
    pub run_id: String,
    pub context_revision: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SseParsedEvent {
    ContentDelta { text: String },
    ThinkingDelta { text: String },
    ToolCallDelta {
        id: String,
        name: Option<String>,
        arguments_delta: String,
        done: bool,
    },
    OmniToolPill { pill: ToolPillLog },
    Done { finish_reason: Option<String> },
    ParseWarning { message: String },
}

/// Translates native Radiance `omni_5` tool identifiers into Steve Krug plain-English labels.
pub fn plain_english_tool_label(tool_name: &str) -> (&'static str, &'static str) {
    match tool_name {
        "omni_kb_search" | "omni_kb_get" => ("Checked offline docs", "docs"),
        "omni_math" => ("Calculated result", "math"),
        "omni_lua" => ("Ran code check", "code"),
        "omni_sym" => ("Inspected code symbols", "symbols"),
        _ => ("Used built-in tool", "tool"),
    }
}

/// Incremental SSE parser for OpenAI-compatible `/v1/chat/completions` streams.
/// Handles split multi-byte UTF-8 sequences, split SSE frames, split `<think>` / `</think>` tags,
/// `delta.reasoning_content`, `delta.tool_calls`, `delta.omni_tool_event`, and malformed JSON.
#[derive(Debug, Default)]
pub struct SseStreamParser {
    utf8_pending: Vec<u8>,
    line_buf: String,
    in_think_tag: bool,
    tag_carry: String,
    active_tool_ids: Vec<(usize, String, String, bool)>,
    next_pill_seq: u64,
    done_emitted: bool,
}

impl SseStreamParser {
    pub fn new() -> Self {
        Self::default()
    }

    /// Feeds raw bytes from TCP/TLS chunks without corrupting multi-byte UTF-8 characters
    /// (e.g. German umlauts, em-dashes, emoji) split across chunk boundaries.
    pub fn feed_bytes(&mut self, bytes: &[u8]) -> Vec<SseParsedEvent> {
        self.utf8_pending.extend_from_slice(bytes);
        let mut decoded = String::new();
        loop {
            match std::str::from_utf8(&self.utf8_pending) {
                Ok(valid) => {
                    decoded.push_str(valid);
                    self.utf8_pending.clear();
                    break;
                }
                Err(err) => {
                    let valid_up_to = err.valid_up_to();
                    if valid_up_to > 0 {
                        let valid_str =
                            std::str::from_utf8(&self.utf8_pending[..valid_up_to]).unwrap();
                        decoded.push_str(valid_str);
                    }
                    if let Some(bad_len) = err.error_len() {
                        // Permanently invalid UTF-8 byte sequence: emit replacement and advance.
                        decoded.push('\u{FFFD}');
                        self.utf8_pending.drain(..valid_up_to + bad_len);
                    } else {
                        // Incomplete trailing UTF-8 sequence: retain 1..3 bytes for next chunk.
                        self.utf8_pending.drain(..valid_up_to);
                        break;
                    }
                }
            }
        }
        if decoded.is_empty() {
            Vec::new()
        } else {
            self.feed_chunk(&decoded)
        }
    }

    /// Feeds decoded text from the HTTP stream and returns zero or more parsed events.
    pub fn feed_chunk(&mut self, chunk: &str) -> Vec<SseParsedEvent> {
        let mut events = Vec::new();
        self.line_buf.push_str(chunk);

        while let Some(pos) = self.line_buf.find('\n') {
            let mut line = self.line_buf[..pos].to_string();
            self.line_buf.drain(..=pos);
            if line.ends_with('\r') {
                line.pop();
            }
            self.process_line(&line, &mut events);
        }
        events
    }

    /// Flushes any trailing buffered UTF-8 bytes, partial line, or tag carry when stream ends.
    pub fn finish(&mut self) -> Vec<SseParsedEvent> {
        let mut events = Vec::new();
        if !self.utf8_pending.is_empty() {
            let tail = String::from_utf8_lossy(&std::mem::take(&mut self.utf8_pending)).into_owned();
            self.line_buf.push_str(&tail);
        }
        if !self.line_buf.trim().is_empty() {
            let rem = std::mem::take(&mut self.line_buf);
            self.process_line(rem.trim_end_matches('\r'), &mut events);
        }
        self.flush_tag_carry(&mut events);
        events
    }

    fn process_line(&mut self, line: &str, events: &mut Vec<SseParsedEvent>) {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with(':') {
            return;
        }
        let Some(data) = trimmed.strip_prefix("data:") else {
            return;
        };
        let payload = data.trim();
        if payload.is_empty() {
            return;
        }
        if payload == "[DONE]" {
            self.flush_tag_carry(events);
            if !self.done_emitted {
                self.done_emitted = true;
                events.push(SseParsedEvent::Done {
                    finish_reason: Some("stop".into()),
                });
            }
            return;
        }

        let Ok(val) = serde_json::from_str::<Value>(payload) else {
            events.push(SseParsedEvent::ParseWarning {
                message: format!(
                    "skipped malformed SSE JSON chunk ({} bytes)",
                    payload.len()
                ),
            });
            return;
        };

        // Surface in-band SSE error frames instead of silently dropping them.
        if let Some(err_obj) = val.get("error") {
            let msg = err_obj
                .get("message")
                .and_then(|v| v.as_str())
                .map(str::to_string)
                .unwrap_or_else(|| err_obj.to_string());
            events.push(SseParsedEvent::ParseWarning {
                message: format!("engine stream error: {msg}"),
            });
            return;
        }

        let Some(choice) = val.get("choices").and_then(|c| c.get(0)) else {
            return;
        };

        if let Some(delta) = choice.get("delta") {
            // 1. Native structured reasoning fields (`reasoning_content` / `reasoning`)
            if let Some(reasoning) = delta
                .get("reasoning_content")
                .or_else(|| delta.get("reasoning"))
                .and_then(|v| v.as_str())
            {
                if !reasoning.is_empty() {
                    events.push(SseParsedEvent::ThinkingDelta {
                        text: reasoning.to_string(),
                    });
                }
            }

            // 2. Native omni_5 tool event pill (if emitted directly by radiance-omni)
            if let Some(ev) = delta.get("omni_tool_event") {
                let tool_name = ev
                    .get("tool")
                    .and_then(|v| v.as_str())
                    .unwrap_or("omni_tool")
                    .to_string();
                let (default_label, _) = plain_english_tool_label(&tool_name);
                let label = ev
                    .get("title")
                    .and_then(|v| v.as_str())
                    .unwrap_or(default_label)
                    .to_string();
                let summary = ev
                    .get("summary")
                    .and_then(|v| v.as_str())
                    .unwrap_or(default_label)
                    .to_string();
                let duration_ms = ev.get("duration_ms").and_then(|v| v.as_u64());
                let detail = ev
                    .get("detail")
                    .and_then(|v| v.as_str())
                    .map(str::to_string);
                self.next_pill_seq += 1;
                events.push(SseParsedEvent::OmniToolPill {
                    pill: ToolPillLog {
                        id: format!("omni-{}-{}", tool_name, self.next_pill_seq),
                        tool_name,
                        label,
                        summary,
                        detail,
                        duration_ms,
                        status: "done".into(),
                    },
                });
            }

            // 3. OpenAI-compatible incremental `tool_calls`
            if let Some(tool_calls) = delta.get("tool_calls").and_then(|v| v.as_array()) {
                for tc in tool_calls {
                    let idx = tc.get("index").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                    let explicit_id = tc.get("id").and_then(|v| v.as_str()).map(str::to_string);
                    let func = tc.get("function");
                    let fn_name = func
                        .and_then(|f| f.get("name"))
                        .and_then(|v| v.as_str())
                        .map(str::to_string);
                    let args_delta = func
                        .and_then(|f| f.get("arguments"))
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string();

                    let (call_id, resolved_name, emit_pill_now) =
                        self.resolve_tool_slot(idx, explicit_id, fn_name);
                    if emit_pill_now {
                        if let Some(ref name) = resolved_name {
                            let (label, _) = plain_english_tool_label(name);
                            events.push(SseParsedEvent::OmniToolPill {
                                pill: ToolPillLog {
                                    id: call_id.clone(),
                                    tool_name: name.clone(),
                                    label: label.to_string(),
                                    summary: label.to_string(),
                                    detail: None,
                                    duration_ms: None,
                                    status: "running".into(),
                                },
                            });
                        }
                    }

                    events.push(SseParsedEvent::ToolCallDelta {
                        id: call_id,
                        name: resolved_name,
                        arguments_delta: args_delta,
                        done: false,
                    });
                }
            }

            // 4. Content with inline `<think>...</think>` tag splitting
            if let Some(content) = delta.get("content").and_then(|v| v.as_str()) {
                if !content.is_empty() {
                    self.split_think_tags(content, events);
                }
            }
        }

        if let Some(reason) = choice.get("finish_reason").and_then(|v| v.as_str()) {
            if reason == "tool_calls" {
                for (_, id, name, pill_emitted) in self.active_tool_ids.drain(..) {
                    events.push(SseParsedEvent::ToolCallDelta {
                        id: id.clone(),
                        name: if name.is_empty() { None } else { Some(name.clone()) },
                        arguments_delta: String::new(),
                        done: true,
                    });
                    if pill_emitted && name.starts_with("omni_") {
                        let (label, _) = plain_english_tool_label(&name);
                        events.push(SseParsedEvent::OmniToolPill {
                            pill: ToolPillLog {
                                id,
                                tool_name: name,
                                label: label.to_string(),
                                summary: label.to_string(),
                                detail: None,
                                duration_ms: None,
                                status: "done".into(),
                            },
                        });
                    }
                }
            }
            self.flush_tag_carry(events);
            if !self.done_emitted {
                self.done_emitted = true;
                events.push(SseParsedEvent::Done {
                    finish_reason: Some(reason.to_string()),
                });
            }
        }
    }

    fn resolve_tool_slot(
        &mut self,
        index: usize,
        explicit_id: Option<String>,
        explicit_name: Option<String>,
    ) -> (String, Option<String>, bool) {
        if let Some(entry) = self
            .active_tool_ids
            .iter_mut()
            .find(|(i, _, _, _)| *i == index)
        {
            if let Some(id) = explicit_id {
                entry.1 = id;
            }
            let mut emit_now = false;
            if let Some(ref name) = explicit_name {
                entry.2 = name.clone();
                if name.starts_with("omni_") && !entry.3 {
                    entry.3 = true;
                    emit_now = true;
                }
            }
            return (entry.1.clone(), explicit_name, emit_now);
        }
        let id = explicit_id.unwrap_or_else(|| format!("call_{index}"));
        let name_store = explicit_name.clone().unwrap_or_default();
        let emit_now = name_store.starts_with("omni_");
        self.active_tool_ids
            .push((index, id.clone(), name_store, emit_now));
        (id, explicit_name, emit_now)
    }

    fn split_think_tags(&mut self, incoming: &str, events: &mut Vec<SseParsedEvent>) {
        const OPEN_TAG: &str = "<think>";
        const CLOSE_TAG: &str = "</think>";

        let mut buf = std::mem::take(&mut self.tag_carry);
        buf.push_str(incoming);

        loop {
            let target = if self.in_think_tag { CLOSE_TAG } else { OPEN_TAG };
            if let Some(pos) = buf.find(target) {
                let before = &buf[..pos];
                if !before.is_empty() {
                    if self.in_think_tag {
                        events.push(SseParsedEvent::ThinkingDelta {
                            text: before.to_string(),
                        });
                    } else {
                        events.push(SseParsedEvent::ContentDelta {
                            text: before.to_string(),
                        });
                    }
                }
                buf.drain(..pos + target.len());
                self.in_think_tag = !self.in_think_tag;
            } else {
                let keep = longest_tag_prefix_suffix(&buf, target);
                let emit_len = buf.len() - keep;
                if emit_len > 0 {
                    let emit = &buf[..emit_len];
                    if self.in_think_tag {
                        events.push(SseParsedEvent::ThinkingDelta {
                            text: emit.to_string(),
                        });
                    } else {
                        events.push(SseParsedEvent::ContentDelta {
                            text: emit.to_string(),
                        });
                    }
                }
                self.tag_carry = buf[emit_len..].to_string();
                break;
            }
        }
    }

    fn flush_tag_carry(&mut self, events: &mut Vec<SseParsedEvent>) {
        if !self.tag_carry.is_empty() {
            let carry = std::mem::take(&mut self.tag_carry);
            if self.in_think_tag {
                events.push(SseParsedEvent::ThinkingDelta { text: carry });
            } else {
                events.push(SseParsedEvent::ContentDelta { text: carry });
            }
        }
    }
}

fn longest_tag_prefix_suffix(buf: &str, tag: &str) -> usize {
    let max_check = buf.len().min(tag.len().saturating_sub(1));
    for len in (1..=max_check).rev() {
        if buf.is_char_boundary(buf.len() - len) && buf.ends_with(&tag[..len]) {
            return len;
        }
    }
    0
}

pub fn build_chat_request_body(req: &ChatStreamRequest) -> Value {
    let mut body = json!({
        "model": req.model,
        "messages": req.messages,
        "stream": true,
        "reasoning_effort": req.thinking_level.to_reasoning_effort(),
    });
    if !req.control_vector.trim().is_empty() {
        body["control_vector"] = Value::String(req.control_vector.clone());
    }
    body
}

/// Streams `/v1/chat/completions` through `reqwest`, wiring cancellation to the L05
/// `CancellationToken`, preserving multi-byte UTF-8 across chunks, and fencing every
/// arriving chunk against `SteeringCoordinator`. Returns the final `RunState`.
pub async fn stream_chat_completion<F>(
    client: &reqwest::Client,
    coordinator: Arc<SteeringCoordinator>,
    req: ChatStreamRequest,
    cancel_token: CancellationToken,
    mut on_event: F,
) -> CoreResult<RunState>
where
    F: FnMut(SseParsedEvent),
{
    let url = format!("{}/v1/chat/completions", req.base_url.trim_end_matches('/'));
    let mut http_req = client
        .post(&url)
        .header("Accept", "text/event-stream")
        .json(&build_chat_request_body(&req));
    if let Some(ref token) = req.bearer_token {
        if !token.trim().is_empty() {
            http_req = http_req.bearer_auth(token.trim());
        }
    }

    let response = tokio::select! {
        _ = cancel_token.cancelled() => return Ok(RunState::Interrupted),
        res = http_req.send() => match res {
            Ok(r) => r,
            Err(e) => {
                let _ = coordinator.fail_run(&req.run_id);
                return Err(e.into());
            }
        },
    };

    if !response.status().is_success() {
        let status = response.status();
        let body = response.text().await.unwrap_or_default();
        let _ = coordinator.fail_run(&req.run_id);
        return Err(CoreError::Engine(format!(
            "engine returned HTTP {}: {}",
            status.as_u16(),
            body.chars().take(240).collect::<String>()
        )));
    }

    let mut parser = SseStreamParser::new();
    let mut byte_stream = response.bytes_stream();

    loop {
        let next_item = tokio::select! {
            biased;
            _ = cancel_token.cancelled() => break,
            item = byte_stream.next() => item,
        };
        let Some(chunk_res) = next_item else {
            break;
        };
        let bytes = match chunk_res {
            Ok(b) => b,
            Err(e) => {
                let _ = coordinator.fail_run(&req.run_id);
                return Err(e.into());
            }
        };
        for ev in parser.feed_bytes(&bytes) {
            if apply_event_through_l05(&coordinator, &req, &ev)? {
                on_event(ev);
            }
        }
    }

    if cancel_token.is_cancelled() {
        Ok(RunState::Interrupted)
    } else {
        for ev in parser.finish() {
            if apply_event_through_l05(&coordinator, &req, &ev)? {
                on_event(ev);
            }
        }
        coordinator.finish_run(&req.run_id)
    }
}

fn apply_event_through_l05(
    coordinator: &SteeringCoordinator,
    req: &ChatStreamRequest,
    ev: &SseParsedEvent,
) -> CoreResult<bool> {
    let verdict = match ev {
        SseParsedEvent::ContentDelta { text } => coordinator.record_chunk(
            &req.run_id,
            req.context_revision,
            Some(text.as_str()),
            None,
            None,
        )?,
        SseParsedEvent::ThinkingDelta { text } => coordinator.record_chunk(
            &req.run_id,
            req.context_revision,
            None,
            Some(text.as_str()),
            None,
        )?,
        SseParsedEvent::ToolCallDelta {
            id,
            name,
            arguments_delta,
            done,
        } => coordinator.record_chunk(
            &req.run_id,
            req.context_revision,
            None,
            None,
            Some(ToolCallDelta {
                id: id.clone(),
                name: name.clone(),
                arguments_delta: arguments_delta.clone(),
                done: *done,
            }),
        )?,
        SseParsedEvent::OmniToolPill { .. }
        | SseParsedEvent::Done { .. }
        | SseParsedEvent::ParseWarning { .. } => {
            let gate = coordinator.gate(&req.conversation_id)?;
            if gate.context_revision != req.context_revision
                || gate.current_run_id.as_deref() != Some(&req.run_id)
            {
                return Ok(false);
            }
            return Ok(true);
        }
    };

    Ok(matches!(verdict, ChunkVerdict::Applied { .. }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sse_parser_preserves_split_multibyte_utf8_characters() {
        let mut parser = SseStreamParser::new();
        // German prose with umlauts & eszett split right in the middle of a 2-byte UTF-8 char
        let frame = "data: {\"choices\":[{\"delta\":{\"content\":\"Grüß Gott — schön!\"}}]}\n\n";
        let raw = frame.as_bytes();
        // Find the first byte of 'ü' (0xC3 0xBC) and split right between the two bytes
        let split_at = raw.windows(2).position(|w| w == [0xC3, 0xBC]).unwrap() + 1;

        let mut events = parser.feed_bytes(&raw[..split_at]);
        events.extend(parser.feed_bytes(&raw[split_at..]));
        events.extend(parser.finish());

        let text: String = events
            .iter()
            .filter_map(|e| match e {
                SseParsedEvent::ContentDelta { text } => Some(text.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(text, "Grüß Gott — schön!");
        assert!(!text.contains('\u{FFFD}'));
    }

    #[test]
    fn sse_parser_handles_split_think_tags_tool_calls_unique_pill_ids_and_malformed_chunks() {
        let mut parser = SseStreamParser::new();

        let c1 = concat!(
            ": keep-alive\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\"<thi\"}}]}\n\n",
            "data: {not-valid-json\n\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\"nk>Step 1</thi\"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\"nk>Final answer\"}}]}\n\n"
        );
        let evs1 = parser.feed_chunk(c1);

        assert!(evs1
            .iter()
            .any(|e| matches!(e, SseParsedEvent::ParseWarning { .. })));

        let thinking: String = evs1
            .iter()
            .filter_map(|e| match e {
                SseParsedEvent::ThinkingDelta { text } => Some(text.as_str()),
                _ => None,
            })
            .collect();
        let content: String = evs1
            .iter()
            .filter_map(|e| match e {
                SseParsedEvent::ContentDelta { text } => Some(text.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(thinking, "Step 1");
        assert_eq!(content, "Final answer");

        // Two omni_tool_event chunks across separate feed_chunk calls must get unique pill IDs
        let p1 = parser.feed_chunk(
            "data: {\"choices\":[{\"delta\":{\"omni_tool_event\":{\"tool\":\"omni_kb_search\",\"summary\":\"Query 1\",\"duration_ms\":10}}}]}\n\n",
        );
        let p2 = parser.feed_chunk(
            "data: {\"choices\":[{\"delta\":{\"omni_tool_event\":{\"tool\":\"omni_kb_search\",\"summary\":\"Query 2\",\"duration_ms\":12}}}]}\n\n",
        );
        let id1 = match &p1[0] {
            SseParsedEvent::OmniToolPill { pill } => pill.id.clone(),
            _ => panic!("expected pill"),
        };
        let id2 = match &p2[0] {
            SseParsedEvent::OmniToolPill { pill } => pill.id.clone(),
            _ => panic!("expected pill"),
        };
        assert_ne!(id1, id2);

        // Single-chunk tool call with arguments + finish_reason + [DONE] (deduplicated Done)
        let c2 = concat!(
            "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"function\":{\"name\":\"omni_math\",\"arguments\":\"{\\\"expr\\\":\\\"6*7\\\"}\"}}]}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n\n",
            "data: [DONE]\n\n"
        );
        let evs2 = parser.feed_chunk(c2);
        assert!(evs2.iter().any(|e| matches!(
            e,
            SseParsedEvent::OmniToolPill { pill } if pill.label == "Calculated result" && pill.status == "done"
        )));
        let done_count = evs2
            .iter()
            .filter(|e| matches!(e, SseParsedEvent::Done { .. }))
            .count();
        assert_eq!(done_count, 1);
    }

    #[test]
    fn request_body_sets_stream_control_vector_and_reasoning_effort() {
        let req = ChatStreamRequest {
            base_url: "http://127.0.0.1:8002".into(),
            bearer_token: None,
            model: "muse-glimmer-1.5-30b".into(),
            messages: vec![ChatMessageParam {
                role: "user".into(),
                content: Value::String("Hello".into()),
            }],
            control_vector: "prose_de".into(),
            thinking_level: ThinkingLevel::Off,
            conversation_id: "c1".into(),
            run_id: "run-1".into(),
            context_revision: 1,
        };
        let body = build_chat_request_body(&req);
        assert_eq!(body["stream"], Value::Bool(true));
        assert_eq!(body["control_vector"], Value::String("prose_de".into()));
        assert_eq!(body["reasoning_effort"], Value::String("none".into()));
    }
}
