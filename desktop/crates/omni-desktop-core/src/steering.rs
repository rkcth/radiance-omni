use crate::{CoreError, CoreResult};
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::sync::Mutex;
use tokio_util::sync::CancellationToken;

pub const MAX_LATE_RESULTS_STORED: usize = 50;
pub const LATE_PREVIEW_MAX_CHARS: usize = 200;

/// NimbleNewt L05 hold modes:
/// - `FinishAndHold`: let the active response finish settling, then admit no tool effects until released.
/// - `Cancel`: cut generation immediately and withdraw/drop unadmitted tool calls.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HoldMode {
    FinishAndHold,
    Cancel,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HoldState {
    pub mode: HoldMode,
    pub reason: String,
    pub at: DateTime<Utc>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RunState {
    Streaming,
    Finished,
    Held,
    Interrupted,
    Failed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CallState {
    Partial,
    Complete,
    Held,
    Admitted,
    Dropped,
    Withdrawn,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LifecycleIntent {
    Running,
    Pausing,
    Stopping,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ObservedState {
    Running,
    Pausing,
    Paused,
    Stopping,
    Stopped,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InterruptionKind {
    Cancelled,
    Corrected,
    Superseded,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Interruption {
    pub kind: InterruptionKind,
    pub reason: String,
    pub at: DateTime<Utc>,
    pub at_chunk: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCallRecord {
    pub id: String,
    pub name: String,
    pub args: String,
    pub state: CallState,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LateResultKind {
    Text,
    ToolCall,
    Completion,
}

/// Fenced late arrival after a run was interrupted or superseded by a newer contextRevision.
/// Never applied to transcript or disk; kept only as a digest and short preview.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LateResult {
    pub kind: LateResultKind,
    pub seq: Option<u64>,
    pub bytes: usize,
    pub digest: String,
    pub preview: Option<String>,
    pub tool_call_id: Option<String>,
    pub at: DateTime<Utc>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GateBody {
    pub conversation_id: String,
    /// Monotonically increasing context revision; steering/correction bumps it so older runs are fenced.
    pub context_revision: u64,
    pub runs: u64,
    pub current_run_id: Option<String>,
    pub hold: Option<HoldState>,
    pub corrections: u64,
    pub intent: LifecycleIntent,
    pub observed: ObservedState,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunBody {
    pub run_id: String,
    pub conversation_id: String,
    pub number: u64,
    pub context_revision: u64,
    pub state: RunState,
    pub text: String,
    pub thinking: String,
    pub chunks: u64,
    pub tool_calls: Vec<ToolCallRecord>,
    pub interrupted: Option<Interruption>,
    pub late: Vec<LateResult>,
    pub late_count: u64,
    pub sealed: bool,
    pub parent_run_id: Option<String>,
    pub children: Vec<String>,
    pub started_at: DateTime<Utc>,
    pub finished_at: Option<DateTime<Utc>>,
}

#[derive(Debug, Clone)]
pub struct RunHandle {
    pub run_id: String,
    pub conversation_id: String,
    pub context_revision: u64,
    pub cancel_token: CancellationToken,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCallDelta {
    pub id: String,
    pub name: Option<String>,
    pub arguments_delta: String,
    pub done: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "verdict", rename_all = "snake_case")]
pub enum ChunkVerdict {
    Applied { chunks: u64 },
    FencedLate { late: LateResult },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SteerOutcome {
    pub conversation_id: String,
    pub previous_run_id: Option<String>,
    pub new_context_revision: u64,
    pub preserved_partial_text: String,
    pub stopped_runs_order: Vec<String>,
}

struct CoordinatorInner {
    gates: HashMap<String, GateBody>,
    runs: HashMap<String, RunBody>,
    tokens: HashMap<String, CancellationToken>,
}

/// Native Rust port of NimbleNewt L05 generation interruption, revision-bound late-result fencing,
/// `finish_and_hold` pause/resume, mid-flight just-type-to-steer, and sealed deepest-first stop.
pub struct SteeringCoordinator {
    inner: Mutex<CoordinatorInner>,
}

impl Default for SteeringCoordinator {
    fn default() -> Self {
        Self::new()
    }
}

impl SteeringCoordinator {
    pub fn new() -> Self {
        Self {
            inner: Mutex::new(CoordinatorInner {
                gates: HashMap::new(),
                runs: HashMap::new(),
                tokens: HashMap::new(),
            }),
        }
    }

    pub fn gate(&self, conversation_id: &str) -> CoreResult<GateBody> {
        let mut inner = self.lock()?;
        Ok(ensure_gate(&mut inner, conversation_id).clone())
    }

    pub fn run(&self, run_id: &str) -> CoreResult<Option<RunBody>> {
        let inner = self.lock()?;
        Ok(inner.runs.get(run_id).cloned())
    }

    /// Begins a generation bound to `expected_revision` (or the gate's current revision if `None`).
    /// Refuses if the conversation is currently held, if `expected_revision` is stale, or on
    /// same-conversation self-parenting.
    pub fn begin_run(
        &self,
        conversation_id: &str,
        expected_revision: Option<u64>,
        parent_run_id: Option<&str>,
    ) -> CoreResult<RunHandle> {
        let mut inner = self.lock()?;
        if let Some(parent_id) = parent_run_id {
            let parent = inner.runs.get(parent_id).ok_or_else(|| {
                CoreError::SteeringRefused {
                    reason: "missing_parent".into(),
                    message: format!("parent run {parent_id} not found"),
                }
            })?;
            if parent.conversation_id == conversation_id {
                return Err(CoreError::SteeringRefused {
                    reason: "self_parent".into(),
                    message: "a child run must belong to a separate conversation from its parent".into(),
                });
            }
            if parent.sealed || parent.state != RunState::Streaming {
                return Err(CoreError::SteeringRefused {
                    reason: "sealed".into(),
                    message: format!("parent run {parent_id} is sealed against new children"),
                });
            }
        }

        let (number, revision, prev_run_id) = {
            let gate = ensure_gate(&mut inner, conversation_id);
            if let Some(hold) = &gate.hold {
                return Err(CoreError::SteeringRefused {
                    reason: "held".into(),
                    message: format!(
                        "conversation is held ({:?}: {}); release hold before starting a new run",
                        hold.mode, hold.reason
                    ),
                });
            }
            let bound = expected_revision.unwrap_or(gate.context_revision);
            if bound != gate.context_revision {
                return Err(CoreError::SteeringRefused {
                    reason: "stale".into(),
                    message: format!(
                        "contextRevision {bound} is stale (current is {})",
                        gate.context_revision
                    ),
                });
            }
            let prev = gate.current_run_id.clone();
            gate.runs += 1;
            let num = gate.runs;
            let run_id = format!("run-{conversation_id}-{num:06}");
            gate.current_run_id = Some(run_id);
            gate.intent = LifecycleIntent::Running;
            gate.observed = ObservedState::Running;
            (num, bound, prev)
        };

        let now = Utc::now();
        if let Some(prev_id) = prev_run_id {
            let _ = cut_run_tree(
                &mut inner,
                &prev_id,
                InterruptionKind::Superseded,
                &format!("superseded by run {number}"),
                now,
            );
            // Restore Running state on the new run's own gate after superseding previous run.
            if let Some(gate) = inner.gates.get_mut(conversation_id) {
                gate.observed = ObservedState::Running;
            }
        }

        let run_id = format!("run-{conversation_id}-{number:06}");
        let token = CancellationToken::new();
        let body = RunBody {
            run_id: run_id.clone(),
            conversation_id: conversation_id.to_string(),
            number,
            context_revision: revision,
            state: RunState::Streaming,
            text: String::new(),
            thinking: String::new(),
            chunks: 0,
            tool_calls: Vec::new(),
            interrupted: None,
            late: Vec::new(),
            late_count: 0,
            sealed: false,
            parent_run_id: parent_run_id.map(str::to_string),
            children: Vec::new(),
            started_at: now,
            finished_at: None,
        };
        inner.runs.insert(run_id.clone(), body);
        inner.tokens.insert(run_id.clone(), token.clone());
        if let Some(parent_id) = parent_run_id {
            if let Some(parent) = inner.runs.get_mut(parent_id) {
                parent.children.push(run_id.clone());
            }
        }

        Ok(RunHandle {
            run_id,
            conversation_id: conversation_id.to_string(),
            context_revision: revision,
            cancel_token: token,
        })
    }

    /// Records a streaming text/thinking/tool-call chunk against a run.
    /// If the run was interrupted, failed, or bound to a stale `contextRevision`, the chunk is
    /// fenced as a `LateResult` digest and NEVER mutates active text or tool calls.
    pub fn record_chunk(
        &self,
        run_id: &str,
        expected_revision: u64,
        text_delta: Option<&str>,
        thinking_delta: Option<&str>,
        tool_delta: Option<ToolCallDelta>,
    ) -> CoreResult<ChunkVerdict> {
        let mut inner = self.lock()?;
        let conv_id = inner
            .runs
            .get(run_id)
            .ok_or_else(|| CoreError::SteeringRefused {
                reason: "unknown_run".into(),
                message: format!("run {run_id} not found"),
            })?
            .conversation_id
            .clone();

        let (current_rev, is_current_run) = {
            let gate = ensure_gate(&mut inner, &conv_id);
            (
                gate.context_revision,
                gate.current_run_id.as_deref() == Some(run_id),
            )
        };

        let run = inner.runs.get_mut(run_id).unwrap();
        let is_stale = expected_revision != current_rev
            || run.context_revision != current_rev
            || !is_current_run
            || run.state != RunState::Streaming;

        if is_stale {
            let payload_text = text_delta
                .or(thinking_delta)
                .map(str::to_string)
                .or_else(|| tool_delta.as_ref().map(|t| t.arguments_delta.clone()))
                .unwrap_or_default();
            let kind = if tool_delta.is_some() {
                LateResultKind::ToolCall
            } else {
                LateResultKind::Text
            };
            let late = build_late_result(
                kind,
                Some(run.chunks + 1),
                &payload_text,
                tool_delta.as_ref().map(|t| t.id.clone()),
                Utc::now(),
            );
            push_late(run, late.clone());
            return Ok(ChunkVerdict::FencedLate { late });
        }

        if let Some(t) = text_delta {
            run.text.push_str(t);
        }
        if let Some(th) = thinking_delta {
            run.thinking.push_str(th);
        }
        if let Some(td) = tool_delta {
            if let Some(existing) = run.tool_calls.iter_mut().find(|c| c.id == td.id) {
                if let Some(name) = td.name {
                    existing.name = name;
                }
                existing.args.push_str(&td.arguments_delta);
                if td.done {
                    existing.state = if is_valid_json_object(&existing.args) {
                        CallState::Complete
                    } else {
                        CallState::Dropped
                    };
                }
            } else {
                let state = if td.done {
                    if is_valid_json_object(&td.arguments_delta) {
                        CallState::Complete
                    } else {
                        CallState::Dropped
                    }
                } else {
                    CallState::Partial
                };
                run.tool_calls.push(ToolCallRecord {
                    id: td.id,
                    name: td.name.unwrap_or_default(),
                    args: td.arguments_delta,
                    state,
                });
            }
        }
        run.chunks += 1;
        Ok(ChunkVerdict::Applied { chunks: run.chunks })
    }

    /// Completes a streaming run. Under `HoldMode::FinishAndHold`, the run transitions cleanly
    /// to `RunState::Held` and all complete tool calls become `CallState::Held` (not admitted!).
    pub fn finish_run(&self, run_id: &str) -> CoreResult<RunState> {
        let mut inner = self.lock()?;
        let conv_id = inner
            .runs
            .get(run_id)
            .ok_or_else(|| CoreError::SteeringRefused {
                reason: "unknown_run".into(),
                message: format!("run {run_id} not found"),
            })?
            .conversation_id
            .clone();

        let (is_finish_and_hold, current_rev) = {
            let gate = ensure_gate(&mut inner, &conv_id);
            let fh = matches!(
                gate.hold.as_ref().map(|h| h.mode),
                Some(HoldMode::FinishAndHold)
            );
            (fh, gate.context_revision)
        };

        let now = Utc::now();
        let final_state = {
            let run = inner.runs.get_mut(run_id).unwrap();
            if run.state != RunState::Streaming || run.context_revision != current_rev {
                let late = build_late_result(LateResultKind::Completion, None, "finish", None, now);
                push_late(run, late);
                return Ok(run.state);
            }
            for tc in &mut run.tool_calls {
                if tc.state == CallState::Partial {
                    tc.state = CallState::Dropped;
                } else if tc.state == CallState::Complete && is_finish_and_hold {
                    tc.state = CallState::Held;
                }
            }
            run.finished_at = Some(now);
            run.state = if is_finish_and_hold {
                RunState::Held
            } else {
                RunState::Finished
            };
            run.state
        };

        if let Some(gate) = inner.gates.get_mut(&conv_id) {
            gate.observed = if final_state == RunState::Held {
                ObservedState::Paused
            } else {
                ObservedState::Stopped
            };
        }
        Ok(final_state)
    }

    /// Marks an active run as failed cleanly so the gate never remains stuck in `Streaming`.
    pub fn fail_run(&self, run_id: &str) -> CoreResult<()> {
        let mut inner = self.lock()?;
        let Some(conv_id) = inner.runs.get(run_id).map(|r| r.conversation_id.clone()) else {
            return Ok(());
        };
        if let Some(tok) = inner.tokens.get(run_id) {
            tok.cancel();
        }
        if let Some(run) = inner.runs.get_mut(run_id) {
            if run.state == RunState::Streaming {
                for tc in &mut run.tool_calls {
                    if tc.state == CallState::Partial {
                        tc.state = CallState::Dropped;
                    } else if tc.state == CallState::Complete {
                        tc.state = CallState::Withdrawn;
                    }
                }
                run.state = RunState::Failed;
                run.finished_at = Some(Utc::now());
            }
        }
        if let Some(gate) = inner.gates.get_mut(&conv_id) {
            if gate.current_run_id.as_deref() == Some(run_id) {
                gate.observed = ObservedState::Stopped;
            }
        }
        Ok(())
    }

    /// Places a hold on the conversation:
    /// - `HoldMode::FinishAndHold`: sets intent=`Pausing` if actively streaming (else `Paused` immediately).
    /// - `HoldMode::Cancel`: immediately cuts the active run tree deepest-first and withdraws unadmitted calls.
    pub fn hold(
        &self,
        conversation_id: &str,
        mode: HoldMode,
        reason: &str,
    ) -> CoreResult<Vec<String>> {
        let mut inner = self.lock()?;
        let now = Utc::now();
        let current_run_id = ensure_gate(&mut inner, conversation_id)
            .current_run_id
            .clone();
        let is_actively_streaming = current_run_id
            .as_deref()
            .and_then(|id| inner.runs.get(id))
            .is_some_and(|r| r.state == RunState::Streaming);

        {
            let gate = ensure_gate(&mut inner, conversation_id);
            gate.hold = Some(HoldState {
                mode,
                reason: reason.to_string(),
                at: now,
            });
            match mode {
                HoldMode::FinishAndHold => {
                    gate.intent = LifecycleIntent::Pausing;
                    gate.observed = if is_actively_streaming {
                        ObservedState::Pausing
                    } else {
                        ObservedState::Paused
                    };
                }
                HoldMode::Cancel => {
                    gate.intent = LifecycleIntent::Stopping;
                    gate.observed = ObservedState::Stopping;
                }
            }
        }

        let mut stopped = Vec::new();
        if mode == HoldMode::Cancel {
            if let Some(run_id) = current_run_id {
                stopped = cut_run_tree(
                    &mut inner,
                    &run_id,
                    InterruptionKind::Cancelled,
                    reason,
                    now,
                );
            }
            if let Some(gate) = inner.gates.get_mut(conversation_id) {
                gate.observed = ObservedState::Stopped;
            }
        }
        Ok(stopped)
    }

    /// Releases an active hold (`FinishAndHold` or `Cancel`), transitioning any held tool calls
    /// on the current run back to `CallState::Complete` for explicit readmission.
    pub fn release_hold(&self, conversation_id: &str) -> CoreResult<GateBody> {
        let mut inner = self.lock()?;
        let current_run_id = {
            let gate = ensure_gate(&mut inner, conversation_id);
            gate.hold = None;
            gate.intent = LifecycleIntent::Running;
            gate.observed = ObservedState::Stopped;
            gate.current_run_id.clone()
        };
        if let Some(run_id) = current_run_id {
            if let Some(run) = inner.runs.get_mut(&run_id) {
                if run.state == RunState::Held {
                    for tc in &mut run.tool_calls {
                        if tc.state == CallState::Held {
                            tc.state = CallState::Complete;
                        }
                    }
                    run.state = RunState::Finished;
                }
            }
        }
        Ok(ensure_gate(&mut inner, conversation_id).clone())
    }

    /// Admits a complete tool call ONLY if the conversation is not held, the run is current at
    /// the current `contextRevision`, and the call is `Complete`.
    pub fn admit_tool_call(&self, run_id: &str, call_id: &str) -> CoreResult<()> {
        let mut inner = self.lock()?;
        let conv_id = inner
            .runs
            .get(run_id)
            .ok_or_else(|| CoreError::SteeringRefused {
                reason: "unknown_run".into(),
                message: format!("run {run_id} not found"),
            })?
            .conversation_id
            .clone();

        let (held, current_rev, is_current) = {
            let gate = ensure_gate(&mut inner, &conv_id);
            (
                gate.hold.is_some(),
                gate.context_revision,
                gate.current_run_id.as_deref() == Some(run_id),
            )
        };
        if held {
            return Err(CoreError::SteeringRefused {
                reason: "held".into(),
                message: "cannot admit tool call while conversation is held".into(),
            });
        }
        let run = inner.runs.get_mut(run_id).unwrap();
        if !is_current || run.context_revision != current_rev || run.state == RunState::Interrupted
        {
            return Err(CoreError::SteeringRefused {
                reason: "stale".into(),
                message: "cannot admit tool call from an interrupted or stale run".into(),
            });
        }
        let tc = run
            .tool_calls
            .iter_mut()
            .find(|c| c.id == call_id)
            .ok_or_else(|| CoreError::SteeringRefused {
                reason: "missing_call".into(),
                message: format!("tool call {call_id} not found"),
            })?;
        if tc.state != CallState::Complete {
            return Err(CoreError::SteeringRefused {
                reason: "incomplete".into(),
                message: format!("tool call {call_id} is in state {:?}, not complete", tc.state),
            });
        }
        tc.state = CallState::Admitted;
        Ok(())
    }

    /// Just-type-to-steer mid-flight: atomically bumps `contextRevision`, clears any transient hold,
    /// interrupts the active run tree deepest-first (preserving partial text without mangling
    /// conversation history), and returns the new `contextRevision` ready for the steered reply.
    pub fn steer_mid_flight(
        &self,
        conversation_id: &str,
        reason: &str,
    ) -> CoreResult<SteerOutcome> {
        let mut inner = self.lock()?;
        let now = Utc::now();
        let (prev_run_id, new_rev) = {
            let gate = ensure_gate(&mut inner, conversation_id);
            gate.context_revision += 1;
            gate.corrections += 1;
            gate.hold = None;
            gate.intent = LifecycleIntent::Running;
            gate.observed = ObservedState::Stopping;
            (gate.current_run_id.clone(), gate.context_revision)
        };

        let mut preserved_partial_text = String::new();
        let mut stopped_runs_order = Vec::new();
        if let Some(ref run_id) = prev_run_id {
            if let Some(r) = inner.runs.get(run_id) {
                preserved_partial_text = r.text.clone();
            }
            stopped_runs_order =
                cut_run_tree(&mut inner, run_id, InterruptionKind::Corrected, reason, now);
        }
        if let Some(gate) = inner.gates.get_mut(conversation_id) {
            gate.observed = ObservedState::Stopped;
        }
        Ok(SteerOutcome {
            conversation_id: conversation_id.to_string(),
            previous_run_id: prev_run_id,
            new_context_revision: new_rev,
            preserved_partial_text,
            stopped_runs_order,
        })
    }

    /// Stops a run and all its nested children deepest-first after sealing the subtree against new spawns.
    pub fn stop_deepest_first(&self, root_run_id: &str, reason: &str) -> CoreResult<Vec<String>> {
        let mut inner = self.lock()?;
        let order = cut_run_tree(
            &mut inner,
            root_run_id,
            InterruptionKind::Cancelled,
            reason,
            Utc::now(),
        );
        Ok(order)
    }

    fn lock(&self) -> CoreResult<std::sync::MutexGuard<'_, CoordinatorInner>> {
        self.inner
            .lock()
            .map_err(|_| CoreError::Engine("steering coordinator lock poisoned".into()))
    }
}

fn ensure_gate<'a>(inner: &'a mut CoordinatorInner, conversation_id: &str) -> &'a mut GateBody {
    inner
        .gates
        .entry(conversation_id.to_string())
        .or_insert_with(|| GateBody {
            conversation_id: conversation_id.to_string(),
            context_revision: 1,
            runs: 0,
            current_run_id: None,
            hold: None,
            corrections: 0,
            intent: LifecycleIntent::Running,
            observed: ObservedState::Stopped,
        })
}

/// Seals the entire subtree first so no child can spawn during teardown, then stops nodes deepest-first.
fn cut_run_tree(
    inner: &mut CoordinatorInner,
    root_run_id: &str,
    kind: InterruptionKind,
    reason: &str,
    now: DateTime<Utc>,
) -> Vec<String> {
    let mut visited = HashSet::new();
    let mut post_order = Vec::new();
    seal_and_collect_post_order(inner, root_run_id, &mut visited, &mut post_order);

    let mut stopped = Vec::new();
    let mut affected_convs = Vec::new();
    for id in post_order {
        if let Some(tok) = inner.tokens.get(&id) {
            tok.cancel();
        }
        if let Some(run) = inner.runs.get_mut(&id) {
            affected_convs.push(run.conversation_id.clone());
            if run.state == RunState::Streaming || run.state == RunState::Held {
                for tc in &mut run.tool_calls {
                    match tc.state {
                        CallState::Partial => tc.state = CallState::Dropped,
                        CallState::Complete | CallState::Held => tc.state = CallState::Withdrawn,
                        CallState::Admitted | CallState::Dropped | CallState::Withdrawn => {}
                    }
                }
                run.interrupted = Some(Interruption {
                    kind,
                    reason: reason.to_string(),
                    at: now,
                    at_chunk: run.chunks,
                });
                run.state = RunState::Interrupted;
                run.finished_at = Some(now);
            }
            stopped.push(id);
        }
    }
    for conv in affected_convs {
        if let Some(gate) = inner.gates.get_mut(&conv) {
            gate.observed = ObservedState::Stopped;
        }
    }
    stopped
}

fn seal_and_collect_post_order(
    inner: &mut CoordinatorInner,
    run_id: &str,
    visited: &mut HashSet<String>,
    out: &mut Vec<String>,
) {
    if !visited.insert(run_id.to_string()) {
        return;
    }
    let children = if let Some(run) = inner.runs.get_mut(run_id) {
        run.sealed = true;
        run.children.clone()
    } else {
        return;
    };
    for child in children {
        seal_and_collect_post_order(inner, &child, visited, out);
    }
    out.push(run_id.to_string());
}

fn is_valid_json_object(raw: &str) -> bool {
    matches!(
        serde_json::from_str::<serde_json::Value>(raw),
        Ok(serde_json::Value::Object(_))
    )
}

fn build_late_result(
    kind: LateResultKind,
    seq: Option<u64>,
    payload: &str,
    tool_call_id: Option<String>,
    at: DateTime<Utc>,
) -> LateResult {
    let mut hasher = Sha256::new();
    hasher.update(payload.as_bytes());
    let digest = format!("sha256:{}", hex::encode(hasher.finalize()));
    let preview = if payload.is_empty() {
        None
    } else {
        Some(payload.chars().take(LATE_PREVIEW_MAX_CHARS).collect())
    };
    LateResult {
        kind,
        seq,
        bytes: payload.len(),
        digest,
        preview,
        tool_call_id,
        at,
    }
}

fn push_late(run: &mut RunBody, late: LateResult) {
    run.late_count += 1;
    if run.late.len() < MAX_LATE_RESULTS_STORED {
        run.late.push(late);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn context_revision_fences_late_results_after_mid_flight_steer() {
        let coord = SteeringCoordinator::new();
        let h1 = coord.begin_run("conv-1", Some(1), None).unwrap();
        assert_eq!(h1.context_revision, 1);

        let v = coord
            .record_chunk(&h1.run_id, 1, Some("Analyzing CSS "), None, None)
            .unwrap();
        assert!(matches!(v, ChunkVerdict::Applied { chunks: 1 }));

        coord
            .record_chunk(
                &h1.run_id,
                1,
                None,
                None,
                Some(ToolCallDelta {
                    id: "tc-partial".into(),
                    name: Some("omni_lua".into()),
                    arguments_delta: "{\"code\":".into(),
                    done: false,
                }),
            )
            .unwrap();
        coord
            .record_chunk(
                &h1.run_id,
                1,
                None,
                None,
                Some(ToolCallDelta {
                    id: "tc-complete".into(),
                    name: Some("omni_math".into()),
                    arguments_delta: "{\"expr\":\"2+2\"}".into(),
                    done: true,
                }),
            )
            .unwrap();

        let steer = coord
            .steer_mid_flight("conv-1", "Skip CSS, only inspect auth.py")
            .unwrap();
        assert_eq!(steer.new_context_revision, 2);
        assert_eq!(steer.preserved_partial_text, "Analyzing CSS ");
        assert!(h1.cancel_token.is_cancelled());

        let late_verdict = coord
            .record_chunk(&h1.run_id, 1, Some("stale trailing chunk"), None, None)
            .unwrap();
        assert!(matches!(late_verdict, ChunkVerdict::FencedLate { .. }));

        let old_run = coord.run(&h1.run_id).unwrap().unwrap();
        assert_eq!(old_run.state, RunState::Interrupted);
        assert_eq!(old_run.text, "Analyzing CSS ");
        assert_eq!(old_run.late_count, 1);
        assert_eq!(old_run.tool_calls[0].state, CallState::Dropped);
        assert_eq!(old_run.tool_calls[1].state, CallState::Withdrawn);

        assert!(coord.begin_run("conv-1", Some(1), None).is_err());
        let h2 = coord.begin_run("conv-1", Some(2), None).unwrap();
        assert_eq!(h2.context_revision, 2);
    }

    #[test]
    fn finish_and_hold_pauses_cleanly_and_allows_readmission_after_release() {
        let coord = SteeringCoordinator::new();
        let h = coord.begin_run("conv-2", None, None).unwrap();
        coord
            .record_chunk(
                &h.run_id,
                1,
                Some("Drafting plan"),
                None,
                Some(ToolCallDelta {
                    id: "tc-1".into(),
                    name: Some("omni_kb_search".into()),
                    arguments_delta: "{\"q\":\"rust\"}".into(),
                    done: true,
                }),
            )
            .unwrap();

        coord
            .hold("conv-2", HoldMode::FinishAndHold, "User clicked Pause")
            .unwrap();
        assert!(!h.cancel_token.is_cancelled());
        assert!(coord.admit_tool_call(&h.run_id, "tc-1").is_err());

        let state = coord.finish_run(&h.run_id).unwrap();
        assert_eq!(state, RunState::Held);
        let run = coord.run(&h.run_id).unwrap().unwrap();
        assert_eq!(run.tool_calls[0].state, CallState::Held);

        // New run is blocked while held; releasing hold transitions Held -> Complete so call can be admitted
        assert!(coord.begin_run("conv-2", None, None).is_err());
        coord.release_hold("conv-2").unwrap();
        assert!(coord.admit_tool_call(&h.run_id, "tc-1").is_ok());

        let h2 = coord.begin_run("conv-2", None, None).unwrap();
        assert_eq!(coord.run(&h2.run_id).unwrap().unwrap().number, 2);
    }

    #[test]
    fn deepest_first_sealed_stop_cancels_children_and_rejects_self_parent() {
        let coord = SteeringCoordinator::new();
        let root = coord.begin_run("conv-root", None, None).unwrap();
        // Same-conversation self-parenting must be refused
        assert!(coord
            .begin_run("conv-root", None, Some(&root.run_id))
            .is_err());

        let child = coord
            .begin_run("conv-child", None, Some(&root.run_id))
            .unwrap();
        let grandchild = coord
            .begin_run("conv-grandchild", None, Some(&child.run_id))
            .unwrap();

        let order = coord
            .stop_deepest_first(&root.run_id, "User hit Stop")
            .unwrap();
        assert_eq!(
            order,
            vec![
                grandchild.run_id.clone(),
                child.run_id.clone(),
                root.run_id.clone()
            ]
        );
        assert_eq!(
            coord.gate("conv-grandchild").unwrap().observed,
            ObservedState::Stopped
        );
        assert!(coord
            .begin_run("conv-late-child", None, Some(&root.run_id))
            .is_err());
    }
}
