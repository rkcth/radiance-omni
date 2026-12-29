use crate::{CoreError, CoreResult};
use chrono::Utc;
use rusqlite::{params, Connection, OptionalExtension};
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::sync::Mutex;
use uuid::Uuid;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolPillLog {
    pub id: String,
    pub tool_name: String,
    pub label: String,
    pub summary: String,
    pub detail: Option<String>,
    pub duration_ms: Option<u64>,
    pub status: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AttachmentRecord {
    pub id: String,
    pub conversation_id: String,
    pub message_id: Option<String>,
    pub filename: String,
    pub mime_type: String,
    pub kind: String,
    pub size_bytes: u64,
    pub excerpt_text: String,
    pub image_base64_preview: Option<String>,
    pub created_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MessageRecord {
    pub id: String,
    pub conversation_id: String,
    pub role: String,
    pub content: String,
    pub thinking: String,
    pub thinking_duration_ms: u64,
    pub tool_pills: Vec<ToolPillLog>,
    pub attachments: Vec<AttachmentRecord>,
    pub status: String,
    pub model_id: Option<String>,
    pub mode: Option<String>,
    pub thinking_level: Option<String>,
    pub context_revision: u64,
    pub created_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConversationSummary {
    pub id: String,
    pub title: String,
    pub model_id: Option<String>,
    pub mode: String,
    pub thinking_level: String,
    pub pinned: bool,
    pub created_at: String,
    pub updated_at: String,
    pub message_count: usize,
}

pub struct Database {
    conn: Mutex<Connection>,
}

impl Database {
    pub fn open(path: &Path) -> CoreResult<Self> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let conn = Connection::open(path)?;
        let db = Self {
            conn: Mutex::new(conn),
        };
        db.init_schema()?;
        Ok(db)
    }

    pub fn open_in_memory() -> CoreResult<Self> {
        let conn = Connection::open_in_memory()?;
        let db = Self {
            conn: Mutex::new(conn),
        };
        db.init_schema()?;
        Ok(db)
    }

    fn init_schema(&self) -> CoreResult<()> {
        let conn = self.lock()?;
        conn.execute_batch(
            "
            PRAGMA foreign_keys = ON;
            PRAGMA journal_mode = WAL;
            PRAGMA busy_timeout = 5000;

            CREATE TABLE IF NOT EXISTS conversations (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                model_id TEXT,
                mode TEXT NOT NULL DEFAULT 'auto',
                thinking_level TEXT NOT NULL DEFAULT 'normal',
                pinned INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS messages (
                id TEXT PRIMARY KEY,
                conversation_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL DEFAULT '',
                thinking TEXT NOT NULL DEFAULT '',
                thinking_duration_ms INTEGER NOT NULL DEFAULT 0,
                tool_pills_json TEXT NOT NULL DEFAULT '[]',
                status TEXT NOT NULL DEFAULT 'completed',
                model_id TEXT,
                mode TEXT,
                thinking_level TEXT,
                context_revision INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL,
                FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_messages_conv_created
                ON messages(conversation_id, created_at);

            CREATE TABLE IF NOT EXISTS attachments (
                id TEXT PRIMARY KEY,
                conversation_id TEXT NOT NULL,
                message_id TEXT,
                filename TEXT NOT NULL,
                mime_type TEXT NOT NULL,
                kind TEXT NOT NULL,
                size_bytes INTEGER NOT NULL DEFAULT 0,
                excerpt_text TEXT NOT NULL DEFAULT '',
                image_base64_preview TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE,
                FOREIGN KEY (message_id) REFERENCES messages(id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_attachments_msg
                ON attachments(message_id);

            CREATE TABLE IF NOT EXISTS preferences (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            ",
        )?;
        Ok(())
    }

    pub fn create_conversation(
        &self,
        title: &str,
        model_id: Option<&str>,
        mode: &str,
        thinking_level: &str,
    ) -> CoreResult<ConversationSummary> {
        let now = Utc::now().to_rfc3339();
        let id = Uuid::new_v4().to_string();
        let title_clean = if title.trim().is_empty() {
            "New Chat"
        } else {
            title.trim()
        };
        let conn = self.lock()?;
        conn.execute(
            "INSERT INTO conversations (id, title, model_id, mode, thinking_level, pinned, created_at, updated_at)
             VALUES (?1, ?2, ?3, ?4, ?5, 0, ?6, ?7)",
            params![id, title_clean, model_id, mode, thinking_level, now, now],
        )?;
        Ok(ConversationSummary {
            id,
            title: title_clean.to_string(),
            model_id: model_id.map(str::to_string),
            mode: mode.to_string(),
            thinking_level: thinking_level.to_string(),
            pinned: false,
            created_at: now.clone(),
            updated_at: now,
            message_count: 0,
        })
    }

    pub fn list_conversations(&self, query: Option<&str>) -> CoreResult<Vec<ConversationSummary>> {
        let conn = self.lock()?;
        let filter = query.and_then(|q| {
            let trimmed = q.trim().to_lowercase();
            if trimmed.is_empty() {
                None
            } else {
                Some(format!("%{}%", escape_like_pattern(&trimmed)))
            }
        });
        let mut stmt = conn.prepare(
            "SELECT c.id, c.title, c.model_id, c.mode, c.thinking_level, c.pinned,
                    c.created_at, c.updated_at,
                    (SELECT COUNT(*) FROM messages m WHERE m.conversation_id = c.id) AS msg_cnt
             FROM conversations c
             WHERE (?1 IS NULL
                    OR LOWER(c.title) LIKE ?1 ESCAPE '\\'
                    OR EXISTS (
                        SELECT 1 FROM messages m
                        WHERE m.conversation_id = c.id AND LOWER(m.content) LIKE ?1 ESCAPE '\\'
                    ))
             ORDER BY c.pinned DESC, c.updated_at DESC",
        )?;
        let rows = stmt.query_map(params![filter], |row| {
            Ok(ConversationSummary {
                id: row.get(0)?,
                title: row.get(1)?,
                model_id: row.get(2)?,
                mode: row.get(3)?,
                thinking_level: row.get(4)?,
                pinned: row.get::<_, i64>(5)? != 0,
                created_at: row.get(6)?,
                updated_at: row.get(7)?,
                message_count: row.get::<_, i64>(8)? as usize,
            })
        })?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        Ok(out)
    }

    pub fn rename_conversation(&self, id: &str, title: &str) -> CoreResult<()> {
        let now = Utc::now().to_rfc3339();
        let conn = self.lock()?;
        conn.execute(
            "UPDATE conversations SET title = ?1, updated_at = ?2 WHERE id = ?3",
            params![title.trim(), now, id],
        )?;
        Ok(())
    }

    pub fn delete_conversation(&self, id: &str) -> CoreResult<()> {
        let conn = self.lock()?;
        conn.execute("DELETE FROM conversations WHERE id = ?1", params![id])?;
        Ok(())
    }

    pub fn insert_message(&self, msg: &MessageRecord) -> CoreResult<()> {
        let pills_json = serde_json::to_string(&msg.tool_pills)?;
        let mut conn = self.lock()?;
        let tx = conn.transaction()?;
        tx.execute(
            "INSERT INTO messages (
                id, conversation_id, role, content, thinking, thinking_duration_ms,
                tool_pills_json, status, model_id, mode, thinking_level, context_revision, created_at
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13)",
            params![
                msg.id,
                msg.conversation_id,
                msg.role,
                msg.content,
                msg.thinking,
                msg.thinking_duration_ms as i64,
                pills_json,
                msg.status,
                msg.model_id,
                msg.mode,
                msg.thinking_level,
                msg.context_revision as i64,
                msg.created_at,
            ],
        )?;
        for att in &msg.attachments {
            tx.execute(
                "INSERT INTO attachments (
                    id, conversation_id, message_id, filename, mime_type, kind,
                    size_bytes, excerpt_text, image_base64_preview, created_at
                ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)",
                params![
                    att.id,
                    att.conversation_id,
                    Some(&msg.id),
                    att.filename,
                    att.mime_type,
                    att.kind,
                    att.size_bytes as i64,
                    att.excerpt_text,
                    att.image_base64_preview,
                    att.created_at,
                ],
            )?;
        }
        let now = Utc::now().to_rfc3339();
        tx.execute(
            "UPDATE conversations SET updated_at = ?1 WHERE id = ?2",
            params![now, msg.conversation_id],
        )?;
        tx.commit()?;
        Ok(())
    }

    pub fn update_message_output(
        &self,
        message_id: &str,
        content: &str,
        thinking: &str,
        thinking_duration_ms: u64,
        tool_pills: &[ToolPillLog],
        status: &str,
    ) -> CoreResult<()> {
        let pills_json = serde_json::to_string(tool_pills)?;
        let conn = self.lock()?;
        conn.execute(
            "UPDATE messages
             SET content = ?1, thinking = ?2, thinking_duration_ms = ?3,
                 tool_pills_json = ?4, status = ?5
             WHERE id = ?6",
            params![
                content,
                thinking,
                thinking_duration_ms as i64,
                pills_json,
                status,
                message_id,
            ],
        )?;
        Ok(())
    }

    /// Updates the latest streaming assistant message in a conversation with preserved partial
    /// text when mid-flight steering interrupts a turn synchronously before rebuilding context.
    pub fn flush_streaming_assistant_partial(
        &self,
        conversation_id: &str,
        partial_content: &str,
        status: &str,
    ) -> CoreResult<()> {
        let conn = self.lock()?;
        conn.execute(
            "UPDATE messages
             SET content = ?1, status = ?2
             WHERE id = (
                 SELECT id FROM messages
                 WHERE conversation_id = ?3 AND role = 'assistant' AND status = 'streaming'
                 ORDER BY rowid DESC LIMIT 1
             )",
            params![partial_content, status, conversation_id],
        )?;
        Ok(())
    }

    pub fn get_messages(&self, conversation_id: &str) -> CoreResult<Vec<MessageRecord>> {
        let conn = self.lock()?;
        let mut stmt = conn.prepare(
            "SELECT id, conversation_id, role, content, thinking, thinking_duration_ms,
                    tool_pills_json, status, model_id, mode, thinking_level, context_revision, created_at
             FROM messages
             WHERE conversation_id = ?1
             ORDER BY created_at ASC, rowid ASC",
        )?;
        let mut messages = Vec::new();
        let rows = stmt.query_map(params![conversation_id], |row| {
            let pills_raw: String = row.get(6)?;
            let tool_pills: Vec<ToolPillLog> =
                serde_json::from_str(&pills_raw).unwrap_or_default();
            Ok(MessageRecord {
                id: row.get(0)?,
                conversation_id: row.get(1)?,
                role: row.get(2)?,
                content: row.get(3)?,
                thinking: row.get(4)?,
                thinking_duration_ms: row.get::<_, i64>(5)? as u64,
                tool_pills,
                attachments: Vec::new(),
                status: row.get(7)?,
                model_id: row.get(8)?,
                mode: row.get(9)?,
                thinking_level: row.get(10)?,
                context_revision: row.get::<_, i64>(11)? as u64,
                created_at: row.get(12)?,
            })
        })?;
        for row in rows {
            messages.push(row?);
        }

        let mut att_stmt = conn.prepare(
            "SELECT id, conversation_id, message_id, filename, mime_type, kind,
                    size_bytes, excerpt_text, image_base64_preview, created_at
             FROM attachments
             WHERE conversation_id = ?1
             ORDER BY created_at ASC",
        )?;
        let atts = att_stmt.query_map(params![conversation_id], |row| {
            Ok(AttachmentRecord {
                id: row.get(0)?,
                conversation_id: row.get(1)?,
                message_id: row.get(2)?,
                filename: row.get(3)?,
                mime_type: row.get(4)?,
                kind: row.get(5)?,
                size_bytes: row.get::<_, i64>(6)? as u64,
                excerpt_text: row.get(7)?,
                image_base64_preview: row.get(8)?,
                created_at: row.get(9)?,
            })
        })?;
        for att in atts {
            let att = att?;
            if let Some(ref mid) = att.message_id {
                if let Some(m) = messages.iter_mut().find(|m| &m.id == mid) {
                    m.attachments.push(att);
                }
            }
        }
        Ok(messages)
    }

    pub fn set_preference(&self, key: &str, value: &str) -> CoreResult<()> {
        let now = Utc::now().to_rfc3339();
        let conn = self.lock()?;
        conn.execute(
            "INSERT INTO preferences (key, value, updated_at)
             VALUES (?1, ?2, ?3)
             ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at",
            params![key, value, now],
        )?;
        Ok(())
    }

    pub fn get_preference(&self, key: &str) -> CoreResult<Option<String>> {
        let conn = self.lock()?;
        let val = conn
            .query_row(
                "SELECT value FROM preferences WHERE key = ?1",
                params![key],
                |row| row.get(0),
            )
            .optional()?;
        Ok(val)
    }

    fn lock(&self) -> CoreResult<std::sync::MutexGuard<'_, Connection>> {
        self.conn
            .lock()
            .map_err(|_| CoreError::Config("sqlite lock poisoned".into()))
    }
}

fn escape_like_pattern(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        if matches!(ch, '\\' | '%' | '_') {
            out.push('\\');
        }
        out.push(ch);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sqlite_crud_messages_attachments_search_escaping_and_cascade() {
        let db = Database::open_in_memory().unwrap();
        let conv = db
            .create_conversation("Tax Bug 100% Investigation", Some("muse-1.5"), "auto", "normal")
            .unwrap();
        let _other = db
            .create_conversation("Tax Bug 1000 Investigation", Some("muse-1.5"), "auto", "normal")
            .unwrap();

        // Escaped LIKE query matches literal "100%" only, NOT "1000"
        let pct_hits = db.list_conversations(Some("100%")).unwrap();
        assert_eq!(pct_hits.len(), 1);
        assert_eq!(pct_hits[0].id, conv.id);

        let now = Utc::now().to_rfc3339();
        let user_msg = MessageRecord {
            id: Uuid::new_v4().to_string(),
            conversation_id: conv.id.clone(),
            role: "user".into(),
            content: "Check Q4_expenses.csv for double tax".into(),
            thinking: String::new(),
            thinking_duration_ms: 0,
            tool_pills: vec![],
            attachments: vec![AttachmentRecord {
                id: Uuid::new_v4().to_string(),
                conversation_id: conv.id.clone(),
                message_id: None,
                filename: "Q4_expenses.csv".into(),
                mime_type: "text/csv".into(),
                kind: "csv".into(),
                size_bytes: 1280,
                excerpt_text: "item,amount\nHosting,120.00".into(),
                image_base64_preview: None,
                created_at: now.clone(),
            }],
            status: "completed".into(),
            model_id: Some("muse-1.5".into()),
            mode: Some("auto".into()),
            thinking_level: Some("normal".into()),
            context_revision: 1,
            created_at: now.clone(),
        };
        db.insert_message(&user_msg).unwrap();

        let asst_id = Uuid::new_v4().to_string();
        let asst_msg = MessageRecord {
            id: asst_id.clone(),
            conversation_id: conv.id.clone(),
            role: "assistant".into(),
            content: "Initial".into(),
            thinking: "Checking CSV...".into(),
            thinking_duration_ms: 1200,
            tool_pills: vec![ToolPillLog {
                id: "pill-1".into(),
                tool_name: "omni_math".into(),
                label: "Calculated result".into(),
                summary: "Verified Q4 totals".into(),
                detail: Some("120.00 * 1.08 = 129.60".into()),
                duration_ms: Some(12),
                status: "done".into(),
            }],
            attachments: vec![],
            status: "streaming".into(),
            model_id: Some("muse-1.5".into()),
            mode: Some("auto".into()),
            thinking_level: Some("normal".into()),
            context_revision: 1,
            created_at: Utc::now().to_rfc3339(),
        };
        db.insert_message(&asst_msg).unwrap();

        db.update_message_output(
            &asst_id,
            "Found double tax on line 14.",
            "Checked formula carefully.",
            2450,
            &asst_msg.tool_pills,
            "completed",
        )
        .unwrap();

        let loaded = db.get_messages(&conv.id).unwrap();
        assert_eq!(loaded.len(), 2);
        assert_eq!(loaded[0].attachments.len(), 1);
        assert_eq!(loaded[0].attachments[0].filename, "Q4_expenses.csv");
        assert_eq!(loaded[1].content, "Found double tax on line 14.");
        assert_eq!(loaded[1].tool_pills[0].label, "Calculated result");

        // Preferences
        db.set_preference("active_mode", "prose_de").unwrap();
        assert_eq!(
            db.get_preference("active_mode").unwrap().as_deref(),
            Some("prose_de")
        );

        // Rename & cascade delete
        db.rename_conversation(&conv.id, "Q4 Tax Fix").unwrap();
        assert!(db
            .list_conversations(None)
            .unwrap()
            .iter()
            .any(|c| c.title == "Q4 Tax Fix"));
        db.delete_conversation(&conv.id).unwrap();
        assert!(db.get_messages(&conv.id).unwrap().is_empty());
    }
}
