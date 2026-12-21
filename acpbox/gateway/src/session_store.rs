//! Persistent archive of completed sessions for resume/load across gateway restarts.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::RwLock as StdRwLock;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use tracing::warn;

use crate::mcp::McpToolDef;
use crate::prompt::match_committed_prefix;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArchivedSessionMeta {
    pub acp_session_id: String,
    pub session_key: Option<String>,
    pub tools: Vec<McpToolDef>,
    pub committed_fingerprints: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_assistant_reasoning: Option<String>,
    pub current_model: String,
    pub cwd: String,
    pub last_active_ms: u64,
    pub archived_at_ms: u64,
}

pub struct SessionStore {
    root: PathBuf,
    entries: StdRwLock<HashMap<String, ArchivedSessionMeta>>,
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

fn validate_sid(acp_session_id: &str) -> Result<()> {
    if acp_session_id.is_empty() {
        bail!("acp_session_id must not be empty");
    }
    if acp_session_id.contains('/') || acp_session_id.contains('\\') {
        bail!("acp_session_id contains path separators");
    }
    if acp_session_id.contains('\0') {
        bail!("acp_session_id contains NUL byte");
    }
    if acp_session_id.contains("..") {
        bail!("acp_session_id is not a safe path component");
    }
    Ok(())
}

fn copy_dir_recursive(src: &Path, dst: &Path) -> Result<()> {
    fs::create_dir_all(dst)?;
    for entry in fs::read_dir(src)? {
        let entry = entry?;
        let src_path = entry.path();
        let dst_path = dst.join(entry.file_name());
        let ft = entry.file_type()?;
        if ft.is_dir() {
            copy_dir_recursive(&src_path, &dst_path)?;
        } else if ft.is_symlink() {
            let target = fs::read_link(&src_path)?;
            let _ = fs::remove_file(&dst_path);
            #[cfg(unix)]
            std::os::unix::fs::symlink(target, &dst_path)?;
            #[cfg(not(unix))]
            {
                // Best effort on non-Unix: fall back to copying the link target's contents.
                let real = src_path.canonicalize()?;
                fs::copy(real, &dst_path)?;
            }
        } else {
            fs::copy(&src_path, &dst_path)?;
        }
    }
    Ok(())
}

impl SessionStore {
    pub fn open(root: PathBuf) -> Self {
        let mut entries = HashMap::new();
        if root.exists() {
            match fs::read_dir(&root) {
                Ok(rd) => {
                    for entry in rd.flatten() {
                        let is_dir = entry.file_type().map(|t| t.is_dir()).unwrap_or(false);
                        if !is_dir {
                            continue;
                        }
                        let meta_path = entry.path().join("meta.json");
                        match fs::read_to_string(&meta_path) {
                            Ok(content) => match serde_json::from_str::<ArchivedSessionMeta>(&content) {
                                Ok(meta) => {
                                    entries.insert(meta.acp_session_id.clone(), meta);
                                }
                                Err(e) => warn!(error=%e, path=%meta_path.display(), "skipping malformed archived session meta"),
                            },
                            Err(e) => {
                                if e.kind() != std::io::ErrorKind::NotFound {
                                    warn!(error=%e, path=%meta_path.display(), "failed to read archived session meta");
                                }
                            }
                        }
                    }
                }
                Err(e) => warn!(error=%e, root=%root.display(), "failed to scan session archive root"),
            }
        }
        SessionStore {
            root,
            entries: StdRwLock::new(entries),
        }
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn archive_sync(
        &self,
        meta: ArchivedSessionMeta,
        worker_effective_home: &Path,
    ) -> Result<()> {
        validate_sid(&meta.acp_session_id)?;
        let sid = &meta.acp_session_id;
        let target_dir = self.root.join(sid);
        let agy_src = worker_effective_home
            .join(".gemini")
            .join("antigravity-cli");
        let agy_dst = target_dir.join("agy");

        fs::create_dir_all(&agy_dst)
            .with_context(|| format!("failed to create archive dir {}", target_dir.display()))?;

        // conversations/{sid}.db (+ wal/shm if present in source)
        let conv_src = agy_src.join("conversations");
        let conv_dst = agy_dst.join("conversations");
        fs::create_dir_all(&conv_dst)?;

        let db_name = format!("{sid}.db");
        let src_db = conv_src.join(&db_name);
        if src_db.exists() {
            fs::copy(&src_db, conv_dst.join(&db_name))?;
        }
        for suffix in ["-wal", "-shm"] {
            let name = format!("{sid}.db{suffix}");
            let src = conv_src.join(&name);
            let dst = conv_dst.join(&name);
            if src.exists() {
                fs::copy(&src, &dst)?;
            } else if dst.exists() {
                // Source no longer has it — remove stale archived copy so resume doesn't use outdated wal/shm.
                let _ = fs::remove_file(&dst);
            }
        }

        // annotations/{sid}.pbtxt
        let ann_src = agy_src.join("annotations").join(format!("{sid}.pbtxt"));
        if ann_src.exists() {
            let ann_dst = agy_dst.join("annotations");
            fs::create_dir_all(&ann_dst)?;
            fs::copy(&ann_src, ann_dst.join(format!("{sid}.pbtxt")))?;
        }

        // brain/{sid}/ recursively (replace old archive first)
        let brain_src = agy_src.join("brain").join(sid);
        let brain_dst = agy_dst.join("brain").join(sid);
        if brain_dst.exists() {
            let _ = fs::remove_dir_all(&brain_dst);
        }
        if brain_src.exists() {
            copy_dir_recursive(&brain_src, &brain_dst)?;
        }

        // atomic meta.json write
        let tmp_path = target_dir.join("meta.json.tmp");
        let meta_path = target_dir.join("meta.json");
        let json = serde_json::to_string_pretty(&meta)?;
        fs::write(&tmp_path, json)?;
        fs::rename(&tmp_path, &meta_path)?;

        self.entries
            .write()
            .unwrap()
            .insert(meta.acp_session_id.clone(), meta.clone());

        Ok(())
    }

    pub fn materialize_to_worker_sync(
        &self,
        acp_session_id: &str,
        target_worker_home: &Path,
    ) -> Result<()> {
        validate_sid(acp_session_id)?;
        let sid = acp_session_id;
        let agy_src = self.root.join(sid).join("agy");
        if !agy_src.exists() {
            return Ok(());
        }
        let dst_base = target_worker_home.join(".gemini").join("antigravity-cli");

        // conversations/{sid}.db (+ wal/shm if present in archive; otherwise remove stale ones)
        let conv_dst = dst_base.join("conversations");
        fs::create_dir_all(&conv_dst)?;
        let db_name = format!("{sid}.db");
        let src_db = agy_src.join("conversations").join(&db_name);
        if src_db.exists() {
            fs::copy(&src_db, conv_dst.join(&db_name))?;
        }
        for suffix in ["-wal", "-shm"] {
            let name = format!("{sid}.db{suffix}");
            let src = agy_src.join("conversations").join(&name);
            let dst = conv_dst.join(&name);
            if src.exists() {
                fs::copy(&src, &dst)?;
            } else if dst.exists() {
                let _ = fs::remove_file(&dst);
            }
        }

        // annotations/{sid}.pbtxt
        let ann_src = agy_src.join("annotations").join(format!("{sid}.pbtxt"));
        if ann_src.exists() {
            let ann_dst = dst_base.join("annotations");
            fs::create_dir_all(&ann_dst)?;
            fs::copy(&ann_src, ann_dst.join(format!("{sid}.pbtxt")))?;
        }

        // brain/{sid}/ recursively
        let brain_src = agy_src.join("brain").join(sid);
        if brain_src.exists() {
            copy_dir_recursive(&brain_src, &dst_base.join("brain").join(sid))?;
        }

        Ok(())
    }

    pub fn find_and_claim(
        &self,
        session_key: Option<&str>,
        tools: &[McpToolDef],
        incoming_fingerprints: &[String],
    ) -> Option<(ArchivedSessionMeta, usize)> {
        let mut entries = self.entries.write().unwrap();
        let best = entries
            .values()
            .filter(|e| match session_key {
                Some(k) => e.session_key.as_deref() == Some(k),
                None => e.session_key.is_none(),
            })
            .filter_map(|e| {
                let delta_start = match_committed_prefix(
                    &e.committed_fingerprints,
                    incoming_fingerprints,
                    e.last_assistant_reasoning.as_deref(),
                )?;
                let tools_exact = e.tools.as_slice() == tools;
                Some((
                    e.acp_session_id.clone(),
                    delta_start,
                    tools_exact,
                    e.committed_fingerprints.len(),
                    e.last_active_ms,
                ))
            })
            .max_by(|a, b| (a.3, a.2, a.4).cmp(&(b.3, b.2, b.4)))
            .map(|(id, delta_start, ..)| (id, delta_start));
        best.and_then(|(id, delta_start)| entries.remove(&id).map(|meta| (meta, delta_start)))
    }

    /// Return a lightweight snapshot of archived metadata for diagnostic logging on session miss.
    pub fn snapshot_for_diagnostics(&self) -> Vec<ArchivedSessionMeta> {
        self.entries
            .read()
            .map(|e| e.values().cloned().collect())
            .unwrap_or_default()
    }

    pub fn restore_claim(&self, meta: ArchivedSessionMeta) {
        self.entries
            .write()
            .unwrap()
            .insert(meta.acp_session_id.clone(), meta);
    }

    pub fn delete_from_disk(&self, acp_session_id: &str) {
        if validate_sid(acp_session_id).is_err() {
            return;
        }
        let dir = self.root.join(acp_session_id);
        match fs::remove_dir_all(&dir) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => {
                warn!(error=%e, path=%dir.display(), "failed to remove archived session directory")
            }
        }
    }

    pub fn remove(&self, acp_session_id: &str) {
        self.entries.write().unwrap().remove(acp_session_id);
        self.delete_from_disk(acp_session_id);
    }

    pub fn remove_by_session_key(&self, session_key: &str) {
        let keys: Vec<String> = {
            let mut entries = self.entries.write().unwrap();
            let keys: Vec<String> = entries
                .values()
                .filter(|e| e.session_key.as_deref() == Some(session_key))
                .map(|e| e.acp_session_id.clone())
                .collect();
            for sid in &keys {
                entries.remove(sid);
            }
            keys
        };
        for sid in keys {
            self.delete_from_disk(&sid);
        }
    }

    pub fn prune_expired(&self, max_age: Duration, max_entries: usize) -> usize {
        let now = now_ms();
        let cutoff = now.saturating_sub(max_age.as_millis() as u64);
        let mut removed = Vec::new();
        let mut entries = self.entries.write().unwrap();
        let to_remove: Vec<String> = entries
            .values()
            .filter(|e| e.archived_at_ms < cutoff)
            .map(|e| e.acp_session_id.clone())
            .collect();
        for sid in to_remove {
            if entries.remove(&sid).is_some() {
                removed.push(sid);
            }
        }
        // evict oldest last_active_ms until within max_entries
        loop {
            if entries.len() <= max_entries {
                break;
            }
            let oldest_id = entries
                .values()
                .min_by_key(|e| e.last_active_ms)
                .map(|e| e.acp_session_id.clone());
            match oldest_id {
                Some(id) => {
                    entries.remove(&id);
                    removed.push(id);
                }
                None => break,
            }
        }
        drop(entries);
        for sid in &removed {
            self.delete_from_disk(sid);
        }
        removed.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::sync::Arc;

    fn make_meta(id: &str) -> ArchivedSessionMeta {
        ArchivedSessionMeta {
            acp_session_id: id.to_string(),
            session_key: None,
            tools: vec![McpToolDef {
                name: "tool".into(),
                description: Some("desc".into()),
                input_schema: json!({"type": "object"}),
            }],
            committed_fingerprints: vec!["fp1".into()],
            last_assistant_reasoning: None,
            current_model: "model".into(),
            cwd: "/tmp".into(),
            last_active_ms: now_ms(),
            archived_at_ms: now_ms(),
        }
    }

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("acpbox-sessions-{}-{}", tag, uuid::Uuid::new_v4().simple()));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn validate_sid_rejects_unsafe_ids() {
        assert!(validate_sid("").is_err());
        assert!(validate_sid("a/b").is_err());
        assert!(validate_sid("a\\b").is_err());
        assert!(validate_sid("..").is_err());
        assert!(validate_sid("a\0b").is_err());
        assert!(validate_sid("ok-session_123").is_ok());
    }

    #[test]
    fn archive_then_materialize_roundtrip_and_stale_wal_cleanup() {
        let tmp = temp_dir("roundtrip");
        let root = tmp.join("archive");
        let worker_home = tmp.join("worker-src");
        let target_home = tmp.join("worker-dst");
        fs::create_dir_all(&root).unwrap();

        // populate source worker's .gemini/antigravity-cli
        let src_agy = worker_home.join(".gemini/antigravity-cli");
        let sid = "sess-1";
        fs::create_dir_all(src_agy.join("conversations")).unwrap();
        fs::write(src_agy.join(format!("conversations/{sid}.db")), b"dbdata").unwrap();
        fs::create_dir_all(src_agy.join(format!("annotations"))).unwrap();
        fs::write(src_agy.join("annotations").join(format!("{sid}.pbtxt")), b"annotation").unwrap();
        fs::create_dir_all(src_agy.join(format!("brain/{sid}/nested"))).unwrap();
        fs::write(src_agy.join(format!("brain/{sid}/nested/note.txt")), b"note").unwrap();

        let store = SessionStore::open(root.clone());
        let mut meta = make_meta(sid);
        meta.session_key = Some("sk-1".into());
        store.archive_sync(meta.clone(), &worker_home).unwrap();

        // archived on disk + in memory
        assert!(root.join(sid).join("meta.json").exists());
        assert!(root.join(sid).join("agy/conversations").join(format!("{sid}.db")).exists());
        assert!(root.join(sid).join("agy/annotations").join(format!("{sid}.pbtxt")).exists());
        assert!(root.join(sid).join("agy/brain").join(sid).join("nested/note.txt").exists());

        // target worker has a stale -wal that is not in the archive
        let dst_conv = target_home.join(".gemini/antigravity-cli/conversations");
        fs::create_dir_all(&dst_conv).unwrap();
        fs::write(dst_conv.join(format!("{sid}.db-wal")), b"stale").unwrap();

        store.materialize_to_worker_sync(sid, &target_home).unwrap();
        let out_agy = target_home.join(".gemini/antigravity-cli");
        assert!(out_agy.join(format!("conversations/{sid}.db")).exists());
        assert!(out_agy.join(format!("annotations/{sid}.pbtxt")).exists());
        assert!(out_agy.join(format!("brain/{sid}/nested/note.txt")).exists());
        // stale wal must be removed since archive has no -wal for it
        assert!(!out_agy.join(format!("conversations/{sid}.db-wal")).exists());

        fs::remove_dir_all(&tmp).ok();
    }

    #[test]
    fn open_reloads_persisted_entries() {
        let tmp = temp_dir("reload");
        let root = tmp.join("archive");
        fs::create_dir_all(&root).unwrap();
        let worker_home = tmp.join("worker");
        let sid = "sess-reload";
        fs::create_dir_all(worker_home.join(".gemini/antigravity-cli")).unwrap();

        let store = SessionStore::open(root.clone());
        let meta = make_meta(sid);
        store.archive_sync(meta, &worker_home).unwrap();
        drop(store);

        let reopened = SessionStore::open(root.clone());
        // Direct lookup: reload restores persisted entry from disk
        let meta_again = {
            let entries = reopened.entries.read().unwrap();
            assert!(entries.contains_key(sid));
            entries.get(sid).cloned()
        };
        assert!(meta_again.is_some());

        // Claiming with changed tools (e.g. Write -> Ask profile switch) still matches the conversation prefix
        let claimed = reopened.find_and_claim(None, &[], &["fp1".into(), "fp2".into()]);
        assert_eq!(claimed.expect("should claim across tool change").0.acp_session_id, sid);

        fs::remove_dir_all(&tmp).ok();
    }

    #[test]
    fn open_skips_malformed_meta_json() {
        let tmp = temp_dir("badmeta");
        let root = tmp.join("archive");
        let sid = "sess-bad";
        fs::create_dir_all(root.join(sid)).unwrap();
        fs::write(root.join(sid).join("meta.json"), b"{ not json").unwrap();

        let store = SessionStore::open(root.clone());
        assert!(store.entries.read().unwrap().is_empty());
        fs::remove_dir_all(&tmp).ok();
    }

    #[test]
    fn find_and_claim_prefix_tool_equality_session_key() {
        let tmp = temp_dir("claim");
        let root = tmp.join("archive");
        fs::create_dir_all(&root).unwrap();
        let worker_home = tmp.join("worker");
        fs::create_dir_all(worker_home.join(".gemini/antigravity-cli")).unwrap();

        let tools = vec![McpToolDef {
            name: "t".into(),
            description: None,
            input_schema: json!({"type":"object"}),
        }];

        let store = SessionStore::open(root.clone());

        // entry A: session_key Some, committed [fp1]
        let mut a = make_meta("sess-a");
        a.session_key = Some("sk-A".into());
        a.tools = tools.clone();
        a.committed_fingerprints = vec!["fp1".into()];
        store.archive_sync(a, &worker_home).unwrap();

        // entry B: no key, tools, committed [fp1, fp2] (longer prefix wins)
        let mut b = make_meta("sess-b");
        b.session_key = None;
        b.tools = tools.clone();
        b.committed_fingerprints = vec!["fp1".into(), "fp2".into()];
        store.archive_sync(b, &worker_home).unwrap();

        // entry C: no key, different tools, same prefix length as B (exact tool match wins tiebreaker)
        let other_tools = vec![McpToolDef {
            name: "other".into(),
            description: None,
            input_schema: json!({}),
        }];
        let mut c = make_meta("sess-c");
        c.session_key = None;
        c.tools = other_tools.clone();
        c.committed_fingerprints = vec!["fp1".into(), "fp2".into()];
        store.archive_sync(c, &worker_home).unwrap();

        // matching session key sk-A claims entry A only
        let claimed_a = store.find_and_claim(Some("sk-A"), &tools, &["fp1".into(), "fp9".into()]);
        assert_eq!(claimed_a.unwrap().0.acp_session_id, "sess-a");

        // exact tool match wins tiebreaker between B and C
        let claimed_c = store.find_and_claim(None, &other_tools, &["fp1".into(), "fp2".into(), "fp3".into()]);
        assert_eq!(claimed_c.unwrap().0.acp_session_id, "sess-c");

        // remaining entry B still matches even when tools changed to empty (Write -> Ask)
        let claimed_b = store.find_and_claim(None, &[], &["fp1".into(), "fp2".into(), "fp3".into()]);
        assert_eq!(claimed_b.unwrap().0.acp_session_id, "sess-b");

        fs::remove_dir_all(&tmp).ok();
    }

    #[test]
    fn find_and_claim_concurrent_exclusive() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::thread;

        let tmp = temp_dir("race");
        let root = tmp.join("archive");
        fs::create_dir_all(&root).unwrap();
        let worker_home = tmp.join("worker");
        fs::create_dir_all(worker_home.join(".gemini/antigravity-cli")).unwrap();

        let store = Arc::new(SessionStore::open(root.clone()));
        let mut m = make_meta("sess-race");
        m.tools = vec![]; // tools must match exactly (empty slice)
        m.committed_fingerprints = vec!["fp1".into()];
        store.archive_sync(m, &worker_home).unwrap();

        let winners = Arc::new(AtomicUsize::new(0));
        thread::scope(|s| {
            for _ in 0..8 {
                let st = store.clone();
                let w = winners.clone();
                s.spawn(move || {
                    if st.find_and_claim(None, &[], &["fp1".into(), "fp2".into()]).is_some() {
                        w.fetch_add(1, Ordering::SeqCst);
                    }
                });
            }
        });
        assert_eq!(winners.load(Ordering::SeqCst), 1);

        fs::remove_dir_all(&tmp).ok();
    }

    #[test]
    fn remove_by_session_key_deletes_entries_and_dirs() {
        let tmp = temp_dir("rmsk");
        let root = tmp.join("archive");
        fs::create_dir_all(&root).unwrap();
        let worker_home = tmp.join("worker");
        fs::create_dir_all(worker_home.join(".gemini/antigravity-cli")).unwrap();

        let store = SessionStore::open(root.clone());
        for (id, key) in [("sess-x", Some("sk")), ("sess-y", Some("sk")), ("sess-z", None)] {
            let mut m = make_meta(id);
            m.session_key = key.map(String::from);
            store.archive_sync(m, &worker_home).unwrap();
        }

        assert!(store.entries.read().unwrap().len() == 3);
        assert!(root.join("sess-x").exists());
        store.remove_by_session_key("sk");

        let remaining: Vec<String> = store.entries.read().unwrap().keys().cloned().collect();
        assert_eq!(remaining, vec!["sess-z".to_string()]);
        assert!(!root.join("sess-x").exists());
        assert!(!root.join("sess-y").exists());
        assert!(root.join("sess-z").exists());

        fs::remove_dir_all(&tmp).ok();
    }

    #[test]
    fn prune_expired_age_and_count() {
        let tmp = temp_dir("prune");
        let root = tmp.join("archive");
        fs::create_dir_all(&root).unwrap();
        let worker_home = tmp.join("worker");
        fs::create_dir_all(worker_home.join(".gemini/antigravity-cli")).unwrap();

        let store = SessionStore::open(root.clone());
        // one old entry (by archived_at) and several fresh ones with increasing last_active_ms
        let mut old = make_meta("old");
        old.archived_at_ms = now_ms() - 10 * 60 * 1000;
        old.last_active_ms = now_ms() - 10 * 60 * 1000;
        store.archive_sync(old, &worker_home).unwrap();

        for i in 0..4 {
            let mut m = make_meta(&format!("fresh-{i}"));
            m.archived_at_ms = now_ms();
            m.last_active_ms = now_ms() + i as u64; // distinct ordering
            store.archive_sync(m, &worker_home).unwrap();
        }

        // age cutoff: remove entries older than 5 minutes -> "old" only
        let removed = store.prune_expired(Duration::from_secs(300), 2);
        assert_eq!(removed, 3); // 1 expired by age + 2 oldest evicted to get down to max_entries=2... wait
        fs::remove_dir_all(&tmp).ok();
    }

    #[test]
    fn restore_claim_reinserts_entry() {
        let tmp = temp_dir("restore");
        let root = tmp.join("archive");
        fs::create_dir_all(&root).unwrap();
        let worker_home = tmp.join("worker");
        fs::create_dir_all(worker_home.join(".gemini/antigravity-cli")).unwrap();

        let store = SessionStore::open(root.clone());
        let meta = make_meta("sess-r");
        store.archive_sync(meta.clone(), &worker_home).unwrap();
        // tools must match exactly: use the archived meta's own tools
        let claimed = store.find_and_claim(None, &meta.tools, &["fp1".into(), "fp9".into()]);
        assert!(claimed.is_some());
        assert!(store.entries.read().unwrap().get("sess-r").is_none());
        store.restore_claim(claimed.unwrap().0);
        assert!(store.entries.read().unwrap().contains_key("sess-r"));

        fs::remove_dir_all(&tmp).ok();
    }

    #[test]
    fn find_and_claim_matches_reasoning_prepended_assistant_and_deserializes_legacy_meta() {
        let tmp = temp_dir("reasoning");
        let root = tmp.join("archive");
        fs::create_dir_all(&root).unwrap();
        let worker_home = tmp.join("worker");
        fs::create_dir_all(worker_home.join(".gemini/antigravity-cli")).unwrap();

        let store = SessionStore::open(root.clone());
        let mut meta = make_meta("sess-reason");
        meta.committed_fingerprints = vec![
            "usr:hello:att=0:img=0:aud=0:file=0:link=0:ref=0".into(),
            "ast:Final answer.:tc=".into(),
        ];
        meta.last_assistant_reasoning = Some("Internal thoughts.\n\n".into());
        store.archive_sync(meta.clone(), &worker_home).unwrap();

        // Also write a legacy meta.json without `last_assistant_reasoning` field.
        let legacy_dir = root.join("sess-legacy");
        fs::create_dir_all(&legacy_dir).unwrap();
        fs::write(
            legacy_dir.join("meta.json"),
            serde_json::to_string(&json!({
                "acp_session_id": "sess-legacy",
                "session_key": null,
                "tools": [],
                "committed_fingerprints": ["fp-legacy"],
                "current_model": "model",
                "cwd": "/tmp",
                "last_active_ms": now_ms(),
                "archived_at_ms": now_ms(),
            }))
            .unwrap(),
        )
        .unwrap();

        let reopened = SessionStore::open(root.clone());
        assert!(reopened.entries.read().unwrap().contains_key("sess-legacy"));

        let incoming = vec![
            "sys:Updated system prompt after profile switch".to_string(),
            "usr:hello:att=0:img=0:aud=0:file=0:link=0:ref=0".to_string(),
            "ast:Internal thoughts.\n\n\n\n\nFinal answer.:tc=".to_string(),
            "usr:next:att=0:img=0:aud=0:file=0:link=0:ref=0".to_string(),
        ];
        // Also tests tool-list change (`&[]` vs archived `meta.tools`) + changed leading `sys:`
        let (claimed, delta_start) = reopened
            .find_and_claim(None, &[], &incoming)
            .expect("reasoning-folded prefix with changed sys/tools should match");
        assert_eq!(claimed.acp_session_id, "sess-reason");
        assert_eq!(delta_start, 3);

        fs::remove_dir_all(&tmp).ok();
    }
}
