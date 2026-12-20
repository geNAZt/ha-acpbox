//! In-memory file store for the OpenAI-compatible `/v1/files` endpoint.

use std::collections::HashMap;
use std::sync::{Arc, RwLock};
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::json;

use crate::mcp::infer_mime_type_from_filename;

const MAX_FILES: usize = 100;
const MAX_TOTAL_BYTES: usize = 128 * 1024 * 1024;
const DEFAULT_PURPOSE: &str = "user_data";

/// A single file uploaded via `/v1/files`, kept in memory as base64.
#[derive(Debug, Clone)]
pub struct StoredFile {
    pub id: String,
    pub filename: String,
    pub mime_type: String,
    pub bytes: usize,
    pub base64_data: String,
    pub purpose: String,
    pub created_at: i64,
}

impl StoredFile {
    pub fn to_openai_json(&self) -> serde_json::Value {
        json!({
            "id": self.id,
            "object": "file",
            "bytes": self.bytes,
            "created_at": self.created_at,
            "filename": self.filename,
            "purpose": self.purpose,
            "status": "processed",
        })
    }
}

/// Thread-safe, bounded in-memory store backed by an `Arc<RwLock<HashMap>>`.
/// Evicts the oldest files (by `created_at`) when over `MAX_FILES` or
/// `MAX_TOTAL_BYTES` capacity.
#[derive(Debug, Clone, Default)]
pub struct FileStore {
    files: Arc<RwLock<HashMap<String, StoredFile>>>,
}

impl FileStore {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn upload(
        &self,
        filename: String,
        mime_type: Option<String>,
        purpose: String,
        data: &[u8],
    ) -> StoredFile {
        let mime = match mime_type.as_deref() {
            None | Some("application/octet-stream") => {
                infer_mime_type_from_filename(&filename).to_string()
            }
            Some(m) => m.to_string(),
        };
        let file = StoredFile {
            id: format!("file-{}", uuid::Uuid::new_v4().simple()),
            filename,
            mime_type: mime,
            bytes: data.len(),
            base64_data: encode_base64(data),
            purpose,
            created_at: now_unix_secs(),
        };
        self.put(file.clone());
        file
    }

    /// Insert a pre-built file, evicting the oldest entries when over
    /// capacity. Never evicts the last remaining file.
    pub fn put(&self, file: StoredFile) {
        let mut files = self.files.write().unwrap();
        files.insert(file.id.clone(), file);
        let mut total: usize = files.values().map(|f| f.bytes).sum();
        while (files.len() > MAX_FILES || total > MAX_TOTAL_BYTES) && files.len() > 1 {
            let Some(oldest_id) = files
                .values()
                .min_by_key(|f| f.created_at)
                .map(|f| f.id.clone())
            else {
                break;
            };
            if let Some(removed) = files.remove(&oldest_id) {
                total = total.saturating_sub(removed.bytes);
            }
        }
    }

    pub fn get(&self, id: &str) -> Option<StoredFile> {
        self.files.read().unwrap().get(id).cloned()
    }

    pub fn list(&self) -> Vec<StoredFile> {
        let mut files: Vec<StoredFile> = self.files.read().unwrap().values().cloned().collect();
        files.sort_by(|a, b| {
            b.created_at
                .cmp(&a.created_at)
                .then_with(|| a.id.cmp(&b.id))
        });
        files
    }

    pub fn delete(&self, id: &str) -> bool {
        self.files.write().unwrap().remove(id).is_some()
    }
}

/// Standard RFC 4648 base64 encoder with padding.
pub fn encode_base64(input: &[u8]) -> String {
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = *chunk.get(1).unwrap_or(&0) as u32;
        let b2 = *chunk.get(2).unwrap_or(&0) as u32;
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(T[(n >> 18) as usize & 63] as char);
        out.push(T[(n >> 12) as usize & 63] as char);
        out.push(if chunk.len() > 1 {
            T[(n >> 6) as usize & 63] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            T[n as usize & 63] as char
        } else {
            '='
        });
    }
    out
}

/// Standard RFC 4648 base64 decoder. Ignores ASCII whitespace.
pub fn decode_base64(input: &str) -> Result<Vec<u8>, String> {
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut table = [0xFFu8; 256];
    for (i, &c) in T.iter().enumerate() {
        table[c as usize] = i as u8;
    }
    let mut out = Vec::with_capacity(input.len() / 4 * 3);
    let mut buf: u32 = 0;
    let mut nbits = 0;
    for &b in input.as_bytes() {
        if b.is_ascii_whitespace() {
            continue;
        }
        if b == b'=' {
            break;
        }
        let v = table[b as usize];
        if v == 0xFF {
            return Err(format!("invalid base64 byte: {b:#04x}"));
        }
        buf = (buf << 6) | v as u32;
        nbits += 6;
        if nbits >= 8 {
            nbits -= 8;
            out.push((buf >> nbits) as u8);
            buf &= (1 << nbits) - 1;
        }
    }
    if nbits >= 6 {
        return Err("truncated base64 group".into());
    }
    Ok(out)
}

fn find_sub(haystack: &[u8], needle: &[u8], start: usize) -> Option<usize> {
    haystack[start..]
        .windows(needle.len())
        .position(|w| w == needle)
        .map(|p| p + start)
}

fn header_param(disposition: &str, key: &str) -> Option<String> {
    let search = format!("{key}=");
    let idx = disposition.to_ascii_lowercase().find(&search)?;
    let mut v = disposition[idx + search.len()..].trim().to_string();
    if let Some(rest) = v.strip_prefix('"') {
        v = rest.split('"').next().unwrap_or("").to_string();
    } else if let Some(semi) = v.find(';') {
        v = v[..semi].trim().to_string();
    }
    Some(v)
}

/// Parse a `multipart/form-data` body and extract the file part plus an
/// optional `purpose` field. Returns `(filename, part_content_type, purpose,
/// raw_bytes)`.
pub fn parse_multipart_file(
    content_type: &str,
    body: &[u8],
) -> Result<(String, Option<String>, String, Vec<u8>), String> {
    let lower = content_type.to_ascii_lowercase();
    let idx = lower
        .find("boundary=")
        .ok_or_else(|| "missing boundary in Content-Type".to_string())?;
    let mut boundary = content_type[idx + "boundary=".len()..].trim().to_string();
    if let Some(semi) = boundary.find(';') {
        boundary = boundary[..semi].trim().to_string();
    }
    if boundary.len() >= 2 && boundary.starts_with('"') && boundary.ends_with('"') {
        boundary = boundary[1..boundary.len() - 1].to_string();
    }
    if boundary.is_empty() {
        return Err("empty boundary".to_string());
    }

    let delim = format!("--{boundary}");
    let delim_bytes = delim.as_bytes();
    let mut file: Option<(String, Option<String>, Vec<u8>)> = None;
    let mut purpose = String::new();

    let mut pos = 0;
    while let Some(d) = find_sub(body, delim_bytes, pos) {
        let mut start = d + delim.len();
        if body[start..].starts_with(b"--") {
            break;
        }
        if body[start..].starts_with(b"\r\n") {
            start += 2;
        }
        let next = find_sub(body, delim_bytes, start).unwrap_or(body.len());
        let mut part = &body[start..next];
        if part.ends_with(b"\r\n") {
            part = &part[..part.len() - 2];
        }
        let (headers, content) = match find_sub(part, b"\r\n\r\n", 0) {
            Some(i) => (&part[..i], &part[i + 4..]),
            None => (part, &[][..]),
        };
        let headers = String::from_utf8_lossy(headers);
        let mut disposition = String::new();
        let mut ctype = None;
        for line in headers.lines() {
            let Some((k, v)) = line.split_once(':') else {
                continue;
            };
            match k.trim().to_ascii_lowercase().as_str() {
                "content-disposition" => disposition = v.trim().to_string(),
                "content-type" => ctype = Some(v.trim().to_string()),
                _ => {}
            }
        }
        let name = header_param(&disposition, "name");
        let filename = header_param(&disposition, "filename");
        if file.is_none() && (filename.is_some() || name.as_deref() == Some("file")) {
            let fname = filename
                .or(name)
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| "file".to_string());
            file = Some((fname, ctype, content.to_vec()));
        } else if name.as_deref() == Some("purpose") && purpose.is_empty() {
            purpose = String::from_utf8_lossy(content).trim().to_string();
        }
        pos = next;
    }

    let (filename, ctype, bytes) =
        file.ok_or_else(|| "no file part in multipart body".to_string())?;
    if purpose.is_empty() {
        purpose = DEFAULT_PURPOSE.to_string();
    }
    Ok((filename, ctype, purpose, bytes))
}

fn now_unix_secs() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs() as i64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64_encodes_rfc4648_vectors() {
        assert_eq!(encode_base64(b""), "");
        assert_eq!(encode_base64(b"f"), "Zg==");
        assert_eq!(encode_base64(b"fo"), "Zm8=");
        assert_eq!(encode_base64(b"foo"), "Zm9v");
        assert_eq!(encode_base64(b"foob"), "Zm9vYg==");
        assert_eq!(encode_base64(b"fooba"), "Zm9vYmE=");
        assert_eq!(encode_base64(b"foobar"), "Zm9vYmFy");
        assert_eq!(encode_base64(&[0x00, 0xff, 0x80]), "AP+A");
    }

    #[test]
    fn base64_decode_round_trips() {
        let cases: &[&[u8]] = &[
            b"",
            b"f",
            b"fo",
            b"foo",
            b"foobar",
            &[0x00, 0xff, 0x80, 0x7f, 0x01, 0xfe],
        ];
        for data in cases {
            let encoded = encode_base64(data);
            assert_eq!(
                decode_base64(&encoded).unwrap(),
                *data,
                "round-trip {data:?}"
            );
        }
        // Whitespace is ignored.
        assert_eq!(decode_base64("Zm\n9v").unwrap(), b"foo");
    }

    #[test]
    fn base64_decode_rejects_invalid_input() {
        assert!(decode_base64("Zm*ov").is_err());
        assert!(decode_base64("Z").is_err()); // truncated group
        assert!(decode_base64("").unwrap().is_empty());
    }

    fn seed(store: &FileStore, id: &str, created_at: i64, bytes: usize) {
        store.files.write().unwrap().insert(
            id.to_string(),
            StoredFile {
                id: id.to_string(),
                filename: format!("{id}.bin"),
                mime_type: "application/octet-stream".into(),
                bytes,
                base64_data: String::new(),
                purpose: DEFAULT_PURPOSE.into(),
                created_at,
            },
        );
    }

    #[test]
    fn store_upload_get_list_delete() {
        let store = FileStore::new();
        let f = store.upload("report.pdf".into(), None, "user_data".into(), b"hi");
        assert!(f.id.starts_with("file-"));
        assert_eq!(f.mime_type, "application/pdf");
        assert_eq!(f.bytes, 2);
        assert_eq!(f.base64_data, "aGk=");

        // Explicit MIME wins; octet-stream triggers inference.
        let explicit = store.upload(
            "a.bin".into(),
            Some("text/plain".into()),
            "user_data".into(),
            b"x",
        );
        assert_eq!(explicit.mime_type, "text/plain");
        let inferred = store.upload(
            "b.bin".into(),
            Some("application/octet-stream".into()),
            "user_data".into(),
            b"x",
        );
        assert_eq!(inferred.mime_type, "application/octet-stream");

        assert_eq!(store.get(&f.id).unwrap().filename, "report.pdf");
        assert!(store.get("file-missing").is_none());

        let now = now_unix_secs();
        seed(&store, "file-old", now + 10, 1);
        seed(&store, "file-new", now + 20, 1);
        let listed = store.list();
        assert!(listed.iter().any(|x| x.id == f.id));
        assert!(listed
            .windows(2)
            .all(|w| w[0].created_at >= w[1].created_at));
        assert_eq!(listed[0].id, "file-new");
        assert_eq!(listed[1].id, "file-old");

        assert!(store.delete(&f.id));
        assert!(!store.delete(&f.id));
        assert!(store.get(&f.id).is_none());
    }

    #[test]
    fn store_evicts_when_over_capacity() {
        let store = FileStore::new();
        // Byte bound: two oversized (fake) files, then a real upload triggers eviction.
        seed(&store, "file-big1", 1, MAX_TOTAL_BYTES);
        seed(&store, "file-big2", 2, MAX_TOTAL_BYTES);
        let fresh = store.upload("tiny.txt".into(), None, "user_data".into(), b"x");
        assert!(store.get(&fresh.id).is_some());
        assert!(store.get("file-big1").is_none());
        assert!(store.get("file-big2").is_none());

        // Count bound: 101 uploads must leave exactly 100 entries.
        let store2 = FileStore::new();
        for i in 0..=MAX_FILES {
            store2.upload(format!("f{i}.txt"), None, "user_data".into(), b"x");
        }
        assert_eq!(store2.files.read().unwrap().len(), MAX_FILES);
    }

    #[test]
    fn multipart_parses_file_and_purpose() {
        let ct = "multipart/form-data; boundary=BOUND";
        let body = b"--BOUND\r\nContent-Disposition: form-data; name=\"file\"; filename=\"notes.txt\"\r\nContent-Type: text/plain\r\n\r\nhello\r\nworld\x00\xff\r\n--BOUND\r\nContent-Disposition: form-data; name=\"purpose\"\r\n\r\nuser_data\r\n--BOUND--\r\n";
        let (name, ctype, purpose, bytes) = parse_multipart_file(ct, body).unwrap();
        assert_eq!(name, "notes.txt");
        assert_eq!(ctype.as_deref(), Some("text/plain"));
        assert_eq!(purpose, "user_data");
        assert_eq!(bytes, b"hello\r\nworld\x00\xff");

        // Missing purpose part defaults; boundary with dashes works.
        let body2 = b"---WebKit-\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.csv\"\r\n\r\ncsv,data\r\n---WebKit---";
        let (name, ctype, purpose, bytes) =
            parse_multipart_file("multipart/form-data; boundary=-WebKit-", body2).unwrap();
        assert_eq!(name, "a.csv");
        assert_eq!(ctype, None);
        assert_eq!(purpose, DEFAULT_PURPOSE);
        assert_eq!(bytes, b"csv,data");
    }

    #[test]
    fn multipart_rejects_bad_input() {
        assert!(parse_multipart_file("multipart/form-data", b"--x\r\n").is_err());
        assert!(parse_multipart_file(
            "multipart/form-data; boundary=B",
            b"--B\r\nContent-Disposition: form-data; name=\"other\"\r\n\r\nx\r\n--B--\r\n"
        )
        .is_err());
    }
}
