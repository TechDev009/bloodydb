//! S3 / GCS / R2 compatible HTTP/1.1 ObjectStore with AWS SigV4 request signing.
//!
//! Zero external dependencies: uses `std::net::TcpStream` and pure-Rust SHA-256 / HMAC-SHA256.
//! Supports path-style endpoints (MinIO, local S3 mocks, GCS XML API) and virtual-hosted style.

use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use crate::error::{DbError, Result};
use crate::tiering::ObjectStore;

/// Configuration for [`S3HttpObjectStore`] (AWS S3, Cloudflare R2, MinIO, or GCS XML interop).
#[derive(Clone)]
pub struct S3Config {
    /// Host and optional port (e.g. `127.0.0.1:9000`).
    /// For HTTPS endpoints in production, front with a local TLS proxy or sidecar.
    pub endpoint: String,
    pub bucket: String,
    pub region: String,
    pub access_key: Option<String>,
    pub secret_key: Option<String>,
    /// Use `/<bucket>/<key>` path-style URLs (recommended for MinIO, R2, GCS interop).
    pub path_style: bool,
    pub timeout_ms: u64,
}

impl std::fmt::Debug for S3Config {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("S3Config")
            .field("endpoint", &self.endpoint)
            .field("bucket", &self.bucket)
            .field("region", &self.region)
            .field("access_key", &self.access_key.as_deref().map(|_| "[SET]"))
            .field(
                "secret_key",
                &self.secret_key.as_deref().map(|_| "[REDACTED]"),
            )
            .field("path_style", &self.path_style)
            .field("timeout_ms", &self.timeout_ms)
            .finish()
    }
}

impl S3Config {
    /// Loads S3/GCS tiering configuration from environment variables:
    /// `BLOODYDB_S3_ENDPOINT`, `BLOODYDB_S3_BUCKET`, `BLOODYDB_S3_REGION`,
    /// `BLOODYDB_S3_ACCESS_KEY`, `BLOODYDB_S3_SECRET_KEY`.
    pub fn from_env() -> Option<Self> {
        let endpoint = std::env::var("BLOODYDB_S3_ENDPOINT").ok()?;
        let bucket = std::env::var("BLOODYDB_S3_BUCKET").ok()?;
        if endpoint.trim().is_empty() || bucket.trim().is_empty() {
            return None;
        }
        let region = std::env::var("BLOODYDB_S3_REGION").unwrap_or_else(|_| "us-east-1".to_owned());
        let access_key = std::env::var("BLOODYDB_S3_ACCESS_KEY")
            .ok()
            .filter(|s| !s.is_empty());
        let secret_key = std::env::var("BLOODYDB_S3_SECRET_KEY")
            .ok()
            .filter(|s| !s.is_empty());
        Some(Self {
            endpoint: endpoint
                .trim_start_matches("http://")
                .trim_end_matches('/')
                .to_owned(),
            bucket,
            region,
            access_key,
            secret_key,
            path_style: true,
            timeout_ms: 15_000,
        })
    }
}

/// S3 / GCS / R2 compatible HTTP/1.1 [`ObjectStore`] implementation.
#[derive(Debug, Clone)]
pub struct S3HttpObjectStore {
    config: S3Config,
}

impl S3HttpObjectStore {
    #[must_use]
    pub fn new(config: S3Config) -> Self {
        Self { config }
    }

    pub fn from_env() -> Option<Self> {
        S3Config::from_env().map(Self::new)
    }

    fn host_header(&self) -> String {
        if self.config.path_style {
            self.config.endpoint.clone()
        } else {
            format!("{}.{}", self.config.bucket, self.config.endpoint)
        }
    }

    fn connect_addr(&self) -> String {
        if self.config.endpoint.contains(':') {
            self.config.endpoint.clone()
        } else {
            format!("{}:80", self.config.endpoint)
        }
    }

    fn object_path(&self, key: &str) -> String {
        let clean_key = key.trim_start_matches('/');
        if self.config.path_style {
            format!("/{}/{clean_key}", self.config.bucket)
        } else {
            format!("/{clean_key}")
        }
    }

    fn bucket_path(&self) -> String {
        if self.config.path_style {
            format!("/{}", self.config.bucket)
        } else {
            "/".to_owned()
        }
    }

    fn request(
        &self,
        method: &str,
        canonical_uri: &str,
        canonical_query: &str,
        body: &[u8],
    ) -> Result<(u16, Vec<u8>)> {
        let addr = self.connect_addr();
        let mut stream = TcpStream::connect(&addr)?;
        let timeout = Some(Duration::from_millis(self.config.timeout_ms.max(100)));
        let _ = stream.set_read_timeout(timeout);
        let _ = stream.set_write_timeout(timeout);

        let host = self.host_header();
        let payload_hash = hex_lower(&sha256(body));
        let (amz_date, date_stamp) = current_amz_timestamps();

        let target = if canonical_query.is_empty() {
            canonical_uri.to_owned()
        } else {
            format!("{canonical_uri}?{canonical_query}")
        };

        let mut req = format!(
            "{method} {target} HTTP/1.1\r\nHost: {host}\r\nContent-Length: {}\r\nConnection: close\r\nx-amz-content-sha256: {payload_hash}\r\nx-amz-date: {amz_date}\r\n",
            body.len()
        );

        if let (Some(access_key), Some(secret_key)) = (
            self.config.access_key.as_deref(),
            self.config.secret_key.as_deref(),
        ) {
            let auth = sigv4_authorization(
                method,
                canonical_uri,
                canonical_query,
                &host,
                &amz_date,
                &date_stamp,
                &self.config.region,
                access_key,
                secret_key,
                &payload_hash,
            );
            req.push_str(&format!("Authorization: {auth}\r\n"));
        }
        req.push_str("\r\n");

        stream.write_all(req.as_bytes())?;
        if !body.is_empty() {
            stream.write_all(body)?;
        }
        stream.flush()?;

        let mut raw = Vec::new();
        stream.read_to_end(&mut raw)?;
        parse_http_response(&raw, method == "HEAD")
    }
}

impl ObjectStore for S3HttpObjectStore {
    fn put_object(&self, key: &str, bytes: &[u8]) -> Result<()> {
        let path = self.object_path(key);
        let (status, _) = self.request("PUT", &path, "", bytes)?;
        if (200..300).contains(&status) {
            Ok(())
        } else {
            Err(DbError::Io(std::io::Error::other(format!(
                "S3 PUT {key} failed with HTTP {status}"
            ))))
        }
    }

    fn get_object(&self, key: &str) -> Result<Vec<u8>> {
        let path = self.object_path(key);
        let (status, body) = self.request("GET", &path, "", &[])?;
        if (200..300).contains(&status) {
            Ok(body)
        } else if status == 404 {
            Err(DbError::Io(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!("S3 object not found: {key}"),
            )))
        } else {
            Err(DbError::Io(std::io::Error::other(format!(
                "S3 GET {key} failed with HTTP {status}"
            ))))
        }
    }

    fn delete_object(&self, key: &str) -> Result<()> {
        let path = self.object_path(key);
        let (status, _) = self.request("DELETE", &path, "", &[])?;
        if (200..300).contains(&status) || status == 404 {
            Ok(())
        } else {
            Err(DbError::Io(std::io::Error::other(format!(
                "S3 DELETE {key} failed with HTTP {status}"
            ))))
        }
    }

    fn exists_object(&self, key: &str) -> bool {
        let path = self.object_path(key);
        matches!(self.request("HEAD", &path, "", &[]), Ok((200..=299, _)))
    }

    fn list_prefix(&self, prefix: &str) -> Result<Vec<String>> {
        let query = format!("list-type=2&prefix={}", url_encode(prefix));
        let (status, body) = self.request("GET", &self.bucket_path(), &query, &[])?;
        if !(200..300).contains(&status) {
            return Err(DbError::Io(std::io::Error::other(format!(
                "S3 ListObjectsV2 failed with HTTP {status}"
            ))));
        }
        let xml = String::from_utf8_lossy(&body);
        if xml.contains("<IsTruncated>true</IsTruncated>") {
            return Err(DbError::Io(std::io::Error::other(
                "S3 listing has more than one page, which is not supported",
            )));
        }
        let mut keys = extract_xml_keys(&xml);
        keys.sort();
        Ok(keys)
    }
}

fn parse_http_response(raw: &[u8], head_only: bool) -> Result<(u16, Vec<u8>)> {
    let split = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .ok_or_else(|| {
            DbError::Io(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "malformed HTTP response from object store",
            ))
        })?;
    let head = std::str::from_utf8(&raw[..split]).map_err(|_| {
        DbError::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "non-UTF8 HTTP response headers",
        ))
    })?;
    let mut lines = head.lines();
    let status_line = lines.next().unwrap_or("");
    let status: u16 = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(500);
    let mut headers = HashMap::new();
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_owned());
        }
    }
    let body_raw = &raw[split + 4..];
    let body = if headers
        .get("transfer-encoding")
        .is_some_and(|v| v.to_ascii_lowercase().contains("chunked"))
    {
        decode_chunked_body(body_raw)
    } else {
        // A connection that drops early must not pass for a complete object.
        let declared = headers
            .get("content-length")
            .and_then(|v| v.parse::<usize>().ok());
        if !head_only && declared.is_some_and(|len| body_raw.len() < len) {
            return Err(DbError::Io(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "truncated HTTP response from object store",
            )));
        }
        body_raw.to_vec()
    };
    Ok((status, body))
}

fn decode_chunked_body(raw: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos < raw.len() {
        let Some(crlf) = raw[pos..].windows(2).position(|w| w == b"\r\n") else {
            break;
        };
        let size_str = std::str::from_utf8(&raw[pos..pos + crlf])
            .unwrap_or("0")
            .split(';')
            .next()
            .unwrap_or("0")
            .trim();
        let Ok(len) = usize::from_str_radix(size_str, 16) else {
            break;
        };
        pos += crlf + 2;
        if len == 0 || pos + len > raw.len() {
            break;
        }
        out.extend_from_slice(&raw[pos..pos + len]);
        pos = (pos + len + 2).min(raw.len());
    }
    out
}

fn extract_xml_keys(xml: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut rest = xml;
    while let Some(start) = rest.find("<Key>") {
        let after = &rest[start + 5..];
        let Some(end) = after.find("</Key>") else {
            break;
        };
        out.push(after[..end].to_owned());
        rest = &after[end + 6..];
    }
    out
}

fn url_encode(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

fn current_amz_timestamps() -> (String, String) {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    // Civil date conversion from Unix days (Howard Hinnant algorithm).
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let hour = rem / 3_600;
    let min = (rem % 3_600) / 60;
    let sec = rem % 60;

    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if m <= 2 { y + 1 } else { y };

    let date_stamp = format!("{year:04}{m:02}{d:02}");
    let amz_date = format!("{date_stamp}T{hour:02}{min:02}{sec:02}Z");
    (amz_date, date_stamp)
}

#[allow(clippy::too_many_arguments)]
fn sigv4_authorization(
    method: &str,
    canonical_uri: &str,
    canonical_query: &str,
    host: &str,
    amz_date: &str,
    date_stamp: &str,
    region: &str,
    access_key: &str,
    secret_key: &str,
    payload_hash: &str,
) -> String {
    let signed_headers = "host;x-amz-content-sha256;x-amz-date";
    let canonical_headers =
        format!("host:{host}\nx-amz-content-sha256:{payload_hash}\nx-amz-date:{amz_date}\n");
    let canonical_request = format!(
        "{method}\n{canonical_uri}\n{canonical_query}\n{canonical_headers}\n{signed_headers}\n{payload_hash}"
    );
    let credential_scope = format!("{date_stamp}/{region}/s3/aws4_request");
    let string_to_sign = format!(
        "AWS4-HMAC-SHA256\n{amz_date}\n{credential_scope}\n{}",
        hex_lower(&sha256(canonical_request.as_bytes()))
    );

    let k_date = hmac_sha256(
        format!("AWS4{secret_key}").as_bytes(),
        date_stamp.as_bytes(),
    );
    let k_region = hmac_sha256(&k_date, region.as_bytes());
    let k_service = hmac_sha256(&k_region, b"s3");
    let k_signing = hmac_sha256(&k_service, b"aws4_request");
    let sig = hex_lower(&hmac_sha256(&k_signing, string_to_sign.as_bytes()));

    format!(
        "AWS4-HMAC-SHA256 Credential={access_key}/{credential_scope}, SignedHeaders={signed_headers}, Signature={sig}"
    )
}

fn hex_lower(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push_str(&format!("{b:02x}"));
    }
    out
}

fn hmac_sha256(key: &[u8], msg: &[u8]) -> [u8; 32] {
    let mut key_block = [0u8; 64];
    if key.len() > 64 {
        key_block[..32].copy_from_slice(&sha256(key));
    } else {
        key_block[..key.len()].copy_from_slice(key);
    }
    let mut ipad = [0x36u8; 64];
    let mut opad = [0x5cu8; 64];
    for i in 0..64 {
        ipad[i] ^= key_block[i];
        opad[i] ^= key_block[i];
    }
    let mut inner = Vec::with_capacity(64 + msg.len());
    inner.extend_from_slice(&ipad);
    inner.extend_from_slice(msg);
    let inner_hash = sha256(&inner);

    let mut outer = [0u8; 96];
    outer[..64].copy_from_slice(&opad);
    outer[64..96].copy_from_slice(&inner_hash);
    sha256(&outer)
}

/// Pure-Rust FIPS 180-4 SHA-256.
fn sha256(data: &[u8]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut padded = data.to_vec();
    padded.push(0x80);
    while padded.len() % 64 != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    for block in padded.as_chunks::<64>().0 {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[i * 4],
                block[i * 4 + 1],
                block[i * 4 + 2],
                block[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    let mut out = [0u8; 32];
    for (i, word) in h.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

#[cfg(test)]
mod tests {
    use std::net::TcpListener;
    use std::sync::{Arc, Mutex};
    use std::thread;

    use super::*;

    #[test]
    fn sha256_matches_nist_vector() {
        assert_eq!(
            hex_lower(&sha256(b"abc")),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn sigv4_xml_and_http_response_parsers_work_offline() {
        let auth = sigv4_authorization(
            "PUT",
            "/bucket/shard-0/seg_0_1/segment.meta",
            "",
            "127.0.0.1:9000",
            "20261231T120000Z",
            "20261231",
            "us-east-1",
            "AKIAEXAMPLE",
            "secret-example-key",
            &hex_lower(&sha256(b"payload")),
        );
        assert!(auth.starts_with(
            "AWS4-HMAC-SHA256 Credential=AKIAEXAMPLE/20261231/us-east-1/s3/aws4_request, SignedHeaders=host;x-amz-content-sha256;x-amz-date, Signature="
        ));
        let keys = extract_xml_keys(
            "<ListBucketResult><Contents><Key>a/b</Key></Contents><Contents><Key>a/c</Key></Contents></ListBucketResult>",
        );
        assert_eq!(keys, vec!["a/b".to_owned(), "a/c".to_owned()]);
        let (status, body) = parse_http_response(
            b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nhello\r\n0\r\n\r\n",
            false,
        )
        .unwrap();
        assert_eq!(status, 200);
        assert_eq!(body, b"hello");
        let short = b"HTTP/1.1 200 OK\r\nContent-Length: 9\r\n\r\nhalf";
        assert!(parse_http_response(short, false).is_err());
        assert!(parse_http_response(short, true).is_ok());
    }

    #[test]
    fn s3_http_object_store_roundtrips_with_sigv4_headers() {
        let listener = match TcpListener::bind("127.0.0.1:0") {
            Ok(l) => l,
            Err(e) if e.kind() == std::io::ErrorKind::PermissionDenied => return,
            Err(e) => panic!("failed to bind loopback test listener: {e}"),
        };
        let addr = listener.local_addr().unwrap();
        let objects: Arc<Mutex<HashMap<String, Vec<u8>>>> = Arc::new(Mutex::new(HashMap::new()));
        let saw_sigv4 = Arc::new(Mutex::new(false));

        let srv_objects = Arc::clone(&objects);
        let srv_sig = Arc::clone(&saw_sigv4);
        let handle = thread::spawn(move || {
            for _ in 0..6 {
                let Ok((mut stream, _)) = listener.accept() else {
                    break;
                };
                let mut buf = Vec::new();
                let mut tmp = [0u8; 4096];
                let mut header_end = None;
                let mut content_len = 0usize;
                while let Ok(n) = stream.read(&mut tmp) {
                    if n == 0 {
                        break;
                    }
                    buf.extend_from_slice(&tmp[..n]);
                    if header_end.is_none() {
                        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                            header_end = Some(pos + 4);
                            let hdr = String::from_utf8_lossy(&buf[..pos]);
                            for line in hdr.lines() {
                                if let Some((k, v)) = line.split_once(':') {
                                    if k.eq_ignore_ascii_case("content-length") {
                                        content_len = v.trim().parse().unwrap_or(0);
                                    }
                                    if k.eq_ignore_ascii_case("authorization")
                                        && v.trim().starts_with("AWS4-HMAC-SHA256 ")
                                    {
                                        *srv_sig.lock().unwrap() = true;
                                    }
                                }
                            }
                        }
                    }
                    if let Some(he) = header_end {
                        if buf.len() >= he + content_len {
                            break;
                        }
                    }
                }
                let he = header_end.unwrap_or(buf.len());
                let hdr = String::from_utf8_lossy(&buf[..he]).into_owned();
                let body = buf[he..he.min(buf.len()) + content_len.min(buf.len() - he)].to_vec();
                let first = hdr.lines().next().unwrap_or("");
                let mut parts = first.split_whitespace();
                let method = parts.next().unwrap_or("");
                let target = parts.next().unwrap_or("/");
                let (path, query) = target.split_once('?').unwrap_or((target, ""));
                let key = path.trim_start_matches("/test-bucket/");

                let (status, resp_body) = match method {
                    "PUT" => {
                        srv_objects
                            .lock()
                            .unwrap()
                            .insert(key.to_owned(), body.clone());
                        ("200 OK", Vec::new())
                    }
                    "GET" if query.contains("list-type=2") => {
                        let prefix = query
                            .split('&')
                            .find_map(|kv| kv.strip_prefix("prefix="))
                            .unwrap_or("")
                            .replace("%2F", "/");
                        let mut xml = String::from("<ListBucketResult>");
                        for k in srv_objects.lock().unwrap().keys() {
                            if k.starts_with(&prefix) {
                                xml.push_str(&format!("<Contents><Key>{k}</Key></Contents>"));
                            }
                        }
                        xml.push_str("</ListBucketResult>");
                        ("200 OK", xml.into_bytes())
                    }
                    "GET" => match srv_objects.lock().unwrap().get(key).cloned() {
                        Some(v) => ("200 OK", v),
                        None => ("404 Not Found", Vec::new()),
                    },
                    "HEAD" => {
                        if srv_objects.lock().unwrap().contains_key(key) {
                            ("200 OK", Vec::new())
                        } else {
                            ("404 Not Found", Vec::new())
                        }
                    }
                    "DELETE" => {
                        srv_objects.lock().unwrap().remove(key);
                        ("204 No Content", Vec::new())
                    }
                    _ => ("405 Method Not Allowed", Vec::new()),
                };
                let resp_hdr = format!(
                    "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    resp_body.len()
                );
                let _ = stream.write_all(resp_hdr.as_bytes());
                let _ = stream.write_all(&resp_body);
                let _ = stream.flush();
            }
        });

        let store = S3HttpObjectStore::new(S3Config {
            endpoint: addr.to_string(),
            bucket: "test-bucket".to_owned(),
            region: "us-east-1".to_owned(),
            access_key: Some("AKIAEXAMPLE".to_owned()),
            secret_key: Some("secret-example-key".to_owned()),
            path_style: true,
            timeout_ms: 5_000,
        });

        store
            .put_object("shard-0/seg_0_1/segment.meta", b"meta-bytes")
            .unwrap();
        assert!(store.exists_object("shard-0/seg_0_1/segment.meta"));
        assert_eq!(
            store.get_object("shard-0/seg_0_1/segment.meta").unwrap(),
            b"meta-bytes"
        );
        let keys = store.list_prefix("shard-0/seg_0_1/").unwrap();
        assert_eq!(keys, vec!["shard-0/seg_0_1/segment.meta".to_owned()]);
        store.delete_object("shard-0/seg_0_1/segment.meta").unwrap();
        assert!(!store.exists_object("shard-0/seg_0_1/segment.meta"));
        assert!(*saw_sigv4.lock().unwrap());

        handle.join().unwrap();
    }
}
