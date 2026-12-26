//! Option 1 Open-Source Pluggable `MediaAdapter` layer (`green-oyster`).
//!
//! Supports storage-agnostic content-addressed media pointers across:
//! - `blob:sha256:<64-hex>` (local `BlobStore`)
//! - `r2://<bucket>/<key>` and `s3://<bucket>/<key>` (public base URL OR pure-Rust AWS SigV4 presigned URLs)
//! - `media-vault://asset/<id>` / `media-vault://scene/<id>` (open HTTP Media Vault adapter,
//!   enabled only when `PSIONIC_MEDIA_VAULT_URL` is configured — zero hardcoded assumptions)
//! - `frameio://<id>`, `https://...`, `file://...`

use anyhow::{Result, anyhow};
use chrono::{DateTime, Utc};
use hmac::{Hmac, KeyInit, Mac};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};

type HmacSha256 = Hmac<Sha256>;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MediaAsset {
    pub asset_id: String,
    pub sha256: String,
    pub hub: Option<String>,
    pub profile_id: String,
    pub modality: String,
    pub mime_type: String,
    pub bytes: i64,
    pub width: Option<i64>,
    pub height: Option<i64>,
    pub duration_ms: Option<i64>,
    pub storage_backend: String,
    pub primary_uri: String,
    pub thumb_uri: String,
    pub mirrors: Vec<String>,
    pub provenance: String,
    pub metadata: Value,
    pub created_at: String,
    pub updated_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResolvedUri {
    pub uri: String,
    pub backend: String,
    pub reachable: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub local_path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub http_url: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResolvedMedia {
    pub asset: MediaAsset,
    pub best: Option<ResolvedUri>,
    pub thumb: Option<ResolvedUri>,
    pub all_candidates: Vec<ResolvedUri>,
}

pub fn detect_storage_backend(uri: &str) -> &'static str {
    let u = uri.trim().to_ascii_lowercase();
    if u.starts_with("blob:sha256:") {
        "local_blob"
    } else if u.starts_with("r2://") {
        "r2"
    } else if u.starts_with("s3://") {
        "s3"
    } else if let Some(legacy_kind) = crate::legacy::detect_legacy_scheme(&u) {
        legacy_kind
    } else if u.starts_with("media-vault://") {
        "media_vault"
    } else if u.starts_with("frameio://") {
        "frameio"
    } else if u.starts_with("http://") || u.starts_with("https://") {
        "https"
    } else if u.starts_with("file://") || u.starts_with('/') {
        "local_file"
    } else {
        "external"
    }
}

/// Pure-Rust AWS SigV4 presigned GET URL generator for private Cloudflare R2 / S3 buckets.
pub fn presign_s3_get_url(
    endpoint: &str,
    bucket: &str,
    object_key: &str,
    access_key_id: &str,
    secret_access_key: &str,
    region: &str,
    expires_secs: u64,
) -> Result<String> {
    let key_clean = object_key.trim_start_matches('/');
    let canonical_uri = format!(
        "/{}/{}",
        bucket.trim_matches('/'),
        encode_s3_path(key_clean)
    );

    presign_get_at(
        endpoint,
        &canonical_uri,
        access_key_id,
        secret_access_key,
        region,
        expires_secs,
        Utc::now(),
    )
}

/// `canonical_uri` is the already encoded absolute path.
fn presign_get_at(
    endpoint: &str,
    canonical_uri: &str,
    access_key_id: &str,
    secret_access_key: &str,
    region: &str,
    expires_secs: u64,
    now: DateTime<Utc>,
) -> Result<String> {
    let ep = endpoint.trim_end_matches('/');
    let host = ep
        .trim_start_matches("https://")
        .trim_start_matches("http://");
    let amz_date = now.format("%Y%m%dT%H%M%SZ").to_string();
    let date_stamp = now.format("%Y%m%d").to_string();
    let scope = format!("{date_stamp}/{region}/s3/aws4_request");
    let credential = url_encode(&format!("{access_key_id}/{scope}"));

    let canonical_query = format!(
        "X-Amz-Algorithm=AWS4-HMAC-SHA256&X-Amz-Credential={credential}&X-Amz-Date={amz_date}&X-Amz-Expires={expires_secs}&X-Amz-SignedHeaders=host"
    );
    let canonical_headers = format!("host:{host}\n");
    let canonical_request = format!(
        "GET\n{canonical_uri}\n{canonical_query}\n{canonical_headers}\nhost\nUNSIGNED-PAYLOAD"
    );
    let req_hash = hex::encode(Sha256::digest(canonical_request.as_bytes()));
    let string_to_sign = format!("AWS4-HMAC-SHA256\n{amz_date}\n{scope}\n{req_hash}");

    let k_date = hmac_sha256(
        format!("AWS4{secret_access_key}").as_bytes(),
        date_stamp.as_bytes(),
    )?;
    let k_region = hmac_sha256(&k_date, region.as_bytes())?;
    let k_service = hmac_sha256(&k_region, b"s3")?;
    let k_signing = hmac_sha256(&k_service, b"aws4_request")?;
    let signature = hex::encode(hmac_sha256(&k_signing, string_to_sign.as_bytes())?);

    Ok(format!(
        "{ep}{canonical_uri}?{canonical_query}&X-Amz-Signature={signature}"
    ))
}

fn hmac_sha256(key: &[u8], data: &[u8]) -> Result<Vec<u8>> {
    let mut mac = HmacSha256::new_from_slice(key).map_err(|e| anyhow!("HMAC key: {e}"))?;
    mac.update(data);
    Ok(mac.finalize().into_bytes().to_vec())
}

fn url_encode(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{:02X}", b));
        }
    }
    out
}

fn encode_s3_path(path: &str) -> String {
    path.split('/')
        .map(url_encode)
        .collect::<Vec<_>>()
        .join("/")
}

pub fn resolve_uri<F>(uri: &str, server_base_url: &str, blob_resolver: F) -> ResolvedUri
where
    F: Fn(&str) -> Option<PathBuf>,
{
    let u = uri.trim();
    let backend = detect_storage_backend(u).to_string();

    match backend.as_str() {
        "local_blob" => {
            let p = blob_resolver(u);
            let sha = u.strip_prefix("blob:sha256:").unwrap_or("").trim();
            let http_url = p.as_ref().map(|_| {
                if server_base_url.is_empty() {
                    format!("/media/blob/{sha}")
                } else {
                    format!("{}/media/blob/{sha}", server_base_url.trim_end_matches('/'))
                }
            });
            ResolvedUri {
                uri: u.to_string(),
                backend,
                reachable: p.is_some(),
                local_path: p.map(|x| x.to_string_lossy().into_owned()),
                http_url,
                note: None,
            }
        }
        "r2" | "s3" => {
            let rest = u
                .split_once("://")
                .map(|(_, r)| r)
                .unwrap_or("")
                .trim_start_matches('/');
            let (bucket, key) = rest.split_once('/').unwrap_or(("", rest));
            let pub_var = if backend == "r2" {
                "R2_PUBLIC_BASE"
            } else {
                "S3_PUBLIC_BASE"
            };
            if let Ok(base) = crate::env::var(pub_var) {
                let b = base.trim().trim_end_matches('/');
                if !b.is_empty() {
                    return ResolvedUri {
                        uri: u.to_string(),
                        backend,
                        reachable: true,
                        local_path: None,
                        http_url: Some(format!("{b}/{key}")),
                        note: None,
                    };
                }
            }
            // Optional pure-Rust AWS SigV4 presign when S3/R2 env credentials are supplied
            if let (Ok(ep), Ok(ak), Ok(sk)) = (
                crate::env::var("S3_ENDPOINT").or_else(|_| crate::env::var("R2_ENDPOINT")),
                crate::env::var("S3_ACCESS_KEY_ID")
                    .or_else(|_| crate::env::var("R2_ACCESS_KEY_ID")),
                crate::env::var("S3_SECRET_ACCESS_KEY")
                    .or_else(|_| crate::env::var("R2_SECRET_ACCESS_KEY")),
            ) {
                let region = crate::env::var("S3_REGION").unwrap_or_else(|_| "auto".to_string());
                if let Ok(signed) = presign_s3_get_url(&ep, bucket, key, &ak, &sk, &region, 3600) {
                    return ResolvedUri {
                        uri: u.to_string(),
                        backend,
                        reachable: true,
                        local_path: None,
                        http_url: Some(signed),
                        note: Some("SigV4 presigned (3600s)".to_string()),
                    };
                }
            }
            ResolvedUri {
                uri: u.to_string(),
                backend,
                reachable: false,
                local_path: None,
                http_url: None,
                note: Some(format!(
                    "Set PSIONIC_{pub_var} or PSIONIC_R2_ENDPOINT + credentials to resolve"
                )),
            }
        }
        b if b == crate::legacy::LEGACY_DRIVE_BACKEND => {
            if let Some(p) = crate::legacy::resolve_legacy_drive_path(u) {
                ResolvedUri {
                    uri: u.to_string(),
                    backend,
                    reachable: p.exists(),
                    local_path: Some(p.to_string_lossy().into_owned()),
                    http_url: None,
                    note: None,
                }
            } else {
                ResolvedUri {
                    uri: u.to_string(),
                    backend,
                    reachable: false,
                    local_path: None,
                    http_url: None,
                    note: None,
                }
            }
        }
        "media_vault" => {
            let vault_base = crate::env::var("MEDIA_VAULT_URL")
                .or_else(|_| crate::legacy::resolve_legacy_media_vault_env())
                .ok()
                .map(|s| s.trim().trim_end_matches('/').to_string())
                .filter(|s| !s.is_empty());
            let rest = u
                .split_once("://")
                .map(|(_, r)| r)
                .unwrap_or("")
                .trim_start_matches('/');
            if let Some(base) = vault_base {
                let target = if let Some(id) = rest.strip_prefix("asset/") {
                    format!("{base}/api/assets/{id}/scenes")
                } else if let Some(id) = rest.strip_prefix("scene/") {
                    format!("{base}/api/scenes?id={id}")
                } else if let Some(rel) = rest.strip_prefix("media/") {
                    format!("{base}/media/{rel}")
                } else {
                    format!("{base}/media/{rest}")
                };
                ResolvedUri {
                    uri: u.to_string(),
                    backend,
                    reachable: true,
                    local_path: None,
                    http_url: Some(target),
                    note: Some("Resolved via open HTTP Media Vault adapter".to_string()),
                }
            } else {
                ResolvedUri {
                    uri: u.to_string(),
                    backend,
                    reachable: false,
                    local_path: None,
                    http_url: None,
                    note: Some(
                        crate::legacy::MEDIA_VAULT_HINT.to_string(),
                    ),
                }
            }
        }
        "https" => ResolvedUri {
            uri: u.to_string(),
            backend,
            reachable: true,
            local_path: None,
            http_url: Some(u.to_string()),
            note: None,
        },
        "local_file" => {
            let raw = u.strip_prefix("file://").unwrap_or(u);
            let p = Path::new(raw);
            ResolvedUri {
                uri: u.to_string(),
                backend,
                reachable: p.exists(),
                local_path: Some(raw.to_string()),
                http_url: None,
                note: None,
            }
        }
        _ => ResolvedUri {
            uri: u.to_string(),
            backend,
            reachable: false,
            local_path: None,
            http_url: None,
            note: None,
        },
    }
}

/// Sync clips/scenes from any open HTTP Media Vault (`/api/clips`) or custom DAM.
pub async fn fetch_media_vault_clips(base_url: &str) -> Result<Vec<Value>> {
    let url = format!("{}/api/clips", base_url.trim_end_matches('/'));
    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(15))
        .build()?;
    let resp = client.get(&url).send().await?;
    if !resp.status().is_success() {
        return Err(anyhow!("Media vault HTTP {} at {url}", resp.status()));
    }
    let val: Value = resp.json().await?;
    if let Some(arr) = val.as_array() {
        return Ok(arr.clone());
    }
    if let Some(arr) = val.get("clips").and_then(|x| x.as_array()) {
        return Ok(arr.clone());
    }
    Ok(Vec::new())
}

pub fn format_duration_label(duration_ms: Option<i64>) -> String {
    let Some(ms) = duration_ms.filter(|&v| v > 0) else {
        return "audio".to_string();
    };
    if ms < 10_000 {
        format!("{:.2}s", (ms as f64) / 1000.0)
    } else if ms < 60_000 {
        format!("{:.1}s", (ms as f64) / 1000.0)
    } else {
        let total_s = ms / 1000;
        format!("{}:{:02}", total_s / 60, total_s % 60)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn presign_matches_published_aws_example() -> Result<()> {
        // AWS S3 docs, "Authenticating Requests: Using Query Parameters", GET object example.
        let url = presign_get_at(
            "https://examplebucket.s3.amazonaws.com",
            "/test.txt",
            "AKIAIOSFODNN7EXAMPLE",
            "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY",
            "us-east-1",
            86400,
            DateTime::parse_from_rfc3339("2013-05-24T00:00:00Z")?.to_utc(),
        )?;
        assert_eq!(
            url,
            "https://examplebucket.s3.amazonaws.com/test.txt?X-Amz-Algorithm=AWS4-HMAC-SHA256&X-Amz-Credential=AKIAIOSFODNN7EXAMPLE%2F20130524%2Fus-east-1%2Fs3%2Faws4_request&X-Amz-Date=20130524T000000Z&X-Amz-Expires=86400&X-Amz-SignedHeaders=host&X-Amz-Signature=aeeed9bbccd4d02ee5c0109b86d86835f995330da4c265957d157751f604d404"
        );
        Ok(())
    }

    #[test]
    fn presign_sigv4_url_has_required_params() -> Result<()> {
        let u = presign_s3_get_url(
            "https://example.r2.cloudflarestorage.com",
            "demo-media",
            "slices/demo/hero.png",
            "AKIAEXAMPLE",
            "SECRETEXAMPLE",
            "auto",
            3600,
        )?;
        assert!(u.contains("X-Amz-Algorithm=AWS4-HMAC-SHA256"));
        assert!(u.contains("X-Amz-Signature="));
        assert!(u.contains("/demo-media/slices/demo/hero.png?"));
        Ok(())
    }

    #[test]
    fn detects_all_storage_schemes() {
        assert_eq!(detect_storage_backend("blob:sha256:abc"), "local_blob");
        assert_eq!(detect_storage_backend("r2://b/k"), "r2");
        assert_eq!(detect_storage_backend("s3://b/k"), "s3");
        assert_eq!(
            detect_storage_backend("media-vault://asset/123"),
            "media_vault"
        );
        assert_eq!(
            detect_storage_backend("https://cdn.example.com/a.jpg"),
            "https"
        );
    }
}
