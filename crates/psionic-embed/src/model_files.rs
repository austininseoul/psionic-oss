//! The model files on disk, downloaded from a pinned revision and checked against pinned SHA-256 sums.

use anyhow::{Context, Result, anyhow, ensure};
use sha2::{Digest, Sha256};
use std::io::Write;
use std::path::Path;
use std::time::Duration;

const REPO: &str = "Qdrant/bge-small-en-v1.5-onnx-Q";
const REVISION: &str = "aa8f8b060edb00e03bfdd08813a2949946c8ba55";
pub(crate) const MODEL_FILE: &str = "model_optimized.onnx";

/// File name and SHA-256 at [`REVISION`].
const FILES: &[(&str, &str)] = &[
    (
        MODEL_FILE,
        "51f1bd0addd6e859e42c2c8021a5e5461385bb676a649f4b269aa445449f2431",
    ),
    (
        "tokenizer.json",
        "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
    ),
    (
        "tokenizer_config.json",
        "0b29c7bfc889e53b36d9dd3e686dd4300f6525110eaa98c76a5dafceb2029f53",
    ),
    (
        "config.json",
        "13582bcf2effc85b7bf3d3f5532e686bc1c9ce86bb009d10f0ec33cbe92299dd",
    ),
    (
        "special_tokens_map.json",
        "5d5b662e421ea9fac075174bb0688ee0d9431699900b90662acd44b2a350503a",
    ),
];

/// Download whatever is missing from `dir`. Files already there are used as they are.
pub(crate) fn ensure_present(dir: &Path, endpoint: &str, offline: bool) -> Result<()> {
    ensure_files(dir, endpoint, offline, FILES)
}

fn ensure_files(dir: &Path, endpoint: &str, offline: bool, files: &[(&str, &str)]) -> Result<()> {
    let missing: Vec<_> = files
        .iter()
        .filter(|(name, _)| !dir.join(name).is_file())
        .collect();
    if missing.is_empty() {
        return Ok(());
    }
    ensure!(
        !offline,
        "embedding model files missing in {} and PSIONIC_EMBED_OFFLINE is set",
        dir.display()
    );
    std::fs::create_dir_all(dir).with_context(|| format!("create {}", dir.display()))?;
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .context("start download runtime")?;
    runtime.block_on(async {
        let client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(15))
            .read_timeout(Duration::from_secs(30))
            .timeout(Duration::from_secs(600))
            .build()
            .context("build download client")?;
        let base = endpoint.trim_end_matches('/');
        for (name, sha256) in missing {
            let url = format!("{base}/{REPO}/resolve/{REVISION}/{name}");
            download(&client, &url, &dir.join(name), sha256)
                .await
                .with_context(|| format!("download {url}"))?;
        }
        Ok(())
    })
}

async fn download(client: &reqwest::Client, url: &str, dest: &Path, sha256: &str) -> Result<()> {
    let dir = dest
        .parent()
        .ok_or_else(|| anyhow!("{} has no parent directory", dest.display()))?;
    let mut response = client.get(url).send().await?.error_for_status()?;
    // Removed on every early return, so a partial file never looks complete.
    let mut part = tempfile::NamedTempFile::new_in(dir)?;
    let mut hasher = Sha256::new();
    while let Some(chunk) = response.chunk().await? {
        hasher.update(&chunk);
        part.write_all(&chunk)?;
    }
    let actual = hex::encode(hasher.finalize());
    ensure!(
        actual == sha256,
        "checksum mismatch: expected {sha256}, got {actual}"
    );
    part.as_file().sync_all()?;
    part.persist(dest)
        .with_context(|| format!("write {}", dest.display()))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Read;
    use std::net::TcpListener;

    const HELLO_SHA256: &str = "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824";

    /// Serve one canned HTTP response on localhost and return its base URL.
    fn serve_once(status: &'static str, body: &'static str) -> Result<String> {
        let listener = TcpListener::bind("127.0.0.1:0")?;
        let url = format!("http://{}", listener.local_addr()?);
        std::thread::spawn(move || -> std::io::Result<()> {
            let (mut stream, _) = listener.accept()?;
            let mut request = Vec::new();
            let mut buf = [0u8; 1024];
            while !request.ends_with(b"\r\n\r\n") {
                let n = stream.read(&mut buf)?;
                if n == 0 {
                    break;
                }
                request.extend_from_slice(&buf[..n]);
            }
            write!(
                stream,
                "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            )
        });
        Ok(url)
    }

    #[test]
    fn a_verified_download_is_kept() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let model = dir.path().join("nested");
        let files = [("a.json", HELLO_SHA256)];
        ensure_files(&model, &serve_once("200 OK", "hello")?, false, &files)?;
        assert_eq!(std::fs::read_to_string(model.join("a.json"))?, "hello");
        // Present now, so neither the network nor the endpoint matters.
        ensure_files(&model, "http://127.0.0.1:1", true, &files)
    }

    #[test]
    fn bad_downloads_leave_nothing_behind() -> Result<()> {
        for (status, body, expected) in [
            ("200 OK", "tampered", "checksum mismatch"),
            ("404 Not Found", "hello", "404"),
        ] {
            let dir = tempfile::tempdir()?;
            let url = serve_once(status, body)?;
            let Err(error) = ensure_files(dir.path(), &url, false, &[("a.json", HELLO_SHA256)])
            else {
                panic!("{status} with body {body} must fail");
            };
            assert!(format!("{error:#}").contains(expected), "{error:#}");
            assert_eq!(std::fs::read_dir(dir.path())?.count(), 0);
        }
        Ok(())
    }

    #[test]
    fn offline_names_the_directory() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let Err(error) = ensure_present(dir.path(), "http://127.0.0.1:1", true) else {
            panic!("missing files must fail offline");
        };
        let message = error.to_string();
        assert!(message.contains(&dir.path().display().to_string()));
        assert!(message.contains("PSIONIC_EMBED_OFFLINE"));
        Ok(())
    }
}
