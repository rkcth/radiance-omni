use crate::engine::HardwareInfo;
use crate::{CoreError, CoreResult};
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fs::{self, OpenOptions};
use std::io::{Read, Write};
use std::path::{Component, Path, PathBuf};
use tokio_util::sync::CancellationToken;

pub const DISK_SAFETY_MARGIN_BYTES: u64 = 1024 * 1024 * 1024; // 1 GiB
const EMPTY_FILE_SHA256: &str = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OmniManifest {
    pub schema_version: u32,
    pub updated_at: String,
    pub models: Vec<CatalogModelEntry>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CatalogModelEntry {
    pub id: String,
    pub display_name: String,
    pub family: String,
    pub tagline: String,
    pub filename: String,
    pub download_url: String,
    pub sha256: String,
    pub size_bytes: u64,
    pub min_vram_gb: f64,
    pub recommended_vram_gb: f64,
    pub min_total_memory_gb: f64,
    pub supports_vision: bool,
    pub supports_tools: bool,
    /// Embedded HATS/CAST profiles shipped in this `.omni` bundle.
    /// Note: Gemma-4-31B-it ships `["auto", "auto_uncensored"]` only per policy.
    pub profiles: Vec<String>,
    pub priority_rank: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FitTier {
    FastGpu,
    SmartGpuRam,
    Lightweight,
    TooLarge,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClassifiedModel {
    pub entry: CatalogModelEntry,
    pub fit_tier: FitTier,
    pub fit_badge: String,
    pub is_hero: bool,
    pub installed: bool,
    pub installed_path: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DownloadProgress {
    pub model_id: String,
    pub downloaded_bytes: u64,
    pub total_bytes: u64,
    pub phase: String,
    pub resumed: bool,
}

pub fn validate_safe_filename(filename: &str) -> CoreResult<()> {
    let trimmed = filename.trim();
    if trimmed.is_empty() || trimmed.contains('/') || trimmed.contains('\\') {
        return Err(CoreError::Validation(format!(
            "invalid model filename '{filename}': path separators are not allowed"
        )));
    }
    let mut comps = Path::new(trimmed).components();
    match (comps.next(), comps.next()) {
        (Some(Component::Normal(_)), None) => Ok(()),
        _ => Err(CoreError::Validation(format!(
            "invalid model filename '{filename}': must be a single normal filename"
        ))),
    }
}

pub fn validate_download_url(url_str: &str) -> CoreResult<()> {
    let parsed = reqwest::Url::parse(url_str)
        .map_err(|e| CoreError::Validation(format!("invalid download URL: {e}")))?;
    match parsed.scheme() {
        "https" => Ok(()),
        "http" => {
            let is_loopback = matches!(parsed.host_str(), Some("127.0.0.1" | "localhost" | "[::1]"));
            if is_loopback {
                Ok(())
            } else {
                Err(CoreError::Validation(
                    "model downloads require https:// URLs (http:// is allowed for loopback tests only)".into(),
                ))
            }
        }
        other => Err(CoreError::Validation(format!(
            "unsupported download URL scheme '{other}'"
        ))),
    }
}

pub fn parse_manifest_json(raw: &str) -> CoreResult<OmniManifest> {
    let manifest: OmniManifest = serde_json::from_str(raw)?;
    if manifest.models.is_empty() {
        return Err(CoreError::Validation(
            "omni_manifest.json contained zero models".into(),
        ));
    }
    for m in &manifest.models {
        validate_safe_filename(&m.filename)?;
        validate_download_url(&m.download_url)?;
    }
    Ok(manifest)
}

/// Built-in default catalog matching Tier-1 flagships so offline/first-run onboarding works
/// immediately. Entries without a release SHA-256 require refreshing a signed/verified
/// `omni_manifest.json` before starting a download (never shipping a fake empty-file hash).
pub fn builtin_default_manifest() -> OmniManifest {
    OmniManifest {
        schema_version: 1,
        updated_at: "2026-12-29T00:00:00Z".into(),
        models: vec![
            CatalogModelEntry {
                id: "muse-glimmer-1.5-30b-32g".into(),
                display_name: "Muse Glimmer 1.5 (30B)".into(),
                family: "muse-glimmer".into(),
                tagline: "Best all-around for coding, daily chat, vision, and EN/DE writing.".into(),
                filename: "muse-glimmer-1.5-30b-32g.omni".into(),
                download_url: "https://huggingface.co/radiance-omni/muse-glimmer-1.5-30b/resolve/main/muse-glimmer-1.5-30b-32g.omni".into(),
                sha256: String::new(),
                size_bytes: 25_200_000_000,
                min_vram_gb: 24.0,
                recommended_vram_gb: 30.0,
                min_total_memory_gb: 32.0,
                supports_vision: true,
                supports_tools: true,
                profiles: vec![
                    "auto".into(),
                    "auto_uncensored".into(),
                    "prose_en".into(),
                    "prose_de".into(),
                ],
                priority_rank: 10,
            },
            CatalogModelEntry {
                id: "muse-glimmer-1.5-30b-16g".into(),
                display_name: "Muse Glimmer 1.5 (30B · 16 GB)".into(),
                family: "muse-glimmer".into(),
                tagline: "Best all-around for 16 GB graphics cards — fast daily chat, coding & vision.".into(),
                filename: "muse-glimmer-1.5-30b-16g.omni".into(),
                download_url: "https://huggingface.co/radiance-omni/muse-glimmer-1.5-30b/resolve/main/muse-glimmer-1.5-30b-16g.omni".into(),
                sha256: String::new(),
                size_bytes: 14_800_000_000,
                min_vram_gb: 14.0,
                recommended_vram_gb: 15.5,
                min_total_memory_gb: 24.0,
                supports_vision: true,
                supports_tools: true,
                profiles: vec![
                    "auto".into(),
                    "auto_uncensored".into(),
                    "prose_en".into(),
                    "prose_de".into(),
                ],
                priority_rank: 15,
            },
            CatalogModelEntry {
                id: "qwen4-35b-a3b".into(),
                display_name: "Qwen4-35B-A3B".into(),
                family: "qwen4".into(),
                tagline: "Fast MoE powerhouse for coding, research, and offline documentation.".into(),
                filename: "qwen4-35b-a3b.omni".into(),
                download_url: "https://huggingface.co/radiance-omni/qwen4-35b-a3b/resolve/main/qwen4-35b-a3b.omni".into(),
                sha256: String::new(),
                size_bytes: 21_500_000_000,
                min_vram_gb: 14.0,
                recommended_vram_gb: 24.0,
                min_total_memory_gb: 32.0,
                supports_vision: false,
                supports_tools: true,
                profiles: vec![
                    "auto".into(),
                    "auto_uncensored".into(),
                    "prose_en".into(),
                    "prose_de".into(),
                ],
                priority_rank: 18,
            },
            CatalogModelEntry {
                id: "gemma-4-31b-it".into(),
                display_name: "Gemma 4 (31B)".into(),
                family: "gemma4".into(),
                tagline: "Natural writing, strong reasoning, and vision out of the box.".into(),
                filename: "gemma-4-31b-it.omni".into(),
                download_url: "https://huggingface.co/radiance-omni/gemma-4-31b-it/resolve/main/gemma-4-31b-it.omni".into(),
                sha256: String::new(),
                size_bytes: 21_900_000_000,
                min_vram_gb: 22.0,
                recommended_vram_gb: 28.0,
                min_total_memory_gb: 32.0,
                supports_vision: true,
                supports_tools: true,
                // Gemma-4-31B-it ships auto + auto_uncensored only (no prose_en/prose_de HATS)
                profiles: vec!["auto".into(), "auto_uncensored".into()],
                priority_rank: 20,
            },
            CatalogModelEntry {
                id: "qwen3.8-27b-16g".into(),
                display_name: "Qwen3.8-27B".into(),
                family: "qwen3.8".into(),
                tagline: "Sharp coding & structured reasoning with a compact footprint.".into(),
                filename: "qwen3.8-27b-16g.omni".into(),
                download_url: "https://huggingface.co/radiance-omni/qwen3.8-27b/resolve/main/qwen3.8-27b-16g.omni".into(),
                sha256: String::new(),
                size_bytes: 13_400_000_000,
                min_vram_gb: 14.0,
                recommended_vram_gb: 16.0,
                min_total_memory_gb: 24.0,
                supports_vision: false,
                supports_tools: true,
                profiles: vec![
                    "auto".into(),
                    "auto_uncensored".into(),
                    "prose_en".into(),
                    "prose_de".into(),
                ],
                priority_rank: 22,
            },
            CatalogModelEntry {
                id: "nemochonk-nano-95b".into(),
                display_name: "NemoChonk (95B)".into(),
                family: "nemochonk".into(),
                tagline: "Flagship intelligence for complex engineering and deep analysis.".into(),
                filename: "nemochonk-nano-95b.omni".into(),
                download_url: "https://huggingface.co/radiance-omni/nemochonk-nano-95b/resolve/main/nemochonk-nano-95b.omni".into(),
                sha256: String::new(),
                size_bytes: 55_200_000_000,
                min_vram_gb: 24.0,
                recommended_vram_gb: 60.0,
                min_total_memory_gb: 64.0,
                supports_vision: false,
                supports_tools: true,
                profiles: vec![
                    "auto".into(),
                    "auto_uncensored".into(),
                    "prose_en".into(),
                    "prose_de".into(),
                ],
                priority_rank: 5,
            },
            CatalogModelEntry {
                id: "dory2.0-4b".into(),
                display_name: "Dory 2.0 (4B)".into(),
                family: "dory2".into(),
                tagline: "Ultra-lightweight model that runs quickly on laptops and smaller GPUs.".into(),
                filename: "dory2.0-4b.omni".into(),
                download_url: "https://huggingface.co/radiance-omni/dory2.0-4b/resolve/main/dory2.0-4b.omni".into(),
                sha256: String::new(),
                size_bytes: 2_600_000_000,
                min_vram_gb: 0.0,
                recommended_vram_gb: 4.0,
                min_total_memory_gb: 8.0,
                supports_vision: false,
                supports_tools: true,
                profiles: vec!["auto".into(), "auto_uncensored".into()],
                priority_rank: 50,
            },
        ],
    }
}

/// Classifies each model in plain English for the user's detected hardware and marks
/// exactly ONE Hero ("Best for your computer") model when a runnable fit exists.
pub fn classify_catalog(
    manifest: &OmniManifest,
    hw: &HardwareInfo,
    models_dir: &Path,
) -> Vec<ClassifiedModel> {
    let total_mem_gb = hw.total_vram_gb + hw.ram_gb;
    let mut items: Vec<ClassifiedModel> = manifest
        .models
        .iter()
        .map(|entry| {
            let (fit_tier, fit_badge) = classify_fit(entry, hw.total_vram_gb, total_mem_gb);
            let installed = validate_safe_filename(&entry.filename).is_ok()
                && models_dir.join(&entry.filename).is_file();
            let candidate_path = models_dir.join(&entry.filename);
            ClassifiedModel {
                entry: entry.clone(),
                fit_tier,
                fit_badge,
                is_hero: false,
                installed,
                installed_path: if installed {
                    Some(candidate_path.display().to_string())
                } else {
                    None
                },
            }
        })
        .collect();

    items.sort_by(|a, b| {
        tier_order(a.fit_tier)
            .cmp(&tier_order(b.fit_tier))
            .then_with(|| a.entry.priority_rank.cmp(&b.entry.priority_rank))
    });

    if let Some(hero) = items.iter_mut().find(|m| m.fit_tier != FitTier::TooLarge) {
        hero.is_hero = true;
    }

    items
}

pub fn classify_fit(
    entry: &CatalogModelEntry,
    total_vram_gb: f64,
    total_mem_gb: f64,
) -> (FitTier, String) {
    if entry.size_bytes <= 4_500_000_000 && total_mem_gb >= entry.min_total_memory_gb {
        return (
            FitTier::Lightweight,
            "Lightweight · Saves disk & memory".to_string(),
        );
    }
    if total_vram_gb >= entry.recommended_vram_gb {
        return (
            FitTier::FastGpu,
            "Fast · Fits completely in GPU".to_string(),
        );
    }
    if total_vram_gb >= entry.min_vram_gb && total_mem_gb >= entry.min_total_memory_gb {
        return (
            FitTier::SmartGpuRam,
            "Smartest · Uses GPU + System RAM".to_string(),
        );
    }
    (
        FitTier::TooLarge,
        "Needs more memory than detected".to_string(),
    )
}

fn tier_order(tier: FitTier) -> u8 {
    match tier {
        FitTier::FastGpu => 0,
        FitTier::SmartGpuRam => 1,
        FitTier::Lightweight => 2,
        FitTier::TooLarge => 3,
    }
}

/// Ensures there is enough free disk space (`required_bytes + 1 GiB` safety margin) before downloading.
pub fn check_free_disk_space(available_bytes: u64, required_bytes: u64) -> CoreResult<()> {
    let needed = required_bytes.saturating_add(DISK_SAFETY_MARGIN_BYTES);
    if available_bytes < needed {
        let need_gb = needed as f64 / 1e9;
        let avail_gb = available_bytes as f64 / 1e9;
        return Err(CoreError::Validation(format!(
            "Not enough free disk space: need {need_gb:.1} GB, only {avail_gb:.1} GB available."
        )));
    }
    Ok(())
}

/// Computes lowercase hex SHA-256 of a file on disk using streaming I/O.
pub fn compute_file_sha256(path: &Path) -> CoreResult<String> {
    let mut file = fs::File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex::encode(hasher.finalize()))
}

fn validate_expected_sha256(sha: &str) -> CoreResult<()> {
    let trimmed = sha.trim();
    if trimmed.len() != 64 || !trimmed.chars().all(|c| c.is_ascii_hexdigit()) {
        return Err(CoreError::Validation(
            "model manifest entry is missing a valid 64-char SHA-256 release checksum; refresh omni_manifest.json before downloading".into(),
        ));
    }
    if trimmed.eq_ignore_ascii_case(EMPTY_FILE_SHA256) {
        return Err(CoreError::Validation(
            "refusing to download model with empty-file SHA-256 placeholder".into(),
        ));
    }
    Ok(())
}

/// Resumable HTTP Range downloader with pause/resume (`CancellationToken`) and non-blocking SHA-256 verification.
pub async fn download_model_resumable<F>(
    client: &reqwest::Client,
    entry: &CatalogModelEntry,
    dest_dir: &Path,
    available_disk_bytes: u64,
    cancel_token: CancellationToken,
    mut on_progress: F,
) -> CoreResult<PathBuf>
where
    F: FnMut(DownloadProgress),
{
    validate_safe_filename(&entry.filename)?;
    validate_download_url(&entry.download_url)?;
    validate_expected_sha256(&entry.sha256)?;

    fs::create_dir_all(dest_dir)?;
    let final_path = dest_dir.join(&entry.filename);
    let part_path = dest_dir.join(format!("{}.part", entry.filename));

    let existing_bytes = fs::metadata(&part_path).map(|m| m.len()).unwrap_or(0);
    let remaining_needed = entry.size_bytes.saturating_sub(existing_bytes);
    check_free_disk_space(available_disk_bytes, remaining_needed)?;

    let mut req = client.get(&entry.download_url);
    let mut resumed = false;
    if existing_bytes > 0 {
        req = req.header("Range", format!("bytes={existing_bytes}-"));
        resumed = true;
    }

    let response = req.send().await?;
    let status = response.status();

    // Handle 416 Range Not Satisfiable (e.g. `.part` already complete or larger than remote file)
    if status == reqwest::StatusCode::RANGE_NOT_SATISFIABLE && existing_bytes > 0 {
        let part_clone = part_path.clone();
        let actual_sha =
            tokio::task::spawn_blocking(move || compute_file_sha256(&part_clone))
                .await
                .map_err(|e| CoreError::Engine(format!("hash task failed: {e}")))??;
        if actual_sha.eq_ignore_ascii_case(&entry.sha256) {
            fs::rename(&part_path, &final_path)?;
            on_progress(DownloadProgress {
                model_id: entry.id.clone(),
                downloaded_bytes: existing_bytes,
                total_bytes: existing_bytes,
                phase: "ready".into(),
                resumed: true,
            });
            return Ok(final_path);
        }
        let _ = fs::remove_file(&part_path);
        return Err(CoreError::Validation(
            "partial download was out of range and failed checksum; removed partial file — retry download".into(),
        ));
    }

    if !status.is_success() && status != reqwest::StatusCode::PARTIAL_CONTENT {
        return Err(CoreError::Engine(format!(
            "download failed with HTTP {}",
            status.as_u16()
        )));
    }

    // Verify Content-Range offset matches `existing_bytes` when appending on 206 Partial Content.
    let valid_partial = if status == reqwest::StatusCode::PARTIAL_CONTENT && resumed {
        match response.headers().get(reqwest::header::CONTENT_RANGE) {
            Some(val) => val
                .to_str()
                .ok()
                .is_some_and(|s| s.starts_with(&format!("bytes {existing_bytes}-"))),
            None => true,
        }
    } else {
        false
    };

    let (mut file, mut downloaded) = if valid_partial {
        let f = OpenOptions::new().create(true).append(true).open(&part_path)?;
        (f, existing_bytes)
    } else {
        resumed = false;
        let f = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&part_path)?;
        (f, 0u64)
    };

    let total_bytes = response
        .content_length()
        .map(|len| len + downloaded)
        .unwrap_or(entry.size_bytes);

    let mut stream = response.bytes_stream();
    while let Some(chunk_res) = tokio::select! {
        biased;
        _ = cancel_token.cancelled() => {
            file.flush()?;
            on_progress(DownloadProgress {
                model_id: entry.id.clone(),
                downloaded_bytes: downloaded,
                total_bytes,
                phase: "paused".into(),
                resumed,
            });
            return Err(CoreError::Engine("download paused by user".into()));
        }
        item = stream.next() => item,
    } {
        let chunk = chunk_res?;
        file.write_all(&chunk)?;
        downloaded += chunk.len() as u64;
        on_progress(DownloadProgress {
            model_id: entry.id.clone(),
            downloaded_bytes: downloaded,
            total_bytes,
            phase: "downloading".into(),
            resumed,
        });
    }
    file.flush()?;
    drop(file);

    if downloaded == 0 {
        let _ = fs::remove_file(&part_path);
        return Err(CoreError::Validation(
            "downloaded file was empty (0 bytes); removed partial file".into(),
        ));
    }

    on_progress(DownloadProgress {
        model_id: entry.id.clone(),
        downloaded_bytes: downloaded,
        total_bytes,
        phase: "verifying".into(),
        resumed,
    });

    let part_clone = part_path.clone();
    let actual_sha = tokio::task::spawn_blocking(move || compute_file_sha256(&part_clone))
        .await
        .map_err(|e| CoreError::Engine(format!("hash task failed: {e}")))??;

    if !actual_sha.eq_ignore_ascii_case(&entry.sha256) {
        let _ = fs::remove_file(&part_path);
        return Err(CoreError::Validation(format!(
            "download verification failed (SHA-256 mismatch: expected {}, got {actual_sha}); corrupt file removed",
            entry.sha256
        )));
    }

    fs::rename(&part_path, &final_path)?;
    on_progress(DownloadProgress {
        model_id: entry.id.clone(),
        downloaded_bytes: downloaded,
        total_bytes,
        phase: "ready".into(),
        resumed,
    });
    Ok(final_path)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::GpuVendor;
    use tempfile::tempdir;

    #[test]
    fn hardware_fit_classifier_picks_appropriate_hero_per_vram_tier() {
        let dir = tempdir().unwrap();
        let manifest = builtin_default_manifest();

        let hw_16 = HardwareInfo {
            gpu_vendor: GpuVendor::Nvidia,
            gpu_name: "RTX 5070 Ti".into(),
            gpu_count: 1,
            vram_per_gpu_gb: 16.0,
            total_vram_gb: 16.0,
            ram_gb: 32.0,
            free_disk_gb: 250.0,
        };
        let list_16 = classify_catalog(&manifest, &hw_16, dir.path());
        let hero_16 = list_16.iter().find(|m| m.is_hero).unwrap();
        assert_eq!(hero_16.fit_tier, FitTier::FastGpu);
        assert_eq!(hero_16.entry.id, "muse-glimmer-1.5-30b-16g");
        assert_eq!(hero_16.fit_badge, "Fast · Fits completely in GPU");

        let hw_32 = HardwareInfo {
            gpu_vendor: GpuVendor::Amd,
            gpu_name: "AMD Radeon AI PRO R9700".into(),
            gpu_count: 1,
            vram_per_gpu_gb: 32.0,
            total_vram_gb: 32.0,
            ram_gb: 64.0,
            free_disk_gb: 400.0,
        };
        let list_32 = classify_catalog(&manifest, &hw_32, dir.path());
        let hero_32 = list_32.iter().find(|m| m.is_hero).unwrap();
        assert_eq!(hero_32.entry.id, "muse-glimmer-1.5-30b-32g");
        let nemo = list_32
            .iter()
            .find(|m| m.entry.id == "nemochonk-nano-95b")
            .unwrap();
        assert_eq!(nemo.fit_tier, FitTier::SmartGpuRam);
        assert_eq!(nemo.fit_badge, "Smartest · Uses GPU + System RAM");

        let gemma = list_32
            .iter()
            .find(|m| m.entry.id == "gemma-4-31b-it")
            .unwrap();
        assert_eq!(gemma.entry.profiles, vec!["auto", "auto_uncensored"]);
    }

    #[test]
    fn filename_traversal_and_placeholder_sha_are_rejected() {
        assert!(validate_safe_filename("../evil.omni").is_err());
        assert!(validate_safe_filename("/etc/passwd").is_err());
        assert!(validate_safe_filename("nested/model.omni").is_err());
        assert!(validate_safe_filename("valid-model.omni").is_ok());

        assert!(validate_expected_sha256("").is_err());
        assert!(validate_expected_sha256(EMPTY_FILE_SHA256).is_err());
        assert!(validate_download_url("http://example.com/model.omni").is_err());
        assert!(validate_download_url("https://huggingface.co/model.omni").is_ok());
    }

    #[test]
    fn disk_space_check_and_sha256_verification() {
        assert!(check_free_disk_space(10_000_000_000, 5_000_000_000).is_ok());
        assert!(check_free_disk_space(5_000_000_000, 5_000_000_000).is_err());

        let dir = tempdir().unwrap();
        let file = dir.path().join("sample.omni");
        fs::write(&file, b"radiance-omni").unwrap();
        let digest = compute_file_sha256(&file).unwrap();
        assert_eq!(digest.len(), 64);
    }

    #[tokio::test]
    async fn resumable_download_supports_range_resume_and_sha256_verify() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        let payload = b"RADIANCE_OMNI_RESUMABLE_BUNDLE_PAYLOAD_1234567890".to_vec();
        let expected_sha = hex::encode(Sha256::digest(&payload));

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let server_payload = payload.clone();
        let server_task = tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut req_buf = [0u8; 1024];
            let n = socket.read(&mut req_buf).await.unwrap();
            let req_str = String::from_utf8_lossy(&req_buf[..n]);
            let start = req_str
                .lines()
                .find_map(|l| {
                    let lower = l.to_ascii_lowercase();
                    if lower.starts_with("range: bytes=") {
                        lower
                            .trim_start_matches("range: bytes=")
                            .trim_end_matches('-')
                            .parse::<usize>()
                            .ok()
                    } else {
                        None
                    }
                })
                .unwrap_or(0);
            let slice = &server_payload[start..];
            let total = server_payload.len();
            let end = total - 1;
            let header = format!(
                "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {start}-{end}/{total}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                slice.len()
            );
            socket.write_all(header.as_bytes()).await.unwrap();
            socket.write_all(slice).await.unwrap();
        });

        let dir = tempdir().unwrap();
        let part_path = dir.path().join("test.omni.part");
        fs::write(&part_path, &payload[..12]).unwrap();

        let entry = CatalogModelEntry {
            id: "test-model".into(),
            display_name: "Test Model".into(),
            family: "test".into(),
            tagline: "test".into(),
            filename: "test.omni".into(),
            download_url: format!("http://{addr}/test.omni"),
            sha256: expected_sha,
            size_bytes: payload.len() as u64,
            min_vram_gb: 0.0,
            recommended_vram_gb: 0.0,
            min_total_memory_gb: 1.0,
            supports_vision: false,
            supports_tools: true,
            profiles: vec!["auto".into()],
            priority_rank: 1,
        };

        let mut phases = Vec::new();
        let final_path = download_model_resumable(
            &reqwest::Client::new(),
            &entry,
            dir.path(),
            10_000_000_000,
            CancellationToken::new(),
            |p| phases.push((p.phase, p.resumed)),
        )
        .await
        .unwrap();
        server_task.await.unwrap();

        assert_eq!(fs::read(&final_path).unwrap(), payload);
        assert!(phases.iter().any(|(ph, res)| ph == "downloading" && *res));
        assert!(phases.iter().any(|(ph, _)| ph == "ready"));
    }
}
