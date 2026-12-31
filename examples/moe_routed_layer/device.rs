//! Paths and result reporting shared by the command line and the iOS app host.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde_json::{Value, json};

const ON_DEVICE: bool = cfg!(any(
    target_os = "ios",
    target_os = "tvos",
    target_os = "watchos"
));

/// An input path: relative to the app bundle on a device, unchanged elsewhere.
pub fn input_path(path: &Path) -> PathBuf {
    match std::env::current_exe() {
        Ok(executable) if ON_DEVICE => executable
            .parent()
            .map_or_else(|| path.to_path_buf(), |bundle| bundle.join(path)),
        _ => path.to_path_buf(),
    }
}

/// An output path: relative to the app's caches on a device, unchanged elsewhere.
pub fn output_path(path: &Path) -> PathBuf {
    match std::env::var_os("HOME") {
        Some(home) if ON_DEVICE => PathBuf::from(home).join("Library/Caches").join(path),
        _ => path.to_path_buf(),
    }
}

/// Writes the report, or the error in its place so that a caller waiting for the file of a
/// device run always gets one, and ends a command-line process with status 1 on failure.
///
/// `verdict` turns a finished report into an error when a check in it failed. The report is
/// written either way, with the outcome under `ok` and `error`.
pub fn finish(
    result: Result<Value>,
    path: Option<&Path>,
    verdict: impl FnOnce(&Value) -> Result<()>,
) {
    let (mut report, error) = match result {
        Ok(report) => {
            let error = verdict(&report).err();
            (report, error)
        }
        Err(error) => (json!({}), Some(error)),
    };
    report["ok"] = json!(error.is_none());
    if let Some(error) = &error {
        report["error"] = json!(format!("{error:#}"));
        eprintln!("error: {error:#}");
    }
    let written = path.map(|path| write(&report, &output_path(path)));
    if let Some(Err(error)) = &written {
        eprintln!("error: {error:#}");
    }
    if !ON_DEVICE && (error.is_some() || matches!(written, Some(Err(_)))) {
        std::process::exit(1);
    }
}

fn write(report: &Value, path: &Path) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(path, serde_json::to_string_pretty(report)?)
        .with_context(|| format!("writing {}", path.display()))?;
    println!("wrote {}", path.display());
    Ok(())
}
