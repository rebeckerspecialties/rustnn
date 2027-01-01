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

/// Memory, processor time and energy of this process. Zero where the system does not say.
#[derive(serde::Serialize, Clone, Copy, Debug, Default)]
pub struct Usage {
    /// The physical footprint, the figure iOS holds an app to, and its highest value so far.
    pub footprint_bytes: u64,
    pub peak_footprint_bytes: u64,
    /// Memory charged to the process for the Neural Engine, and its highest value so far.
    pub neural_bytes: u64,
    pub peak_neural_bytes: u64,
    /// Resident memory, including clean pages of mapped files.
    pub resident_bytes: u64,
    /// Processor time of all threads, and the part spent on performance cores.
    pub cpu_ms: f64,
    pub performance_core_ms: f64,
    /// Energy the system attributes to the processor time of this process.
    pub cpu_energy_mj: f64,
}

impl Usage {
    #[cfg(target_vendor = "apple")]
    pub fn now() -> Self {
        /// `struct rusage_info_v6` of `<sys/resource.h>`: a UUID, then 64-bit counters.
        #[repr(C)]
        struct Info {
            uuid: [u8; 16],
            counters: [u64; 56],
        }
        #[repr(C)]
        struct Timebase {
            numer: u32,
            denom: u32,
        }
        unsafe extern "C" {
            fn getpid() -> i32;
            fn proc_pid_rusage(pid: i32, flavor: i32, buffer: *mut std::ffi::c_void) -> i32;
            fn mach_timebase_info(info: *mut Timebase) -> i32;
            fn malloc_zone_pressure_relief(zone: *mut std::ffi::c_void, goal: usize) -> usize;
        }
        let mut info = Info {
            uuid: [0; 16],
            counters: [0; 56],
        };
        let mut timebase = Timebase { numer: 1, denom: 1 };
        // SAFETY: the first call returns freed heap pages to the system, so that they are not
        // counted; the others fill the structure they are given. Flavor 6 is `rusage_info_v6`.
        let known = unsafe {
            malloc_zone_pressure_relief(std::ptr::null_mut(), 0);
            mach_timebase_info(&raw mut timebase);
            proc_pid_rusage(getpid(), 6, (&raw mut info).cast()) == 0
        };
        if !known {
            return Self::default();
        }
        let at = |index: usize| info.counters[index];
        let ms =
            |ticks: u64| ticks as f64 * f64::from(timebase.numer) / f64::from(timebase.denom) / 1e6;
        Self {
            resident_bytes: at(6),
            footprint_bytes: at(7),
            peak_footprint_bytes: at(28),
            cpu_ms: ms(at(0) + at(1)),
            performance_core_ms: ms(at(36) + at(37)),
            cpu_energy_mj: at(40) as f64 / 1e6,
            neural_bytes: at(44),
            peak_neural_bytes: at(45),
        }
    }

    #[cfg(not(target_vendor = "apple"))]
    pub fn now() -> Self {
        Self::default()
    }

    /// Processor time and energy per step since `before`, for `steps` steps.
    pub fn per_step(&self, before: &Self, steps: usize) -> Value {
        let per = |now: f64, then: f64| (now - then) / steps as f64;
        json!({
            "cpu_ms": per(self.cpu_ms, before.cpu_ms),
            "performance_core_ms": per(self.performance_core_ms, before.performance_core_ms),
            "cpu_energy_mj": per(self.cpu_energy_mj, before.cpu_energy_mj),
        })
    }
}
