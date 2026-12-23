//! Environment switches, read once per process.
//!
//! This is the only module of the driver that reads the environment: the
//! draw, bind and submit paths read a field. A change to the environment
//! after the first use has no effect. `docs/a5vk-debugging.md` lists every
//! switch; a test compares that list with [`Settings::read`].

use std::ffi::OsString;
use std::path::PathBuf;
use std::sync::OnceLock;
use std::time::Duration;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Settings {
    // Diagnostics
    pub debug: bool,
    pub profile: bool,
    pub batch_stats: bool,
    pub op_profile: bool,
    pub op_profile_frames: u64,
    pub trace: Option<PathBuf>,
    pub trace_slow_ms: Option<u64>,
    pub dump_dir: Option<PathBuf>,
    pub devcoredump_root: PathBuf,
    pub frame_log: Option<PathBuf>,
    // Paths and the shader compiler
    pub render_node: PathBuf,
    pub compiler_lib: Option<PathBuf>,
    pub compiler_worker: Option<PathBuf>,
    pub compiler_timeout: Duration,
    // Advertised features
    pub bc: bool,
    pub d24s8: bool,
    pub cube_array: bool,
    pub sampled_msaa: bool,
    pub occlusion_precise: bool,
    pub stage_descriptor_maps: bool,
    // Execution
    pub cache_shader_code: bool,
    pub cache_draw_bos: bool,
    /// Barriers reuse their buffer only with an explicit
    /// `A5VK_CACHE_DRAW_BOS=1`; draws do so unless it is `0`.
    pub cache_barrier_bos: bool,
    pub cache_draw_mappings: bool,
    pub reuse_ubo_mappings: bool,
    /// The GPU loads uniform constants from the buffer; see `UboData::Memory`.
    pub gpu_uniforms: bool,
    pub gpu_buffer_copies: bool,
    /// Prepare a submit while the GPU does the one before it.
    pub overlap_submits: bool,
    pub flush_every_submit: bool,
    pub defer_redundant_barriers: bool,
    /// Barriers submit nothing; see `HazardTracker::defer_barrier`.
    pub pending_barriers: bool,
    /// Submissions and presents run on the queue thread.
    pub async_submit: bool,
    pub cpu_clear: bool,
    pub page_runs: bool,
    pub shader_depth_copy: bool,
    pub no_dmabuf: bool,
    pub lrz_reset: bool,
    pub ccu_cntl: u32,
    pub blit2d_ccu_cntl: u32,
}

const DEFAULT_COMPILER_TIMEOUT_MS: u64 = 10_000;
const COMPILER_TIMEOUT_RANGE_MS: (u64, u64) = (100, 300_000);

impl Settings {
    /// Whether a second thread waits for the GPU.
    pub fn overlaps_submits(&self) -> bool {
        self.async_submit && self.overlap_submits
    }

    /// Fill the structure from `get`, which returns the value of a variable.
    pub fn read(get: impl Fn(&str) -> Option<OsString>) -> Self {
        let present = |name: &str| get(name).is_some();
        // On by default: only the exact value "0" turns the switch off.
        let unless_zero = |name: &str| get(name).is_none_or(|value| value != "0");
        // Off by default: only the exact value "1" turns the switch on.
        let only_one = |name: &str| get(name).is_some_and(|value| value == "1");
        let text = |name: &str| get(name).and_then(|value| value.into_string().ok());
        let path = |name: &str| get(name).map(PathBuf::from);
        let hex = |name: &str, default: u32| {
            text(name)
                .and_then(|value| u32::from_str_radix(value.trim_start_matches("0x"), 16).ok())
                .unwrap_or(default)
        };
        let timeout_ms = text("A5VK_COMPILER_TIMEOUT_MS")
            .and_then(|value| value.trim().parse::<u64>().ok())
            .map_or(DEFAULT_COMPILER_TIMEOUT_MS, |value| {
                value.clamp(COMPILER_TIMEOUT_RANGE_MS.0, COMPILER_TIMEOUT_RANGE_MS.1)
            });
        Self {
            debug: present("A5VK_DEBUG"),
            profile: present("A5VK_PROFILE"),
            batch_stats: present("A5VK_BATCH_STATS"),
            op_profile: present("A5VK_OP_PROFILE"),
            op_profile_frames: text("A5VK_OP_PROFILE_FRAMES")
                .and_then(|value| value.parse().ok())
                .filter(|frames| *frames > 0)
                .unwrap_or(30),
            trace: path("A5VK_TRACE").filter(|path| !path.as_os_str().is_empty()),
            trace_slow_ms: text("A5VK_TRACE_SLOW_MS").and_then(|value| value.trim().parse().ok()),
            dump_dir: path("A5VK_DUMP_DIR"),
            devcoredump_root: path("A5VK_DEVCOREDUMP_ROOT")
                .unwrap_or_else(|| "/sys/class/devcoredump".into()),
            frame_log: path("XP8_ICED_FRAME_LOG"),
            render_node: path("A5VK_DRM_RENDER_NODE")
                .unwrap_or_else(|| "/dev/dri/renderD128".into()),
            compiler_lib: path("A5VK_COMPILER_LIB"),
            compiler_worker: path("A5VK_COMPILER_WORKER").filter(|path| !path.as_os_str().is_empty()),
            compiler_timeout: Duration::from_millis(timeout_ms),
            bc: unless_zero("A5VK_BC"),
            d24s8: unless_zero("A5VK_D24S8"),
            cube_array: unless_zero("A5VK_CUBE_ARRAY"),
            sampled_msaa: unless_zero("A5VK_SAMPLED_MSAA"),
            occlusion_precise: unless_zero("A5VK_OCCLUSION_PRECISE"),
            stage_descriptor_maps: unless_zero("A5VK_STAGE_DESCRIPTOR_MAPS"),
            cache_shader_code: unless_zero("A5VK_CACHE_SHADER_CODE"),
            cache_draw_bos: unless_zero("A5VK_CACHE_DRAW_BOS"),
            cache_barrier_bos: only_one("A5VK_CACHE_DRAW_BOS"),
            cache_draw_mappings: unless_zero("A5VK_CACHE_DRAW_MAPPINGS"),
            reuse_ubo_mappings: only_one("A5VK_REUSE_UBO_MAPPINGS"),
            gpu_uniforms: unless_zero("A5VK_GPU_UNIFORMS"),
            gpu_buffer_copies: unless_zero("A5VK_GPU_BUFFER_COPIES"),
            overlap_submits: unless_zero("A5VK_OVERLAP_SUBMITS"),
            flush_every_submit: unless_zero("A5VK_FLUSH_EVERY_SUBMIT"),
            defer_redundant_barriers: only_one("A5VK_DEFER_REDUNDANT_BARRIERS"),
            pending_barriers: unless_zero("A5VK_PENDING_BARRIERS"),
            async_submit: unless_zero("A5VK_ASYNC_SUBMIT"),
            cpu_clear: present("A5VK_CPU_CLEAR"),
            page_runs: present("A5VK_PAGE_RUNS"),
            shader_depth_copy: !unless_zero("A5VK_CPU_DEPTH_COPY"),
            no_dmabuf: present("A5VK_NO_DMABUF"),
            lrz_reset: unless_zero("A5VK_LRZ_RESET"),
            ccu_cntl: hex("A5VK_CCU_CNTL", 0x0005_6080),
            blit2d_ccu_cntl: hex("A5VK_BLIT2D_CCU_CNTL", 0x1000_0000),
        }
    }
}

/// The settings of this process.
#[inline]
pub fn get() -> &'static Settings {
    static SETTINGS: OnceLock<Settings> = OnceLock::new();
    SETTINGS.get_or_init(|| Settings::read(|name| std::env::var_os(name)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::collections::BTreeSet;
    use std::path::Path;

    fn with(values: &[(&str, &str)]) -> Settings {
        Settings::read(|name| values.iter().find(|(key, _)| *key == name).map(|(_, value)| value.into()))
    }

    #[test]
    fn defaults() {
        assert_eq!(with(&[]), Settings {
            debug: false,
            profile: false,
            batch_stats: false,
            op_profile: false,
            op_profile_frames: 30,
            trace: None,
            trace_slow_ms: None,
            dump_dir: None,
            devcoredump_root: "/sys/class/devcoredump".into(),
            frame_log: None,
            render_node: "/dev/dri/renderD128".into(),
            compiler_lib: None,
            compiler_worker: None,
            compiler_timeout: Duration::from_secs(10),
            bc: true,
            d24s8: true,
            cube_array: true,
            sampled_msaa: true,
            occlusion_precise: true,
            stage_descriptor_maps: true,
            cache_shader_code: true,
            cache_draw_bos: true,
            cache_barrier_bos: false,
            cache_draw_mappings: true,
            reuse_ubo_mappings: false,
            gpu_uniforms: true,
            gpu_buffer_copies: true,
            overlap_submits: true,
            flush_every_submit: true,
            defer_redundant_barriers: false,
            pending_barriers: true,
            async_submit: true,
            cpu_clear: false,
            page_runs: false,
            shader_depth_copy: false,
            no_dmabuf: false,
            lrz_reset: true,
            ccu_cntl: 0x0005_6080,
            blit2d_ccu_cntl: 0x1000_0000,
        });
    }

    #[test]
    fn switch_values() {
        // Presence switches accept any value, as before, including "0".
        assert!(with(&[("A5VK_DEBUG", "0")]).debug);
        assert!(!with(&[("A5VK_BC", "0")]).bc);
        assert!(with(&[("A5VK_BC", "")]).bc);
        assert!(!with(&[("A5VK_OCCLUSION_PRECISE", "0")]).occlusion_precise);
        assert!(!with(&[("A5VK_PENDING_BARRIERS", "0")]).pending_barriers);
        assert!(with(&[("A5VK_CPU_DEPTH_COPY", "0")]).shader_depth_copy);
        assert!(!with(&[("A5VK_CPU_DEPTH_COPY", "1")]).shader_depth_copy);
        for (value, draws, barriers) in [("0", false, false), ("1", true, true), ("x", true, false)] {
            let settings = with(&[("A5VK_CACHE_DRAW_BOS", value)]);
            assert_eq!((settings.cache_draw_bos, settings.cache_barrier_bos), (draws, barriers));
        }
    }

    #[test]
    fn parsed_values() {
        assert_eq!(with(&[("A5VK_CCU_CNTL", "0x10")]).ccu_cntl, 0x10);
        assert_eq!(with(&[("A5VK_CCU_CNTL", "zz")]).ccu_cntl, 0x0005_6080);
        assert_eq!(with(&[("A5VK_OP_PROFILE_FRAMES", "0")]).op_profile_frames, 30);
        assert_eq!(with(&[("A5VK_OP_PROFILE_FRAMES", "5")]).op_profile_frames, 5);
        assert_eq!(with(&[("A5VK_COMPILER_WORKER", "")]).compiler_worker, None);
        assert_eq!(with(&[("A5VK_TRACE_SLOW_MS", "33")]).trace_slow_ms, Some(33));
        assert_eq!(with(&[("A5VK_TRACE_SLOW_MS", "-1")]).trace_slow_ms, None);
        for (value, ms) in [("bad", 10_000), (" 2500 ", 2500), ("1", 100), ("999999999", 300_000)] {
            assert_eq!(with(&[("A5VK_COMPILER_TIMEOUT_MS", value)]).compiler_timeout, Duration::from_millis(ms));
        }
    }

    #[test]
    fn documented_switches_match() {
        let read = RefCell::new(BTreeSet::new());
        Settings::read(|name| {
            read.borrow_mut().insert(name.to_owned());
            None
        });
        let document = include_str!("../../../docs/a5vk-debugging.md");
        let table = document.split("## Environment switches").nth(1).expect("section")
            .split("\n## ").next().unwrap();
        let documented: BTreeSet<String> = table.lines()
            .filter_map(|line| line.strip_prefix("| `")?.split('`').next().map(str::to_owned))
            .collect();
        assert_eq!(documented, read.into_inner());
    }

    #[test]
    fn no_other_module_reads_the_environment() {
        let sources = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        for entry in std::fs::read_dir(sources).unwrap() {
            let path = entry.unwrap().path();
            if path.extension().is_some_and(|ext| ext == "rs") && !path.ends_with("settings.rs") {
                let text = std::fs::read_to_string(&path).unwrap();
                assert!(!text.contains("env::var"), "{} reads the environment", path.display());
            }
        }
    }
}
