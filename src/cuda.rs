//! The CUDA driver API, and nothing above it.
//!
//! `nvcuda.dll` (Windows) or `libcuda.so.1` (Linux) is part of the NVIDIA
//! driver, so it is on every machine with an NVIDIA card. It is opened by
//! name at run time: a machine without it gets a sentence, not a loader
//! dialog. The kernels are the fatbin built from kernels/loopmap.cu and
//! carried inside this executable.

use crate::gpu::A;
use std::collections::HashMap;
use std::ffi::{c_char, c_void, CString};
use std::sync::OnceLock;

static FATBIN: &[u8] = include_bytes!(concat!(env!("CARGO_MANIFEST_DIR"), "/kernels/loopmap.fatbin"));

type Rc = i32;
type Ptr = *mut c_void;

struct Api {
    init: unsafe extern "C" fn(u32) -> Rc,
    device_get: unsafe extern "C" fn(*mut i32, i32) -> Rc,
    device_name: unsafe extern "C" fn(*mut c_char, i32, i32) -> Rc,
    device_attr: unsafe extern "C" fn(*mut i32, i32, i32) -> Rc,
    ctx_create: unsafe extern "C" fn(*mut Ptr, u32, i32) -> Rc,
    module_load: unsafe extern "C" fn(*mut Ptr, *const c_void) -> Rc,
    module_fn: unsafe extern "C" fn(*mut Ptr, Ptr, *const c_char) -> Rc,
    mem_alloc: unsafe extern "C" fn(*mut u64, usize) -> Rc,
    mem_free: unsafe extern "C" fn(u64) -> Rc,
    h2d: unsafe extern "C" fn(u64, *const c_void, usize) -> Rc,
    d2h: unsafe extern "C" fn(*mut c_void, u64, usize) -> Rc,
    d2d: unsafe extern "C" fn(u64, u64, usize) -> Rc,
    memset8: unsafe extern "C" fn(u64, u8, usize) -> Rc,
    mem_info: unsafe extern "C" fn(*mut usize, *mut usize) -> Rc,
    launch: unsafe extern "C" fn(Ptr, u32, u32, u32, u32, u32, u32, u32, Ptr, *mut Ptr, *mut Ptr) -> Rc,
    sync: unsafe extern "C" fn() -> Rc,
}
unsafe impl Send for Api {}
unsafe impl Sync for Api {}
static API: OnceLock<Api> = OnceLock::new();

#[cfg(windows)]
mod dl {
    use std::ffi::{c_char, c_void};
    extern "system" {
        fn LoadLibraryA(name: *const c_char) -> *mut c_void;
        fn GetProcAddress(lib: *mut c_void, name: *const c_char) -> *mut c_void;
    }
    pub const NAMES: &[&str] = &["nvcuda.dll\0"];
    pub unsafe fn open(name: &str) -> *mut c_void { LoadLibraryA(name.as_ptr() as *const c_char) }
    pub unsafe fn sym(lib: *mut c_void, name: *const c_char) -> *mut c_void { GetProcAddress(lib, name) }
}
#[cfg(not(windows))]
mod dl {
    use std::ffi::{c_char, c_void};
    extern "C" {
        fn dlopen(name: *const c_char, flag: i32) -> *mut c_void;
        fn dlsym(lib: *mut c_void, name: *const c_char) -> *mut c_void;
    }
    pub const NAMES: &[&str] = &["libcuda.so.1\0", "libcuda.so\0"];
    pub unsafe fn open(name: &str) -> *mut c_void { dlopen(name.as_ptr() as *const c_char, 2) }
    pub unsafe fn sym(lib: *mut c_void, name: *const c_char) -> *mut c_void { dlsym(lib, name) }
}

fn code(rc: Rc) -> &'static str {
    match rc {
        1 => "invalid value",
        2 => "out of memory",
        3 => "not initialized",
        100 => "no CUDA device",
        101 => "invalid device",
        200 => "invalid kernel image",
        201 => "invalid context",
        209 => "no kernel image for this card",
        218 => "kernel image built for a newer driver",
        300 => "invalid source",
        400 => "invalid handle",
        500 => "kernel not found",
        700 => "illegal address in a kernel",
        701 => "launch out of resources",
        702 => "launch timed out",
        719 => "launch failed",
        999 => "unknown error",
        _ => "error",
    }
}
fn ck(rc: Rc, what: &str) -> Result<(), String> {
    if rc == 0 { Ok(()) } else { Err(format!("cuda: {what}: {} (code {rc})", code(rc))) }
}

/// The driver, opened. One context, one module of kernels.
pub struct Cuda {
    module: Ptr,
    funcs: HashMap<&'static str, Ptr>,
}

/// Give card memory back. Free of the context: a buffer may outlive a borrow of it.
pub fn free(ptr: u64) {
    if let Some(api) = API.get() {
        unsafe { (api.mem_free)(ptr) };
    }
}

impl Cuda {
    /// The first card and its name.
    pub fn open() -> Result<(Cuda, String), String> {
        let api = match API.get() {
            Some(a) => a,
            None => {
                let a = unsafe { load()? };
                API.get_or_init(|| a)
            }
        };
        unsafe {
            ck((api.init)(0), "start")?;
            let mut dev = 0i32;
            ck((api.device_get)(&mut dev, 0), "find the card")?;
            let mut raw = [0 as c_char; 128];
            ck((api.device_name)(raw.as_mut_ptr(), 128, dev), "name the card")?;
            let name: String = raw.iter().take_while(|c| **c != 0).map(|c| *c as u8 as char).collect();
            let (mut major, mut minor) = (0i32, 0i32);
            ck((api.device_attr)(&mut major, 75, dev), "read the card's generation")?;
            ck((api.device_attr)(&mut minor, 76, dev), "read the card's generation")?;
            if major < 8 {
                return Err(format!(
                    "{name} is compute capability {major}.{minor}; the bf16 tensor-core kernels need 8.0 (RTX 30 series, A-series) or newer"
                ));
            }
            let mut ctx: Ptr = std::ptr::null_mut();
            ck((api.ctx_create)(&mut ctx, 0, dev), "make a context")?;
            let mut module: Ptr = std::ptr::null_mut();
            ck((api.module_load)(&mut module, FATBIN.as_ptr() as *const c_void), "load the kernels")?;
            Ok((Cuda { module, funcs: HashMap::new() }, name))
        }
    }

    /// (free, total) bytes on the card, as the driver sees them now.
    pub fn mem(&self) -> (usize, usize) {
        let (mut free, mut total) = (0usize, 0usize);
        unsafe { (API.get().unwrap().mem_info)(&mut free, &mut total) };
        (free, total)
    }

    pub fn alloc(&self, bytes: usize) -> Result<u64, String> {
        let mut ptr = 0u64;
        let rc = unsafe { (API.get().unwrap().mem_alloc)(&mut ptr, bytes) };
        if rc != 0 {
            let (free, _) = self.mem();
            // With room on the card it is Windows that said no: card memory is charged to its commit limit.
            let whose = if free > bytes + (256 << 20) { ": the system has no memory left to back it (close programs or enlarge the page file)" } else { "" };
            return Err(format!("cuda: out of memory: could not allocate {} MiB ({} MiB free on the card){whose}", bytes >> 20, free >> 20));
        }
        Ok(ptr)
    }
    pub fn zero(&self, ptr: u64, bytes: usize) -> Result<(), String> {
        ck(unsafe { (API.get().unwrap().memset8)(ptr, 0, bytes) }, "clear")
    }
    pub fn write(&self, dst: u64, data: &[u8]) -> Result<(), String> {
        ck(unsafe { (API.get().unwrap().h2d)(dst, data.as_ptr() as *const c_void, data.len()) }, "copy to the card")
    }
    pub fn read(&self, src: u64, out: &mut [u8]) -> Result<(), String> {
        ck(unsafe { (API.get().unwrap().d2h)(out.as_mut_ptr() as *mut c_void, src, out.len()) }, "copy from the card")
    }
    pub fn copy(&self, dst: u64, src: u64, bytes: usize) -> Result<(), String> {
        ck(unsafe { (API.get().unwrap().d2d)(dst, src, bytes) }, "copy on the card")
    }
    pub fn sync(&self) -> Result<(), String> {
        ck(unsafe { (API.get().unwrap().sync)() }, "wait for the card")
    }

    /// Start a kernel. `grid` and `block` are (x, y); z is 1.
    pub fn run(&mut self, name: &'static str, grid: (usize, usize), block: u32, args: &[A]) -> Result<(), String> {
        let api = API.get().unwrap();
        let f = match self.funcs.get(name) {
            Some(f) => *f,
            None => {
                let c = CString::new(name).unwrap();
                let mut f: Ptr = std::ptr::null_mut();
                ck(unsafe { (api.module_fn)(&mut f, self.module, c.as_ptr()) }, name)?;
                self.funcs.insert(name, f);
                f
            }
        };
        if grid.0 == 0 || grid.1 == 0 {
            return Ok(());
        }
        let mut store: Vec<u64> = args
            .iter()
            .map(|a| match *a {
                A::P(p) => p,
                A::I(i) => i as u32 as u64,
                A::F(x) => x.to_bits() as u64,
            })
            .collect();
        let mut ptrs: Vec<Ptr> = store.iter_mut().map(|s| s as *mut u64 as Ptr).collect();
        let rc = unsafe {
            (api.launch)(f, grid.0 as u32, grid.1 as u32, 1, block, 1, 1, 0, std::ptr::null_mut(), ptrs.as_mut_ptr(), std::ptr::null_mut())
        };
        ck(rc, name)
    }
}

unsafe fn load() -> Result<Api, String> {
    let mut lib: *mut c_void = std::ptr::null_mut();
    for n in dl::NAMES {
        lib = dl::open(n);
        if !lib.is_null() {
            break;
        }
    }
    if lib.is_null() {
        return Err("no NVIDIA driver on this machine (nvcuda.dll / libcuda.so.1 could not be opened)".into());
    }
    macro_rules! f {
        ($name:literal) => {{
            let p = dl::sym(lib, concat!($name, "\0").as_ptr() as *const c_char);
            if p.is_null() {
                return Err(format!("the NVIDIA driver has no {}; it is too old", $name));
            }
            std::mem::transmute(p)
        }};
    }
    Ok(Api {
        init: f!("cuInit"),
        device_get: f!("cuDeviceGet"),
        device_name: f!("cuDeviceGetName"),
        device_attr: f!("cuDeviceGetAttribute"),
        ctx_create: f!("cuCtxCreate_v2"),
        module_load: f!("cuModuleLoadData"),
        module_fn: f!("cuModuleGetFunction"),
        mem_alloc: f!("cuMemAlloc_v2"),
        mem_free: f!("cuMemFree_v2"),
        h2d: f!("cuMemcpyHtoD_v2"),
        d2h: f!("cuMemcpyDtoH_v2"),
        d2d: f!("cuMemcpyDtoD_v2"),
        memset8: f!("cuMemsetD8_v2"),
        mem_info: f!("cuMemGetInfo_v2"),
        launch: f!("cuLaunchKernel"),
        sync: f!("cuCtxSynchronize"),
    })
}
