//! The card, whichever driver reaches it.
//!
//! The model speaks to one `Gpu`: memory by address, kernels by name. Behind
//! it is the CUDA driver (src/cuda.rs) or, in a build with `--features
//! vulkan`, compute shaders through wgpu (src/vk.rs). An address is a plain
//! number on both, so the model adds byte offsets to it without knowing
//! which it has.

use crate::cuda;
#[cfg(feature = "vulkan")]
use crate::vk;
use std::cell::Cell;

/// One kernel argument.
#[derive(Clone, Copy)]
pub enum A {
    P(u64),
    I(i32),
    F(f32),
}

/// Which driver to reach the card through.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum Backend {
    /// CUDA where it opens, else Vulkan.
    #[default]
    Auto,
    Cuda,
    Vulkan,
    /// Vulkan without tensor cores: what a card that has none runs, for comparing.
    VulkanPlain,
}
impl Backend {
    pub fn parse(s: &str) -> Result<Backend, String> {
        match s {
            "auto" => Ok(Backend::Auto),
            "cuda" => Ok(Backend::Cuda),
            "vulkan" | "vk" => Ok(Backend::Vulkan),
            "vulkan-plain" => Ok(Backend::VulkanPlain),
            _ => Err(format!("--backend {s}: expected auto, cuda, vulkan or vulkan-plain")),
        }
    }
}

/// Addresses with this bit are the Vulkan backend's own (a buffer number and
/// an offset); the CUDA driver never hands one out.
pub const VIRTUAL: u64 = 1 << 63;

/// Memory on the card. Freed when dropped.
pub struct Buf {
    pub ptr: u64,
    pub bytes: usize,
}
impl Buf {
    /// The address `bytes` further in.
    pub fn at(&self, bytes: usize) -> u64 {
        debug_assert!(bytes <= self.bytes);
        self.ptr + bytes as u64
    }
}
impl Drop for Buf {
    fn drop(&mut self) {
        if self.ptr & VIRTUAL != 0 {
            #[cfg(feature = "vulkan")]
            vk::release(self.ptr);
        } else if self.ptr != 0 {
            cuda::free(self.ptr);
        }
    }
}

enum Back {
    Cuda(cuda::Cuda),
    #[cfg(feature = "vulkan")]
    Vk(Box<vk::Vk>),
}

pub struct Gpu {
    back: Back,
    pub name: String,
    /// Bytes this process holds now, and the most it has held.
    pub held: Cell<usize>,
    pub peak: Cell<usize>,
    /// How fast the matrix products and the attention run here, as a share
    /// of the rate the plan's timings were measured at (CUDA, RTX 4060 Ti).
    pub speed: (f64, f64),
    /// Multiply-adds one launch may ask for, on the bf16 kernels and on the
    /// plain fp32 ones: about a fifth of a second of work. A display card
    /// that stops answering for two seconds is reset by Windows.
    pub slice: (f64, f64),
}

fn raw<T: Copy>(data: &[T]) -> &[u8] {
    // Safety: any Copy value is readable as bytes; the length is the slice's own.
    unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, std::mem::size_of_val(data)) }
}
fn raw_mut<T: Copy>(data: &mut [T]) -> &mut [u8] {
    // Safety: the callers read plain numbers (f32, u16, u8), for which every bit pattern is a value.
    unsafe { std::slice::from_raw_parts_mut(data.as_mut_ptr() as *mut u8, std::mem::size_of_val(data)) }
}

impl Gpu {
    pub fn open(which: Backend) -> Result<Gpu, String> {
        let cuda = |e: Option<String>| -> Result<Gpu, String> {
            match cuda::Cuda::open() {
                Ok((c, name)) => Ok(Gpu { back: Back::Cuda(c), name, held: Default::default(), peak: Default::default(), speed: (1.0, 1.0), slice: (2.0e12, 4.0e10) }),
                Err(c) => Err(match e {
                    Some(v) => format!("{c}; and {v}"),
                    None => c,
                }),
            }
        };
        match which {
            Backend::Cuda => cuda(None),
            Backend::Vulkan => Self::vulkan(true),
            Backend::VulkanPlain => Self::vulkan(false),
            // CUDA first: on the cards it runs on it is the quicker of the two.
            Backend::Auto => match cuda::Cuda::open() {
                Ok((c, name)) => Ok(Gpu { back: Back::Cuda(c), name, held: Default::default(), peak: Default::default(), speed: (1.0, 1.0), slice: (2.0e12, 4.0e10) }),
                Err(c) => Self::vulkan(true).map_err(|v| if cfg!(feature = "vulkan") { format!("{c}; and {v}") } else { c }),
            },
        }
    }

    #[cfg(feature = "vulkan")]
    fn vulkan(tensor: bool) -> Result<Gpu, String> {
        let v = vk::Vk::open(tensor)?;
        let name = v.name.clone();
        let mut g = Gpu { back: Back::Vk(Box::new(v)), name, held: Default::default(), peak: Default::default(), speed: (1.0, 1.0), slice: (2.0e9, 2.0e9) };
        crate::check::pace(&mut g)?;
        Ok(g)
    }
    #[cfg(not(feature = "vulkan"))]
    fn vulkan(_: bool) -> Result<Gpu, String> {
        Err("this build has no Vulkan backend (cargo build --release --features vulkan makes one)".into())
    }

    /// Whether 16-bit numbers on the card are IEEE halves (the Vulkan
    /// tensor-core kernels) rather than bf16.
    pub fn ieee_halves(&self) -> bool {
        match &self.back {
            Back::Cuda(_) => false,
            #[cfg(feature = "vulkan")]
            Back::Vk(v) => v.tensor,
        }
    }

    /// Card memory the backend takes for itself, beyond what the model asks
    /// for: the Vulkan tensor-core kernels' sums buffer and the room past
    /// the end of each buffer.
    pub fn extra(&self) -> usize {
        match &self.back {
            Back::Cuda(_) => 0,
            #[cfg(feature = "vulkan")]
            Back::Vk(v) => (64 << 20) + if v.tensor { vk::SUMS } else { 0 },
        }
    }

    /// What a 16-bit number read back from the card is worth.
    pub fn half(&self, h: u16) -> f32 {
        if !self.ieee_halves() {
            return f32::from_bits((h as u32) << 16);
        }
        let (e, m) = ((h >> 10) & 31, (h & 1023) as u32);
        let v = if e == 0 { m as f32 * 5.960_464_5e-8 } else { f32::from_bits(((e as u32 + 112) << 23) | (m << 13)) };
        if h & 0x8000 != 0 { -v } else { v }
    }

    /// (free, total) bytes on the card, as the driver sees them now.
    pub fn mem(&self) -> (usize, usize) {
        match &self.back {
            Back::Cuda(c) => c.mem(),
            #[cfg(feature = "vulkan")]
            Back::Vk(v) => v.mem(),
        }
    }

    pub fn alloc(&self, bytes: usize) -> Result<Buf, String> {
        let bytes = bytes.max(16);
        let ptr = match &self.back {
            Back::Cuda(c) => c.alloc(bytes)?,
            #[cfg(feature = "vulkan")]
            Back::Vk(v) => v.alloc(bytes)?,
        };
        self.held.set(self.held.get() + bytes);
        self.peak.set(self.peak.get().max(self.held.get()));
        Ok(Buf { ptr, bytes })
    }
    /// Give a buffer back and count it out.
    pub fn free(&self, b: Buf) {
        self.held.set(self.held.get().saturating_sub(b.bytes));
        drop(b);
    }
    pub fn zeros(&self, bytes: usize) -> Result<Buf, String> {
        let b = self.alloc(bytes)?;
        match &self.back {
            Back::Cuda(c) => c.zero(b.ptr, b.bytes)?,
            // A new buffer is zeros there already.
            #[cfg(feature = "vulkan")]
            Back::Vk(_) => {}
        }
        Ok(b)
    }
    pub fn upload<T: Copy>(&self, data: &[T]) -> Result<Buf, String> {
        let b = self.alloc(std::mem::size_of_val(data))?;
        self.write(b.ptr, data)?;
        Ok(b)
    }
    pub fn write<T: Copy>(&self, dst: u64, data: &[T]) -> Result<(), String> {
        if data.is_empty() {
            return Ok(());
        }
        match &self.back {
            Back::Cuda(c) => c.write(dst, raw(data)),
            #[cfg(feature = "vulkan")]
            Back::Vk(v) => v.write(dst, raw(data)),
        }
    }
    pub fn read<T: Copy>(&self, src: u64, out: &mut [T]) -> Result<(), String> {
        if out.is_empty() {
            return Ok(());
        }
        match &self.back {
            Back::Cuda(c) => c.read(src, raw_mut(out)),
            #[cfg(feature = "vulkan")]
            Back::Vk(v) => v.read(src, raw_mut(out)),
        }
    }
    pub fn copy(&self, dst: u64, src: u64, bytes: usize) -> Result<(), String> {
        match &self.back {
            Back::Cuda(c) => c.copy(dst, src, bytes),
            #[cfg(feature = "vulkan")]
            Back::Vk(v) => v.copy(dst, src, bytes),
        }
    }
    /// Wait until everything started so far is done.
    pub fn sync(&self) -> Result<(), String> {
        match &self.back {
            Back::Cuda(c) => c.sync(),
            #[cfg(feature = "vulkan")]
            Back::Vk(v) => v.sync(),
        }
    }

    /// Start a kernel. `grid` and `block` are the CUDA launch shape, (x, y)
    /// blocks of `block` threads; the Vulkan kernels work theirs out from
    /// the arguments and take only the block count of the simple ones.
    pub fn run(&mut self, name: &'static str, grid: (usize, usize), block: u32, args: &[A]) -> Result<(), String> {
        match &mut self.back {
            Back::Cuda(c) => c.run(name, grid, block, args),
            #[cfg(feature = "vulkan")]
            Back::Vk(v) => v.run(name, grid, args),
        }
    }
}
