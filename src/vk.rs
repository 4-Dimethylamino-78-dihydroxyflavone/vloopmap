//! Compute shaders through wgpu: the way to the card that needs no CUDA.
//!
//! Vulkan where there is a driver for it, else DX12 or Metal. The model
//! above knows nothing of this: it asks for memory by size and gets an
//! address, and starts kernels by name with addresses as arguments, as it
//! does on CUDA. Here an address is a buffer's number and a byte offset
//! (see `gpu::VIRTUAL`), and a kernel is a shader from src/wgsl.rs compiled
//! once for each way its pointers share buffers: a shader may bind a buffer
//! once only, so pointers into the same buffer go through one binding.
//!
//! Work is queued and sent in batches. Anything that must see its result
//! (a read, a write, a wait) sends the queue first.

use crate::gpu::{A, VIRTUAL};
use crate::wgsl::{self, Kernel, Stage};
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::sync::Mutex;

/// Bytes of parameters one dispatch sees: 24 words.
const PARAMS: u64 = 96;
/// Dispatches queued before the queue is sent on its own.
const SLOTS: usize = 256;
/// Bytes read back in one piece: host memory a readback costs at most.
const PIECE: usize = 64 << 20;
/// Bits of an address that are the offset into its buffer.
const OFFSET: u32 = 36;
/// Room past the end of every buffer. The tensor-core kernels work in whole
/// 64-row tiles and read the rest of the last one (never storing it).
const SLACK: u64 = 1 << 20;

/// Bytes of the tensor-core matrix product's fp32 sums before their ending:
/// one buffer, kept, that bounds the rows a dispatch covers.
pub const SUMS: usize = 128 << 20;

/// Buffers dropped by the model, waiting to be destroyed: a `Buf` knows only
/// its address when it goes.
static DEAD: Mutex<Vec<u64>> = Mutex::new(Vec::new());

pub fn release(ptr: u64) {
    if let Ok(mut d) = DEAD.lock() {
        d.push(ptr);
    }
}

fn split(ptr: u64) -> (u32, u64) {
    (((ptr & !VIRTUAL) >> OFFSET) as u32, ptr & ((1 << OFFSET) - 1))
}

enum Step {
    Run { pipe: wgpu::ComputePipeline, bind: wgpu::BindGroup, params: [u32; 24], grid: (u32, u32) },
    Copy { src: wgpu::Buffer, from: u64, dst: wgpu::Buffer, to: u64, bytes: u64 },
}

struct Pipe {
    pipe: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
}

pub struct Vk {
    adapter: wgpu::Adapter,
    device: wgpu::Device,
    queue: wgpu::Queue,
    pub name: String,
    /// The 16-bit numbers on the card are IEEE halves and the heavy kernels
    /// run on tensor cores.
    pub tensor: bool,
    stride: u64,
    params: wgpu::Buffer,
    /// The largest buffer the driver binds whole.
    most: u64,
    bufs: RefCell<HashMap<u32, wgpu::Buffer>>,
    next: Cell<u32>,
    pipes: HashMap<(usize, usize, [u8; 10]), Pipe>,
    steps: RefCell<Vec<Step>>,
    /// Threads that hold one tensor-core tile between them.
    subgroup: u32,
    /// Where the matrix product's sums go, once there is one.
    sums: Cell<u64>,
}

fn bad(e: impl std::fmt::Debug) -> String {
    format!("vulkan: {e:?}")
}

impl Vk {
    /// `tensor`: use tensor cores where the card and driver offer them to a shader.
    pub fn open(tensor: bool) -> Result<Vk, String> {
        // Vulkan first and alone: asking DX12 as well costs half a second at
        // every start on Windows, only to list its adapters.
        let adapter = [wgpu::Backends::VULKAN, wgpu::Backends::DX12 | wgpu::Backends::METAL]
            .into_iter()
            .find_map(|backends| {
                let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
                desc.backends = backends;
                let options = wgpu::RequestAdapterOptions { power_preference: wgpu::PowerPreference::HighPerformance, ..Default::default() };
                let adapter = pollster::block_on(wgpu::Instance::new(desc).request_adapter(&options)).ok()?;
                (adapter.get_info().device_type != wgpu::DeviceType::Cpu).then_some(adapter)
            })
            .ok_or("vulkan: no GPU with a Vulkan, DX12 or Metal driver on this machine")?;
        let info = adapter.get_info();
        let limits = adapter.limits();
        let stride = (limits.min_uniform_buffer_offset_alignment as u64).max(PARAMS).next_multiple_of(limits.min_uniform_buffer_offset_alignment as u64);
        let most = limits.max_buffer_size.min(limits.max_storage_buffer_binding_size);
        // Tensor cores reachable from a shader: 16 x 16 tiles, halves in, fp32 sums out.
        let half = wgpu::Features::SHADER_F16 | wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX;
        let tensor = tensor
            && adapter.features().contains(half)
            && adapter.cooperative_matrix_properties().iter().any(|c| (c.m_size, c.n_size, c.k_size) == (16, 16, 16) && format!("{:?}->{:?}", c.ab_type, c.cr_type) == "F16->F32");
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("vloopmap"),
            required_features: if tensor { half } else { wgpu::Features::empty() },
            required_limits: limits,
            // SAFETY: the tensor-core shaders use only the one mode checked
            // above, in uniform control flow, on tiles that are in range.
            experimental_features: if tensor { unsafe { wgpu::ExperimentalFeatures::enabled() } } else { wgpu::ExperimentalFeatures::disabled() },
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
        }))
        .map_err(|e| format!("vulkan: {e}"))?;
        // A shader the driver refuses, a binding out of range: nothing the run can go on from.
        device.on_uncaptured_error(std::sync::Arc::new(|e: wgpu::Error| {
            eprintln!("[vloopmap] error: vulkan: {e}");
            std::process::exit(1);
        }));
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            // A kernel of two dispatches may take the queue one past its limit.
            size: (SLOTS as u64 + 8) * stride,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Ok(Vk {
            name: format!("{} ({:?}{})", info.name, info.backend, if tensor { ", tensor cores" } else { "" }),
            tensor,
            // AMD runs 64 threads to a subgroup, NVIDIA and Intel 32 or fewer.
            subgroup: if info.vendor == 0x1002 { 64 } else { 32 },
            sums: Cell::new(0),
            adapter,
            device,
            queue,
            stride,
            params,
            most,
            bufs: Default::default(),
            next: Cell::new(1),
            pipes: HashMap::new(),
            steps: Default::default(),
        })
    }

    /// (free, total) bytes of the card's own memory; (0, 0) when the driver
    /// will not say (anything but Vulkan with VK_EXT_memory_budget).
    pub fn mem(&self) -> (usize, usize) {
        // Safety: one read-only question to the instance and card that wgpu
        // keeps open for as long as the adapter lives.
        unsafe {
            let Some(a) = self.adapter.as_hal::<wgpu::hal::api::Vulkan>() else { return (0, 0) };
            let mut budget = ash::vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
            let mut props = ash::vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget);
            a.shared_instance().raw_instance().get_physical_device_memory_properties2(a.raw_physical_device(), &mut props);
            let heaps = props.memory_properties;
            let mut best = (0usize, 0usize);
            for i in 0..heaps.memory_heap_count as usize {
                let h = heaps.memory_heaps[i];
                if h.flags.contains(ash::vk::MemoryHeapFlags::DEVICE_LOCAL) && h.size as usize > best.1 {
                    // The budget is what this process may hold in all; what it holds comes off.
                    let free = if budget.heap_budget[i] > 0 { budget.heap_budget[i].saturating_sub(budget.heap_usage[i]) } else { 0 };
                    best = (free as usize, h.size as usize);
                }
            }
            if best.0 == 0 {
                return (0, 0);
            }
            best
        }
    }

    fn at(&self, ptr: u64) -> Result<(wgpu::Buffer, u64), String> {
        let (id, off) = split(ptr);
        match self.bufs.borrow().get(&id) {
            Some(b) if ptr & VIRTUAL != 0 && off % 4 == 0 => Ok((b.clone(), off)),
            _ => Err("vulkan: an address that is no whole word of a buffer on this card (a bug in vloopmap)".into()),
        }
    }

    /// Destroy what the model has dropped, once nothing queued or running names it.
    fn reap(&self) -> Result<(), String> {
        let dead = match DEAD.lock() {
            Ok(mut d) => std::mem::take(&mut *d),
            Err(_) => return Ok(()),
        };
        if dead.is_empty() {
            return Ok(());
        }
        self.sync()?;
        let mut bufs = self.bufs.borrow_mut();
        for p in dead {
            if let Some(b) = bufs.remove(&split(p).0) {
                b.destroy();
            }
        }
        Ok(())
    }

    /// Zeroed memory: wgpu clears every new buffer.
    pub fn alloc(&self, bytes: usize) -> Result<u64, String> {
        self.reap()?;
        let size = (bytes as u64).next_multiple_of(4) + SLACK;
        if size > self.most {
            return Err(format!(
                "vulkan: one buffer of {} MiB is more than this driver binds at once ({} MiB): fewer photos, or a smaller --size",
                size >> 20,
                self.most >> 20
            ));
        }
        let scope = self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let b = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        if let Some(e) = pollster::block_on(scope.pop()) {
            return Err(format!("vulkan: out of memory: could not allocate {} MiB ({e})", bytes >> 20));
        }
        let id = self.next.get();
        self.next.set(id + 1);
        self.bufs.borrow_mut().insert(id, b);
        Ok(VIRTUAL | ((id as u64) << OFFSET))
    }

    /// A length that is not whole words is filled out with zeros.
    pub fn write(&self, dst: u64, data: &[u8]) -> Result<(), String> {
        self.flush();
        let (b, off) = self.at(dst)?;
        if data.len() % 4 == 0 {
            self.queue.write_buffer(&b, off, data);
        } else {
            let mut padded = data.to_vec();
            padded.resize(data.len().next_multiple_of(4), 0);
            self.queue.write_buffer(&b, off, &padded);
        }
        // Sent now: a queued write keeps its copy of the data until it goes.
        self.queue.submit([]);
        Ok(())
    }

    pub fn read(&self, src: u64, out: &mut [u8]) -> Result<(), String> {
        self.flush();
        let (b, off) = self.at(src)?;
        let stage = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: out.len().min(PIECE).next_multiple_of(4) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut done = 0;
        while done < out.len() {
            let n = (out.len() - done).min(PIECE);
            let whole = n.next_multiple_of(4) as u64;
            let mut enc = self.device.create_command_encoder(&Default::default());
            enc.copy_buffer_to_buffer(&b, off + done as u64, &stage, 0, whole);
            self.queue.submit([enc.finish()]);
            stage.map_async(wgpu::MapMode::Read, 0..whole, |_| {});
            self.device.poll(wgpu::PollType::wait_indefinitely()).map_err(bad)?;
            {
                let m = stage.get_mapped_range(0..whole).map_err(bad)?;
                out[done..done + n].copy_from_slice(&m[..n]);
            }
            stage.unmap();
            done += n;
        }
        Ok(())
    }

    pub fn copy(&self, dst: u64, src: u64, bytes: usize) -> Result<(), String> {
        let (s, from) = self.at(src)?;
        let (d, to) = self.at(dst)?;
        let bytes = bytes as u64;
        if bytes % 4 != 0 {
            return Err("vulkan: a copy that is not whole words (a bug in vloopmap)".into());
        }
        // Copies take no parameter slot, but the queue is not left to grow without end.
        if self.steps.borrow().len() >= 4 * SLOTS {
            self.flush();
        }
        let mut steps = self.steps.borrow_mut();
        if split(src).0 == split(dst).0 {
            // A buffer may not be copied onto itself: by way of another.
            let t = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: bytes,
                usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            steps.push(Step::Copy { src: s, from, dst: t.clone(), to: 0, bytes });
            steps.push(Step::Copy { src: t, from: 0, dst: d, to, bytes });
        } else {
            steps.push(Step::Copy { src: s, from, dst: d, to, bytes });
        }
        Ok(())
    }

    pub fn sync(&self) -> Result<(), String> {
        self.flush();
        self.device.poll(wgpu::PollType::wait_indefinitely()).map(|_| ()).map_err(bad)
    }

    /// Send everything queued as one submission.
    fn flush(&self) {
        let steps = std::mem::take(&mut *self.steps.borrow_mut());
        if steps.is_empty() {
            return;
        }
        let stride = self.stride as usize;
        let mut bytes = vec![0u8; steps.len() * stride];
        let mut slot = 0;
        for s in &steps {
            if let Step::Run { params, .. } = s {
                for (i, w) in params.iter().enumerate() {
                    bytes[slot * stride + 4 * i..slot * stride + 4 * i + 4].copy_from_slice(&w.to_le_bytes());
                }
                slot += 1;
            }
        }
        if slot > 0 {
            self.queue.write_buffer(&self.params, 0, &bytes[..slot * stride]);
        }
        let mut enc = self.device.create_command_encoder(&Default::default());
        let mut slot = 0;
        for s in &steps {
            match s {
                Step::Run { pipe, bind, grid, .. } => {
                    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: None, timestamp_writes: None });
                    pass.set_pipeline(pipe);
                    pass.set_bind_group(0, bind, &[(slot * stride) as u32]);
                    pass.dispatch_workgroups(grid.0, grid.1, 1);
                    slot += 1;
                }
                Step::Copy { src, from, dst, to, bytes } => enc.copy_buffer_to_buffer(src, *from, dst, *to, *bytes),
            }
        }
        self.queue.submit([enc.finish()]);
    }

    /// Compile one variant of a stage. The layout is written out, not
    /// inferred, so the parameter block can sit at a different offset for
    /// every dispatch.
    fn build(&self, k: &Kernel, stage: &Stage, slots: &[u8; 10], rw: &[bool]) -> Pipe {
        let mut body = (stage.src)();
        for (i, (p, _)) in k.ptrs.iter().enumerate() {
            let (name, kind) = wgsl::ptr(p);
            if kind != 'u' {
                body = body.replace(&format!("@{name}@"), &format!("s{}", slots[i]));
            }
        }
        let enable = if body.contains("coopMultiplyAdd") { "enable f16;\nenable wgpu_cooperative_matrix;\n" } else { "" };
        let src = format!("{enable}{}{}{}", wgsl::prelude(self.tensor), wgsl::header(k, slots, rw), body.replace("SG", &self.subgroup.to_string()));
        let buffer = |binding: u32, ty, dynamic| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer { ty, has_dynamic_offset: dynamic, min_binding_size: None },
            count: None,
        };
        let mut entries = vec![buffer(0, wgpu::BufferBindingType::Uniform, true)];
        for (i, w) in rw.iter().enumerate() {
            entries.push(buffer(i as u32 + 1, wgpu::BufferBindingType::Storage { read_only: !*w }, false));
        }
        let layout = self.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: None, entries: &entries });
        let pl = self.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[Some(&layout)], immediate_size: 0 });
        let module = self.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some(k.name), source: wgpu::ShaderSource::Wgsl(src.into()) });
        let pipe = self.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(k.name),
            layout: Some(&pl),
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        Pipe { pipe, layout }
    }

    /// Queue a kernel. `grid` is the CUDA launch's block counts, which the
    /// simple kernels keep and the others replace with their own. With
    /// tensor cores the two heavy kernels go to their tiled forms.
    pub fn run(&mut self, name: &'static str, grid: (usize, usize), args: &[A]) -> Result<(), String> {
        if grid.0 == 0 || grid.1 == 0 {
            return Ok(());
        }
        if self.tensor && name == "gemm_bf16" {
            return self.gemm_tiles(args);
        }
        if self.tensor && name == "attn_bf16" {
            // Its four pointers in four buffers, as the model has them: else the plain kernel.
            let mut ids: Vec<u32> = args.iter().filter_map(|a| if let A::P(p) = a { Some(split(*p).0) } else { None }).collect();
            ids.sort_unstable();
            ids.dedup();
            if ids.len() == 4 {
                return self.queue_kernel("attn_tiles", grid, args);
            }
        }
        self.queue_kernel(name, grid, args)
    }

    /// gemm_bf16 on tensor cores: the products of a block of rows into the
    /// sums buffer, then their ending (bias, gelu, layer scale, rounding).
    fn gemm_tiles(&mut self, args: &[A]) -> Result<(), String> {
        let bug = || String::from("vulkan: gemm_bf16 was started with arguments it does not take (a bug in vloopmap)");
        let &[A::P(x), A::P(w), A::P(bias), A::P(gamma), A::P(y), A::I(m), A::I(n), A::I(k), A::I(mode)] = args else { return Err(bug()) };
        let (m, n, k) = (m as usize, n as usize, k as usize);
        if n % 64 != 0 || k % 16 != 0 {
            return Err(bug());
        }
        if self.sums.get() == 0 {
            self.sums.set(self.alloc(SUMS)?);
        }
        let c = self.sums.get();
        let rows = (SUMS / (n * 4) / 64 * 64).max(64);
        if rows * n * 4 > SUMS {
            return Err(format!("vulkan: a layer {n} wide is more than the tensor-core kernels take"));
        }
        let wide = if mode >= 2 { 4 } else { 2 };
        let mut r0 = 0;
        while r0 < m {
            let mm = rows.min(m - r0);
            let i = |v: usize| A::I(v as i32);
            self.queue_kernel("gemm_tiles", (1, 1), &[A::P(x + (r0 * k * 2) as u64), A::P(w), A::P(c), i(mm), i(n), i(k)])?;
            self.queue_kernel("gemm_end", (1, 1), &[A::P(c), A::P(bias), A::P(gamma), A::P(y + (r0 * n * wide) as u64), i(mm), i(n), A::I(mode)])?;
            r0 += mm;
        }
        Ok(())
    }

    fn queue_kernel(&mut self, name: &'static str, grid: (usize, usize), args: &[A]) -> Result<(), String> {
        let bug = || format!("vulkan: {name} was started with arguments it does not take (a bug in vloopmap)");
        let ki = wgsl::KERNELS.iter().position(|k| k.name == name).ok_or_else(|| format!("vulkan: no kernel named {name}"))?;
        let k = &wgsl::KERNELS[ki];
        let mut params = [0u32; 24];
        let mut slots = [255u8; 10];
        let mut ids: Vec<u32> = Vec::new();
        let mut rw: Vec<bool> = Vec::new();
        let mut kinds: Vec<char> = Vec::new();
        let mut vals: Vec<u32> = Vec::new();
        let mut np = 0;
        for a in args {
            match *a {
                A::P(p) => {
                    let written = k.ptrs.get(np).ok_or_else(bug)?.1;
                    if p != 0 {
                        let (id, off) = split(p);
                        if p & VIRTUAL == 0 || off % 4 != 0 {
                            return Err(bug());
                        }
                        let kind = wgsl::ptr(k.ptrs[np].0).1;
                        let s = ids.iter().position(|x| *x == id).unwrap_or_else(|| {
                            ids.push(id);
                            rw.push(false);
                            kinds.push(kind);
                            ids.len() - 1
                        });
                        // One binding has one form: halves and words of one buffer cannot share it.
                        if kinds[s] != kind {
                            return Err(bug());
                        }
                        rw[s] |= written;
                        slots[np] = s as u8;
                        params[np] = (off / 4) as u32;
                    }
                    np += 1;
                }
                A::I(i) => vals.push(i as u32),
                A::F(f) => vals.push(f.to_bits()),
            }
        }
        if np != k.ptrs.len() || vals.len() != k.vals.len() {
            return Err(bug());
        }
        params[np..np + vals.len()].copy_from_slice(&vals);
        let tail = np + vals.len();
        params[tail] = grid.0 as u32;
        params[tail + 1] = grid.1 as u32;
        for (si, stage) in k.stages.iter().enumerate() {
            let g = (stage.grid)(&vals, (grid.0 as u32, grid.1 as u32));
            if g.0 == 0 || g.1 == 0 {
                continue;
            }
            if g.0 > 65535 || g.1 > 65535 {
                return Err(format!("vulkan: {name} asked for a grid of {} x {} workgroups, more than a dispatch takes", g.0, g.1));
            }
            params[tail + 2] = g.0;
            let key = (ki, si, slots);
            if !self.pipes.contains_key(&key) {
                let p = self.build(k, stage, &slots, &rw);
                self.pipes.insert(key, p);
            }
            let pipe = &self.pipes[&key];
            let bufs = self.bufs.borrow();
            let mut entries = vec![wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &self.params, offset: 0, size: std::num::NonZeroU64::new(PARAMS) }),
            }];
            for (i, id) in ids.iter().enumerate() {
                entries.push(wgpu::BindGroupEntry { binding: i as u32 + 1, resource: bufs.get(id).ok_or_else(bug)?.as_entire_binding() });
            }
            let bind = self.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &pipe.layout, entries: &entries });
            self.steps.borrow_mut().push(Step::Run { pipe: pipe.pipe.clone(), bind, params, grid: g });
        }
        let runs = self.steps.borrow().iter().filter(|s| matches!(s, Step::Run { .. })).count();
        if runs >= SLOTS {
            self.flush();
        }
        Ok(())
    }
}
