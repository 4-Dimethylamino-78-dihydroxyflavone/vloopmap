//! The weight file, and making it from Meta's checkpoint.
//!
//! `weights.loopmap` holds the same tensors as `model.safetensors`, already
//! in the form the kernels read, grouped by the stage that needs them:
//!
//!   "LMW1" | u32 tensor count | u64 data start
//!   per tensor: u16 name length, name, u8 dtype (0 f32, 1 bf16), u8 stage,
//!               u8 rank, u32 dims.., u64 offset from data start, u64 bytes
//!   data, every tensor at a multiple of 64 bytes, stage after stage
//!
//! A stage is read from disk and sent to the card as one block when its turn
//! comes, and leaves the card when it is done: the encoder's 578 MB never
//! share the card with the camera head's 777 MB.
//!
//! What changes on the way in (nothing else does):
//! - the matrices of the two bf16 transformers are rounded to bf16, to
//!   nearest even, which is the cast autocast makes at every call;
//! - their biases are rounded the same way but kept as fp32 numbers;
//! - a qkv bias is multiplied by its mask (all zero in the transformers; the
//!   camera head keeps the q and v parts);
//! - convolution weights are laid out for a matrix product over
//!   channels-last pixels.

use crate::gpu::{Buf, Gpu};
use crate::ops::{bf2f, f2bf};
use crate::util::{self, Json};
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;

pub const ENCODER: u8 = 0;
pub const LOOP: u8 = 1;
pub const CAMERA: u8 = 2;
pub const DEPTH: u8 = 3;
/// Bytes of each stage in the weight file of the releases, in that order.
const STAGE_BYTES: [u64; 4] = [607_060_032, 1_219_489_856, 814_260_288, 129_328_192];

struct Entry {
    name: String,
    bf16: bool,
    stage: u8,
    dims: Vec<u32>,
    offset: u64,
    bytes: u64,
}

fn stage_of(name: &str) -> u8 {
    if name.starts_with("image_encoder.") {
        ENCODER
    } else if name.starts_with("camera_head.") {
        CAMERA
    } else if name.starts_with("dense_head.") {
        DEPTH
    } else {
        LOOP
    }
}

/// What to do with one tensor of the checkpoint. None = not carried over.
enum Form {
    F32,
    Bf16,
    /// fp32 numbers that are exact bf16 values.
    RoundedF32,
    /// bias * bias_mask; rounded to bf16 values when `round`.
    Masked { round: bool },
    /// [co][ci][kh][kw] -> [co][kh][kw][ci]
    Conv,
    /// [ci][co][k][k] -> [k][k][co][ci], bias repeated k*k times
    Deconv,
    DeconvBias(usize),
}

fn form(name: &str, dims: &[u64]) -> Option<Form> {
    if name.ends_with("bias_mask") || name.contains("proj_conf") || name.ends_with("mask_token") {
        return None;
    }
    let bf = name.starts_with("image_encoder.") || name.starts_with("aggregator.");
    let linear = name.ends_with("qkv.weight") || name.ends_with("attn.proj.weight") || name.ends_with("fc1.weight") || name.ends_with("fc2.weight") || name.ends_with("patch_embed.proj.weight");
    let linear_bias = name.ends_with("attn.proj.bias") || name.ends_with("fc1.bias") || name.ends_with("fc2.bias") || name.ends_with("patch_embed.proj.bias");
    if name.ends_with("qkv.bias") {
        return Some(Form::Masked { round: bf });
    }
    if bf && linear {
        return Some(Form::Bf16);
    }
    if bf && linear_bias {
        return Some(Form::RoundedF32);
    }
    if name.starts_with("dense_head.resize_layers.") && name.ends_with("weight") && dims[2] != 3 {
        return Some(Form::Deconv);
    }
    if name.starts_with("dense_head.resize_layers.0.bias") {
        return Some(Form::DeconvBias(16));
    }
    if name.starts_with("dense_head.resize_layers.1.bias") {
        return Some(Form::DeconvBias(4));
    }
    if name.starts_with("dense_head.") && dims.len() == 4 {
        return Some(Form::Conv);
    }
    Some(Form::F32)
}

pub fn convert(src: &Path, dst: &Path) -> Result<(), String> {
    let e = |err: std::io::Error| format!("{}: {err}", src.display());
    let mut f = File::open(src).map_err(e)?;
    let mut n8 = [0u8; 8];
    f.read_exact(&mut n8).map_err(e)?;
    let hlen = u64::from_le_bytes(n8);
    if hlen > 100 << 20 {
        return Err(format!("{}: not a safetensors file", src.display()));
    }
    let mut head = vec![0u8; hlen as usize];
    f.read_exact(&mut head).map_err(e)?;
    let Json::Obj(map) = util::json(&head)? else { return Err(format!("{}: not a safetensors file", src.display())) };
    let base = 8 + hlen;

    struct Src {
        dims: Vec<u64>,
        at: u64,
        bytes: u64,
    }
    let mut srcs: HashMap<String, Src> = HashMap::new();
    for (name, t) in &map {
        if name == "__metadata__" {
            continue;
        }
        let bad = || format!("{}: tensor {name} is not described as expected", src.display());
        if t.get("dtype").and_then(|d| d.str()) != Some("F32") {
            return Err(format!("{}: tensor {name} is not float32; this is not the released LoopMap checkpoint", src.display()));
        }
        let dims = t.get("shape").and_then(|s| s.nums()).ok_or_else(bad)?;
        let off = t.get("data_offsets").and_then(|s| s.nums()).ok_or_else(bad)?;
        if off.len() != 2 || off[1] - off[0] != dims.iter().product::<u64>() * 4 {
            return Err(bad());
        }
        srcs.insert(name.clone(), Src { dims, at: base + off[0], bytes: off[1] - off[0] });
    }
    for must in ["token_fusion.weight", "camera_token", "aggregator.frame_blocks.23.mlp.fc2.weight", "dense_head.proj.weight", "camera_head.camera_branch.2.weight"] {
        if !srcs.contains_key(must) {
            return Err(format!("{}: no tensor {must}; this is not a LoopMap checkpoint", src.display()));
        }
    }
    let mut read = |name: &str| -> Result<Vec<f32>, String> {
        let s = srcs.get(name).ok_or_else(|| format!("{}: no tensor {name}", src.display()))?;
        let mut raw = vec![0u8; s.bytes as usize];
        f.seek(SeekFrom::Start(s.at)).map_err(e)?;
        f.read_exact(&mut raw).map_err(e)?;
        Ok(util::f32s(&raw))
    };

    // Plan: names in stage order, so each stage is one run of bytes.
    let mut names: Vec<&String> = srcs.keys().collect();
    names.sort_by_key(|n| (stage_of(n), n.as_str()));
    let mut entries: Vec<Entry> = Vec::new();
    let mut offset = 0u64;
    for name in &names {
        let s = &srcs[*name];
        let Some(fm) = form(name, &s.dims) else { continue };
        let count: u64 = s.dims.iter().product();
        let (bf16, dims, count) = match fm {
            Form::Bf16 => (true, s.dims.clone(), count),
            Form::Conv => (false, vec![s.dims[0], s.dims[2] * s.dims[3] * s.dims[1]], count),
            Form::Deconv => (false, vec![s.dims[2] * s.dims[3] * s.dims[1], s.dims[0]], count),
            Form::DeconvBias(r) => (false, vec![count * r as u64], count * r as u64),
            _ => (false, s.dims.clone(), count),
        };
        let bytes = count * if bf16 { 2 } else { 4 };
        entries.push(Entry { name: (*name).clone(), bf16, stage: stage_of(name), dims: dims.iter().map(|d| *d as u32).collect(), offset, bytes });
        offset += bytes.div_ceil(64) * 64;
    }
    let table: usize = entries.iter().map(|t| 2 + t.name.len() + 3 + 4 * t.dims.len() + 16).sum();
    let data_start = ((16 + table) as u64).div_ceil(4096) * 4096;

    let part = dst.with_extension("partial");
    let w = |err: std::io::Error| format!("{}: {err}", part.display());
    let mut out = BufWriter::with_capacity(8 << 20, File::create(&part).map_err(w)?);
    out.write_all(b"LMW1").map_err(w)?;
    out.write_all(&(entries.len() as u32).to_le_bytes()).map_err(w)?;
    out.write_all(&data_start.to_le_bytes()).map_err(w)?;
    for t in &entries {
        out.write_all(&(t.name.len() as u16).to_le_bytes()).map_err(w)?;
        out.write_all(t.name.as_bytes()).map_err(w)?;
        out.write_all(&[t.bf16 as u8, t.stage, t.dims.len() as u8]).map_err(w)?;
        for d in &t.dims {
            out.write_all(&d.to_le_bytes()).map_err(w)?;
        }
        out.write_all(&t.offset.to_le_bytes()).map_err(w)?;
        out.write_all(&t.bytes.to_le_bytes()).map_err(w)?;
    }
    out.write_all(&vec![0u8; data_start as usize - 16 - table]).map_err(w)?;

    for t in &entries {
        let s = &srcs[&t.name];
        let mut v = read(&t.name)?;
        let body: Vec<u8> = match form(&t.name, &s.dims).unwrap() {
            Form::F32 => util::bytes(&v).to_vec(),
            Form::Bf16 => util::bytes(&v.iter().map(|x| f2bf(*x)).collect::<Vec<u16>>()).to_vec(),
            Form::RoundedF32 => {
                v.iter_mut().for_each(|x| *x = bf2f(f2bf(*x)));
                util::bytes(&v).to_vec()
            }
            Form::Masked { round } => {
                let mask = read(&t.name.replace("qkv.bias", "qkv.bias_mask"))?;
                for (x, m) in v.iter_mut().zip(&mask) {
                    *x *= *m;
                    if round {
                        *x = bf2f(f2bf(*x));
                    }
                }
                util::bytes(&v).to_vec()
            }
            Form::Conv => {
                let (co, ci, kh, kw) = (s.dims[0] as usize, s.dims[1] as usize, s.dims[2] as usize, s.dims[3] as usize);
                let mut o = vec![0f32; v.len()];
                for a in 0..co {
                    for b in 0..ci {
                        for y in 0..kh {
                            for x in 0..kw {
                                o[((a * kh + y) * kw + x) * ci + b] = v[((a * ci + b) * kh + y) * kw + x];
                            }
                        }
                    }
                }
                util::bytes(&o).to_vec()
            }
            Form::Deconv => {
                let (ci, co, k) = (s.dims[0] as usize, s.dims[1] as usize, s.dims[2] as usize);
                let mut o = vec![0f32; v.len()];
                for b in 0..ci {
                    for a in 0..co {
                        for y in 0..k {
                            for x in 0..k {
                                o[(((y * k + x) * co) + a) * ci + b] = v[((b * co + a) * k + y) * k + x];
                            }
                        }
                    }
                }
                util::bytes(&o).to_vec()
            }
            Form::DeconvBias(r) => util::bytes(&v.repeat(r)).to_vec(),
        };
        debug_assert_eq!(body.len() as u64, t.bytes);
        out.write_all(&body).map_err(w)?;
        out.write_all(&vec![0u8; (t.bytes.div_ceil(64) * 64 - t.bytes) as usize]).map_err(w)?;
    }
    out.flush().map_err(w)?;
    drop(out);
    std::fs::rename(&part, dst).map_err(|err| format!("{}: {err}", dst.display()))
}

/// The table of an open weight file.
pub struct Weights {
    file: File,
    path: std::path::PathBuf,
    data_start: u64,
    entries: Vec<Entry>,
}

/// One stage's weights on the card: a block, and where each tensor is in it.
pub struct Stage {
    pub buf: Buf,
    at: HashMap<String, u64>,
    stage: u8,
}
impl Stage {
    /// The address of a tensor on the card.
    pub fn p(&self, name: &str) -> u64 {
        match self.at.get(name) {
            Some(p) => *p,
            None => panic!("weights: stage {} has no tensor {name}", self.stage),
        }
    }
}

impl Weights {
    pub fn open(path: &Path) -> Result<Weights, String> {
        let e = |err: std::io::Error| format!("{}: {err}", path.display());
        let bad = || format!("{}: not a vloopmap weight file (make one with: vloopmap --convert model.safetensors)", path.display());
        let mut file = File::open(path).map_err(e)?;
        let mut h = [0u8; 16];
        file.read_exact(&mut h).map_err(|_| bad())?;
        if &h[..4] != b"LMW1" {
            return Err(bad());
        }
        let n = u32::from_le_bytes(h[4..8].try_into().unwrap()) as usize;
        let data_start = u64::from_le_bytes(h[8..16].try_into().unwrap());
        if n > 100_000 || !(16..(64 << 20)).contains(&data_start) {
            return Err(bad());
        }
        let mut t = vec![0u8; data_start as usize - 16];
        file.read_exact(&mut t).map_err(|_| bad())?;
        let mut i = 0usize;
        let mut take = |k: usize| -> Result<&[u8], String> {
            let s = t.get(i..i + k).ok_or_else(bad)?;
            i += k;
            Ok(s)
        };
        let mut entries = Vec::with_capacity(n);
        for _ in 0..n {
            let nl = u16::from_le_bytes(take(2)?.try_into().unwrap()) as usize;
            let name = String::from_utf8(take(nl)?.to_vec()).map_err(|_| bad())?;
            let m = take(3)?.to_vec();
            let mut dims = Vec::new();
            for _ in 0..m[2] {
                dims.push(u32::from_le_bytes(take(4)?.try_into().unwrap()));
            }
            let offset = u64::from_le_bytes(take(8)?.try_into().unwrap());
            let bytes = u64::from_le_bytes(take(8)?.try_into().unwrap());
            entries.push(Entry { name, bf16: m[0] == 1, stage: m[1], dims, offset, bytes });
        }
        Ok(Weights { file, path: path.to_path_buf(), data_start, entries })
    }

    /// The released file by its sizes alone, for a plan made before the file
    /// is here. There is nothing in it to load.
    pub fn unseen() -> Result<Weights, String> {
        let path = std::path::PathBuf::from(if cfg!(windows) { "NUL" } else { "/dev/null" });
        let file = File::open(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let entries = STAGE_BYTES.iter().zip([ENCODER, LOOP, CAMERA, DEPTH]).map(|(bytes, stage)| Entry { name: String::new(), bf16: false, stage, dims: Vec::new(), offset: 0, bytes: *bytes }).collect();
        Ok(Weights { file, path, data_start: 0, entries })
    }

    /// Bytes a stage takes on the card.
    pub fn stage_bytes(&self, stage: u8) -> usize {
        let (a, b) = self.span(stage);
        (b - a) as usize
    }
    fn span(&self, stage: u8) -> (u64, u64) {
        let it = self.entries.iter().filter(|t| t.stage == stage);
        let a = it.clone().map(|t| t.offset).min().unwrap_or(0);
        let b = it.map(|t| t.offset + t.bytes.div_ceil(64) * 64).max().unwrap_or(0);
        (a, b)
    }

    /// Read one stage and put it on the card.
    pub fn load(&mut self, g: &mut Gpu, stage: u8) -> Result<Stage, String> {
        let e = |err: std::io::Error| format!("{}: {err}", self.path.display());
        let (a, b) = self.span(stage);
        let buf = g.alloc((b - a) as usize)?;
        self.file.seek(SeekFrom::Start(self.data_start + a)).map_err(e)?;
        // In pieces: neither a second copy of a gigabyte in RAM nor one giant read.
        let mut piece = vec![0u8; (64usize << 20).min((b - a) as usize)];
        let mut done = 0usize;
        while done < (b - a) as usize {
            let n = piece.len().min((b - a) as usize - done);
            self.file.read_exact(&mut piece[..n]).map_err(e)?;
            g.write(buf.at(done), &piece[..n])?;
            done += n;
        }
        // The file holds bf16; a card that reads another 16-bit form gets it turned there.
        for t in self.entries.iter().filter(|t| t.stage == stage && t.bf16) {
            crate::ops::halves(g, buf.ptr + (t.offset - a), t.bytes as usize / 2)?;
        }
        let at = self.entries.iter().filter(|t| t.stage == stage).map(|t| (t.name.clone(), buf.ptr + (t.offset - a))).collect();
        Ok(Stage { buf, at, stage })
    }

    /// A small fp32 tensor, read to the host (tokens, rotary periods).
    pub fn host(&mut self, name: &str) -> Result<Vec<f32>, String> {
        let t = self.entries.iter().find(|t| t.name == name && !t.bf16).ok_or_else(|| format!("{}: no fp32 tensor {name}", self.path.display()))?;
        let mut raw = vec![0u8; t.bytes as usize];
        let e = |err: std::io::Error| format!("{}: {err}", self.path.display());
        self.file.seek(SeekFrom::Start(self.data_start + t.offset)).map_err(e)?;
        self.file.read_exact(&mut raw).map_err(e)?;
        Ok(util::f32s(&raw))
    }
}
