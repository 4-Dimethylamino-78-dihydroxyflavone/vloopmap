//! Point-cloud and camera file formats, each written directly and streamed:
//! no exporter holds a second copy of the cloud.
//! From vdvlt (src/export.rs): the writers it has that something here reads.

use crate::fsx;
use crate::m3::{self, M3, V3};
use std::io::{self, Write};
use std::path::Path;

/// A cloud seen through a rotation: `at(i)` is point i in the rotated frame.
pub struct Pts<'a> {
    pub xyz: &'a [[f32; 3]],
    pub rgb: &'a [[u8; 3]],
    pub r: M3,
}

impl Pts<'_> {
    pub fn len(&self) -> usize {
        self.xyz.len()
    }
    pub fn at(&self, i: usize) -> V3 {
        let p = self.xyz[i];
        m3::mulv(&self.r, [p[0] as f64, p[1] as f64, p[2] as f64])
    }
    pub fn at32(&self, i: usize) -> [f32; 3] {
        let p = self.at(i);
        [p[0] as f32, p[1] as f32, p[2] as f32]
    }
}

fn too_big(what: &str, n: usize) -> io::Error {
    io::Error::other(format!("{n} points are more than one {what} file can hold"))
}

/// A finite number, shortest form that reads back as the same f64. Whole
/// numbers keep a ".0" so readers that care see a float.
pub fn num(v: f64) -> String {
    debug_assert!(v.is_finite());
    if v == v.trunc() && v.abs() < 1e15 {
        format!("{v:.1}")
    } else {
        format!("{v}")
    }
}

/// Binary PLY: float x y z, uchar red green blue.
pub fn ply(path: &Path, p: &Pts) -> Result<(), String> {
    fsx::write_atomic(path, |w| {
        write!(
            w,
            "ply\nformat binary_little_endian 1.0\nelement vertex {}\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n",
            p.len()
        )?;
        for i in 0..p.len() {
            for v in p.at32(i) {
                w.write_all(&v.to_le_bytes())?;
            }
            w.write_all(&p.rgb[i])?;
        }
        Ok(())
    })
}

/// Point-cloud GLB. glTF defines COLOR_0 as linear, so the photos' sRGB bytes
/// are linearised (spec-following viewers would otherwise brighten every
/// point twice) and kept as 16-bit, because 8-bit linear bands the shadows.
/// VEC4, not VEC3: vertex attributes need 4-byte strides.
pub fn glb(path: &Path, p: &Pts) -> Result<(), String> {
    let n = p.len();
    let (pb, cb) = (n as u64 * 12, n as u64 * 8);
    let mut lin = [0u16; 256];
    for (i, v) in lin.iter_mut().enumerate() {
        let c = i as f64 / 255.0;
        let l = if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) };
        *v = (l * 65535.0).round_ties_even() as u16;
    }
    let (mut lo, mut hi) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
    for i in 0..n {
        let v = p.at32(i);
        for k in 0..3 {
            lo[k] = lo[k].min(v[k]);
            hi[k] = hi[k].max(v[k]);
        }
    }
    let list = |v: [f32; 3]| format!("[{},{},{}]", num(v[0] as f64), num(v[1] as f64), num(v[2] as f64));
    let bounds = if n > 0 { format!(",\"min\":{},\"max\":{}", list(lo), list(hi)) } else { String::new() };
    let mut js = format!(
        "{{\"asset\":{{\"version\":\"2.0\",\"generator\":\"vloopmap\"}},\"scene\":0,\"scenes\":[{{\"nodes\":[0]}}],\"nodes\":[{{\"mesh\":0}}],\
         \"meshes\":[{{\"primitives\":[{{\"attributes\":{{\"POSITION\":0,\"COLOR_0\":1}},\"mode\":0}}]}}],\
         \"buffers\":[{{\"byteLength\":{}}}],\
         \"bufferViews\":[{{\"buffer\":0,\"byteOffset\":0,\"byteLength\":{pb},\"target\":34962}},{{\"buffer\":0,\"byteOffset\":{pb},\"byteLength\":{cb},\"target\":34962}}],\
         \"accessors\":[{{\"bufferView\":0,\"componentType\":5126,\"count\":{n},\"type\":\"VEC3\"{bounds}}},\
         {{\"bufferView\":1,\"componentType\":5123,\"normalized\":true,\"count\":{n},\"type\":\"VEC4\"}}]}}",
        pb + cb
    );
    while js.len() % 4 != 0 {
        js.push(' ');
    }
    let total = 28 + js.len() as u64 + pb + cb;
    fsx::write_atomic(path, |w| {
        if total > u32::MAX as u64 {
            return Err(too_big("GLB", n));
        }
        w.write_all(&0x46546C67u32.to_le_bytes())?;
        w.write_all(&2u32.to_le_bytes())?;
        w.write_all(&(total as u32).to_le_bytes())?;
        w.write_all(&(js.len() as u32).to_le_bytes())?;
        w.write_all(&0x4E4F534Au32.to_le_bytes())?;
        w.write_all(js.as_bytes())?;
        w.write_all(&((pb + cb) as u32).to_le_bytes())?;
        w.write_all(&0x004E4942u32.to_le_bytes())?;
        for i in 0..n {
            for v in p.at32(i) {
                w.write_all(&v.to_le_bytes())?;
            }
        }
        for c in p.rgb {
            for v in [lin[c[0] as usize], lin[c[1] as usize], lin[c[2] as usize], 65535] {
                w.write_all(&v.to_le_bytes())?;
            }
        }
        Ok(())
    })
}

/// LAS 1.2, point format 2 (XYZ + RGB). Stored Z-up as (x, -z, y), a rotation
/// of the Y-up frame, because every LAS tool reads Z as height. LAS keeps
/// i32 = (v - offset) / scale; the scale is the largest power of ten no
/// coarser than float32 at this extent, so nothing is lost and i32 keeps
/// headroom. `date` is (year, day of year).
pub fn las(path: &Path, p: &Pts, date: (u16, u16)) -> Result<(), String> {
    let n = p.len();
    let zup = |i: usize| {
        let v = p.at(i);
        [v[0], -v[2], v[1]]
    };
    let (mut lo, mut hi) = ([0.0f64; 3], [0.0f64; 3]);
    if n > 0 {
        (lo, hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
        for i in 0..n {
            let v = zup(i);
            for k in 0..3 {
                lo[k] = lo[k].min(v[k]);
                hi[k] = hi[k].max(v[k]);
            }
        }
    }
    let extent = (0..3).map(|k| hi[k] - lo[k]).fold(0.0f64, f64::max);
    let scale = if extent > 0.0 { 10f64.powf((extent / 16_777_216.0).log10().floor()) } else { 1e-3 };
    let offset = [(lo[0] + hi[0]) / 2.0, (lo[1] + hi[1]) / 2.0, (lo[2] + hi[2]) / 2.0];
    let q = |v: f64, k: usize| ((v - offset[k]) / scale).round_ties_even();
    // Bounds as stored, so header and points agree to the last digit.
    let stored = |b: [f64; 3]| [0, 1, 2].map(|k| offset[k] + q(b[k], k) * scale);
    let (lo, hi) = (stored(lo), stored(hi));

    fsx::write_atomic(path, |w| {
        if n > u32::MAX as usize {
            return Err(too_big("LAS 1.2", n));
        }
        let name = |s: &str| {
            let mut b = [0u8; 32];
            b[..s.len()].copy_from_slice(s.as_bytes());
            b
        };
        w.write_all(b"LASF")?;
        w.write_all(&[0; 20])?; // source id, encoding, project GUID
        w.write_all(&[1, 2])?; // version 1.2
        w.write_all(&name("OTHER"))?;
        w.write_all(&name("vloopmap"))?;
        w.write_all(&date.1.to_le_bytes())?;
        w.write_all(&date.0.to_le_bytes())?;
        w.write_all(&227u16.to_le_bytes())?; // header size
        w.write_all(&227u32.to_le_bytes())?; // offset to points
        w.write_all(&0u32.to_le_bytes())?; // no variable-length records
        w.write_all(&[2])?; // point format
        w.write_all(&26u16.to_le_bytes())?; // record length
        w.write_all(&(n as u32).to_le_bytes())?;
        w.write_all(&(n as u32).to_le_bytes())?; // all are return 1
        w.write_all(&[0; 16])?;
        for v in [scale, scale, scale, offset[0], offset[1], offset[2], hi[0], lo[0], hi[1], lo[1], hi[2], lo[2]] {
            w.write_all(&v.to_le_bytes())?;
        }
        for i in 0..n {
            let v = zup(i);
            let mut rec = [0u8; 26];
            for k in 0..3 {
                rec[k * 4..k * 4 + 4].copy_from_slice(&(q(v[k], k) as i32).to_le_bytes());
            }
            rec[14] = 0b001001; // return 1 of 1
            for k in 0..3 {
                rec[20 + k * 2..22 + k * 2].copy_from_slice(&(p.rgb[i][k] as u16 * 257).to_le_bytes());
            }
            w.write_all(&rec)?;
        }
        Ok(())
    })
}

// --- cameras ---------------------------------------------------------------

/// One camera as a trainer wants it: pose and pinhole intrinsics in the pixel
/// frame of the image file named `name`.
#[derive(Debug, Clone, PartialEq)]
pub struct Cam {
    pub name: String,
    pub c2w: [f64; 16],
    pub fx: f64,
    pub fy: f64,
    pub cx: f64,
    pub cy: f64,
    pub w: u32,
    pub h: u32,
    /// Radial distortion (OpenCV's k1, k2); zero is a pinhole.
    pub k1: f64,
    pub k2: f64,
}

/// COLMAP text model: cameras.txt, images.txt, points3D.txt in `sparse`.
/// The cloud is thinned to about 300,000 points: trainers use it only to start from.
pub fn colmap(sparse: &Path, cams: &[Cam], p: &Pts) -> Result<usize, String> {
    fsx::write_atomic(&sparse.join("cameras.txt"), |w| {
        // One model for the whole file: OPENCV once any lens has distortion.
        let bent = cams.iter().any(|c| c.k1 != 0.0 || c.k2 != 0.0);
        writeln!(w, "# CAMERA_ID MODEL WIDTH HEIGHT fx fy cx cy{}", if bent { " k1 k2 p1 p2" } else { "" })?;
        for (i, c) in cams.iter().enumerate() {
            if bent {
                writeln!(w, "{} OPENCV {} {} {:.6} {:.6} {:.6} {:.6} {:.8} {:.8} 0 0", i + 1, c.w, c.h, c.fx, c.fy, c.cx, c.cy, c.k1, c.k2)?;
            } else {
                writeln!(w, "{} PINHOLE {} {} {:.6} {:.6} {:.6} {:.6}", i + 1, c.w, c.h, c.fx, c.fy, c.cx, c.cy)?;
            }
        }
        Ok(())
    })?;
    fsx::write_atomic(&sparse.join("images.txt"), |w| {
        writeln!(w, "# IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME")?;
        for (i, c) in cams.iter().enumerate() {
            let m = &c.c2w;
            // World-to-camera: R^T and -R^T t.
            let rw: M3 = [[m[0], m[4], m[8]], [m[1], m[5], m[9]], [m[2], m[6], m[10]]];
            let t = m3::scale(m3::mulv(&rw, [m[3], m[7], m[11]]), -1.0);
            let q = m3::quat(&rw);
            writeln!(w, "{} {:.9} {:.9} {:.9} {:.9} {:.9} {:.9} {:.9} {} {}\n", i + 1, q[0], q[1], q[2], q[3], t[0], t[1], t[2], i + 1, c.name)?;
        }
        Ok(())
    })?;
    let step = (p.len() / 300_000).max(1);
    let mut kept = 0;
    fsx::write_atomic(&sparse.join("points3D.txt"), |w| {
        writeln!(w, "# POINT3D_ID X Y Z R G B ERROR TRACK[]")?;
        for i in (0..p.len()).step_by(step) {
            let (v, c) = (p.at32(i), p.rgb[i]);
            kept += 1;
            writeln!(w, "{kept} {:.6} {:.6} {:.6} {} {} {} 0.0", v[0], v[1], v[2], c[0], c[1], c[2])?;
        }
        Ok(())
    })?;
    Ok(kept)
}

/// transforms.json for Nerfstudio, instant-ngp and the trainers that read it.
/// Camera axes go from OpenCV to OpenGL (Y up, -Z forward) by negating the Y
/// and Z columns. The first camera's intrinsics are written at the top for
/// readers that want one set; every frame also carries its own, because a
/// set can hold more than one lens setting.
pub fn transforms(path: &Path, cams: &[Cam]) -> Result<(), String> {
    let intr = |c: &Cam, pad: &str| {
        format!(
            "{pad}\"fl_x\": {},\n{pad}\"fl_y\": {},\n{pad}\"cx\": {},\n{pad}\"cy\": {},\n{pad}\"w\": {},\n{pad}\"h\": {},\n{}",
            num(c.fx),
            num(c.fy),
            num(c.cx),
            num(c.cy),
            c.w,
            c.h,
            if c.k1 != 0.0 || c.k2 != 0.0 { format!("{pad}\"k1\": {},\n{pad}\"k2\": {},\n{pad}\"p1\": 0.0,\n{pad}\"p2\": 0.0,\n", num(c.k1), num(c.k2)) } else { String::new() }
        )
    };
    let mut s = String::from("{\n  \"camera_model\": \"OPENCV\",\n");
    s.push_str(&intr(&cams[0], "  "));
    s.push_str("  \"_convention\": \"OpenGL (Y-up, -Z forward); the model's c2w flipped via diag(1,-1,-1,1)\",\n  \"_colmap_compatible\": true,\n  \"frames\": [\n");
    for (i, c) in cams.iter().enumerate() {
        // Names are frame_NNNNN.ext: nothing in them needs escaping.
        s.push_str(&format!("    {{\n      \"file_path\": \"colmap/images/{}\",\n", c.name));
        s.push_str(&intr(c, "      "));
        s.push_str("      \"transform_matrix\": [\n");
        for r in 0..4 {
            let m = &c.c2w[r * 4..r * 4 + 4];
            s.push_str(&format!("        [{}, {}, {}, {}]{}\n", num(m[0]), num(-m[1]), num(-m[2]), num(m[3]), if r < 3 { "," } else { "" }));
        }
        s.push_str(&format!("      ]\n    }}{}\n", if i + 1 < cams.len() { "," } else { "" }));
    }
    s.push_str("  ]\n}\n");
    fsx::write_text(path, &s)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_ply_holds_every_point_in_order() {
        let dir = fsx::test_dir("ply");
        let xyz = vec![[0.0f32, 1.0, 2.0], [-3.5, 0.25, 7.0]];
        let rgb = vec![[255u8, 0, 128], [6, 7, 8]];
        let path = dir.join("scene.ply");
        ply(&path, &Pts { xyz: &xyz, rgb: &rgb, r: m3::IDENT }).unwrap();
        let b = std::fs::read(&path).unwrap();
        let head = b.windows(11).position(|w| w == b"end_header\n").unwrap() + 11;
        assert!(String::from_utf8_lossy(&b[..head]).contains("element vertex 2\n"));
        assert_eq!(b.len() - head, 2 * 15);
        let z = f32::from_le_bytes(b[head + 15 + 8..head + 15 + 12].try_into().unwrap());
        assert_eq!((z, &b[head + 27..head + 30]), (7.0, &[6u8, 7, 8][..]));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn las_header_is_227_bytes_and_bounds_hold_every_point() {
        let dir = fsx::test_dir("las");
        let xyz = vec![[0.0f32, 1.0, 2.0], [-3.5, 0.25, 7.0], [10.0, -2.0, 0.5]];
        let rgb = vec![[255u8, 0, 128]; 3];
        let p = Pts { xyz: &xyz, rgb: &rgb, r: m3::IDENT };
        let path = dir.join("a.las");
        las(&path, &p, (2026, 341)).unwrap();
        let b = std::fs::read(&path).unwrap();
        assert_eq!(b.len(), 227 + 3 * 26);
        let f = |o: usize| f64::from_le_bytes(b[o..o + 8].try_into().unwrap());
        let (scale, off) = (f(131), [f(155), f(163), f(171)]);
        let (max, min) = ([f(179), f(195), f(211)], [f(187), f(203), f(219)]);
        for i in 0..3 {
            let rec = &b[227 + i * 26..];
            let want = [xyz[i][0] as f64, -(xyz[i][2] as f64), xyz[i][1] as f64];
            for k in 0..3 {
                let v = i32::from_le_bytes(rec[k * 4..k * 4 + 4].try_into().unwrap()) as f64 * scale + off[k];
                assert!((v - want[k]).abs() <= scale, "{v} vs {}", want[k]);
                assert!(v >= min[k] - 1e-12 && v <= max[k] + 1e-12);
            }
            assert_eq!(u16::from_le_bytes([rec[20], rec[21]]), 65535);
        }
        // An empty cloud and a single point still give a valid file.
        las(&path, &Pts { xyz: &[], rgb: &[], r: m3::IDENT }, (2026, 1)).unwrap();
        assert_eq!(std::fs::read(&path).unwrap().len(), 227);
        las(&path, &Pts { xyz: &xyz[..1], rgb: &rgb[..1], r: m3::IDENT }, (2026, 1)).unwrap();
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn glb_lengths_add_up() {
        let dir = fsx::test_dir("glb");
        let xyz = vec![[0.0f32, 1.0, 2.0], [-3.5, 0.25, 7.0]];
        let rgb = vec![[255u8, 0, 128], [1, 2, 3]];
        let path = dir.join("a.glb");
        glb(&path, &Pts { xyz: &xyz, rgb: &rgb, r: m3::IDENT }).unwrap();
        let b = std::fs::read(&path).unwrap();
        let u = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap()) as usize;
        assert_eq!((u(0), u(4), u(8)), (0x46546C67, 2, b.len()));
        let jl = u(12);
        assert_eq!(jl % 4, 0);
        let doc = std::str::from_utf8(&b[20..20 + jl]).unwrap();
        assert!(doc.contains("\"min\":[-3.5,0.25,2.0],\"max\":[0.0,1.0,7.0]"), "{doc}");
        assert_eq!(u(20 + jl), 2 * 20);
        assert_eq!(b.len(), 28 + jl + 40);
        // White stays full scale, black stays zero.
        let col = &b[28 + jl + 24..];
        assert_eq!(u16::from_le_bytes([col[0], col[1]]), 65535);
        assert_eq!(u16::from_le_bytes([col[2], col[3]]), 0);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn a_colmap_camera_reads_back_as_the_pose_it_came_from() {
        let dir = fsx::test_dir("colmap");
        // A camera turned a quarter about Y, standing at (1, 2, 3).
        let c2w = [0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 2.0, -1.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 1.0];
        let cam = Cam { name: "frame_00000.jpg".into(), c2w, fx: 800.0, fy: 810.0, cx: 512.0, cy: 339.0, w: 1024, h: 678, k1: 0.0, k2: 0.0 };
        let (xyz, rgb) = (vec![[0.0f32; 3]; 5], vec![[9u8; 3]; 5]);
        assert_eq!(colmap(&dir, &[cam.clone()], &Pts { xyz: &xyz, rgb: &rgb, r: m3::IDENT }).unwrap(), 5);
        let cams = std::fs::read_to_string(dir.join("cameras.txt")).unwrap();
        assert!(cams.contains("1 PINHOLE 1024 678 800.000000 810.000000 512.000000 339.000000"));
        let images = std::fs::read_to_string(dir.join("images.txt")).unwrap();
        let v: Vec<f64> = images.lines().nth(1).unwrap().split(' ').skip(1).take(7).map(|x| x.parse().unwrap()).collect();
        // Camera centre = -R^T t, with R from the quaternion (w x y z).
        let (w, x, y, z) = (v[0], v[1], v[2], v[3]);
        let r = [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ];
        let t = [v[4], v[5], v[6]];
        for k in 0..3 {
            let centre = -(r[0][k] * t[0] + r[1][k] * t[1] + r[2][k] * t[2]);
            assert!((centre - [1.0, 2.0, 3.0][k]).abs() < 1e-8);
        }
        transforms(&dir.join("transforms.json"), &[cam]).unwrap();
        let tf = std::fs::read_to_string(dir.join("transforms.json")).unwrap();
        assert!(tf.contains("\"file_path\": \"colmap/images/frame_00000.jpg\""));
        assert_eq!(tf.matches("\"fl_x\": 800.0").count(), 2, "once at the top, once on the frame");
        let _ = std::fs::remove_dir_all(dir);
    }
}
