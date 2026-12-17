//! Photos in: decode, turn upright, bring to the working size.
//!
//! The working size and the resize are the reference's (loopmap/inference.py
//! and Pillow's BICUBIC on 8-bit pixels), because the model was trained on
//! what that pipeline produces.

use std::path::{Path, PathBuf};
use std::sync::Mutex;

/// 8-bit RGB, rows top to bottom.
pub struct Rgb {
    pub w: usize,
    pub h: usize,
    pub px: Vec<u8>,
}

/// The EXIF orientation (1-8) in a JPEG's EXIF block, if it has one.
fn orientation(exif: &[u8]) -> Option<u16> {
    crate::exif::tiff_orientation(exif).map(|(_, _, v)| v).filter(|v| (1..=8).contains(v))
}

/// Apply an EXIF orientation: what Pillow's exif_transpose does.
fn upright(src: Rgb, orient: u16) -> Rgb {
    if orient <= 1 || orient > 8 {
        return src;
    }
    let (w, h) = (src.w, src.h);
    let (ow, oh) = if orient >= 5 { (h, w) } else { (w, h) };
    let mut px = vec![0u8; ow * oh * 3];
    for y in 0..oh {
        for x in 0..ow {
            let (sx, sy) = match orient {
                2 => (w - 1 - x, y),
                3 => (w - 1 - x, h - 1 - y),
                4 => (x, h - 1 - y),
                5 => (y, x),
                6 => (y, h - 1 - x),
                7 => (w - 1 - y, h - 1 - x),
                _ => (w - 1 - y, x),
            };
            px[(y * ow + x) * 3..][..3].copy_from_slice(&src.px[(sy * w + sx) * 3..][..3]);
        }
    }
    Rgb { w: ow, h: oh, px }
}

/// A jpg or png, given its bytes, as upright RGB. A JPEG is decoded `shrink`
/// times smaller (1, 2, 4 or 8: its own transform does that, at a fraction
/// of the work); a PNG always comes whole. The second value says which.
pub fn load(path: &Path, file: &[u8], shrink: usize) -> Result<(Rgb, usize), String> {
    let bad = |what: String| format!("{}: {what}", path.display());
    if file.len() < 2 {
        return Err(bad("empty file".into()));
    }
    if file[..2] == [0x89, b'P'] {
        let mut dec = png::Decoder::new(file);
        dec.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
        let mut r = dec.read_info().map_err(|e| bad(format!("not a readable png: {e}")))?;
        let mut buf = vec![0u8; r.output_buffer_size()];
        let info = r.next_frame(&mut buf).map_err(|e| bad(format!("not a readable png: {e}")))?;
        let (w, h) = (info.width as usize, info.height as usize);
        let n = match info.color_type {
            png::ColorType::Rgb => 3,
            png::ColorType::Rgba => 4,
            png::ColorType::Grayscale => 1,
            png::ColorType::GrayscaleAlpha => 2,
            png::ColorType::Indexed => return Err(bad("a palette png that did not expand".into())),
        };
        // Alpha is dropped, not blended: what Pillow's convert("RGB") does.
        let mut px = Vec::with_capacity(w * h * 3);
        for p in buf[..w * h * n].chunks(n) {
            let grey = [p[0]; 3];
            px.extend_from_slice(if n >= 3 { &p[..3] } else { &grey });
        }
        return Ok((Rgb { w, h, px }, 1));
    }
    let mut dec = jpeg_decoder::Decoder::new(file);
    if shrink > 1 {
        dec.read_info().map_err(|e| bad(format!("not a readable jpg: {e}")))?;
        let full = dec.info().ok_or_else(|| bad("not a readable jpg".into()))?;
        let part = |v: u16| (v as usize).div_ceil(shrink) as u16;
        dec.scale(part(full.width), part(full.height)).map_err(|e| bad(format!("not a readable jpg: {e}")))?;
    }
    let raw = dec.decode().map_err(|e| bad(format!("not a readable jpg: {e}")))?;
    let info = dec.info().ok_or_else(|| bad("not a readable jpg".into()))?;
    let (w, h) = (info.width as usize, info.height as usize);
    let px: Vec<u8> = match info.pixel_format {
        jpeg_decoder::PixelFormat::RGB24 => raw,
        jpeg_decoder::PixelFormat::L8 => raw.iter().flat_map(|v| [*v; 3]).collect(),
        jpeg_decoder::PixelFormat::L16 => raw.chunks(2).flat_map(|v| [v[0]; 3]).collect(),
        jpeg_decoder::PixelFormat::CMYK32 => raw.chunks(4).flat_map(|v| [0, 1, 2].map(|c| (v[c] as u32 * v[3] as u32 / 255) as u8)).collect(),
    };
    if px.len() != w * h * 3 {
        return Err(bad("the jpg decoded to an unexpected size".into()));
    }
    let orient = dec.exif_data().and_then(orientation).unwrap_or(1);
    Ok((upright(Rgb { w, h, px }, orient), shrink.max(1)))
}

/// How many times smaller a photo may be decoded when `side` pixels of it
/// are to become `long`: the most of 8, 4 and 2 that still leaves twice the
/// pixels the resize needs, so the result is the resampler's, not the
/// decoder's.
fn shrink_for(side: u32, long: usize) -> usize {
    [8, 4, 2].into_iter().find(|k| side as usize / k >= 2 * long).unwrap_or(1)
}

/// Working size (h, w) for a photo: long side `long`, both sides the nearest
/// multiple of 16 (halves round up).
pub fn size(h: usize, w: usize, long: usize) -> (usize, usize) {
    let scale = long as f64 / h.max(w) as f64;
    let side = |s: usize| (((s as f64 * scale / 16.0 + 0.5).floor() as usize) * 16).max(16);
    (side(h), side(w))
}

/// Pillow's resampling taps for one axis: per output pixel the first input
/// pixel, the tap count, and the taps as 22-bit fixed point.
fn taps(inp: usize, out: usize) -> (Vec<(usize, usize)>, Vec<i32>, usize) {
    let cubic = |x: f64| {
        let (x, a) = (x.abs(), -0.5);
        if x < 1.0 {
            ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0
        } else if x < 2.0 {
            (((x - 5.0) * x + 8.0) * x - 4.0) * a
        } else {
            0.0
        }
    };
    let scale = inp as f64 / out as f64;
    let fs = scale.max(1.0);
    let support = 2.0 * fs;
    let ksize = support.ceil() as usize * 2 + 1;
    let (mut bounds, mut kk) = (Vec::with_capacity(out), vec![0i32; out * ksize]);
    let mut k = vec![0f64; ksize];
    for xx in 0..out {
        let center = (xx as f64 + 0.5) * scale;
        let xmin = ((center - support + 0.5) as i64).max(0) as usize;
        let n = ((center + support + 0.5) as i64).min(inp as i64) as usize - xmin;
        let mut ww = 0.0;
        for (x, kx) in k.iter_mut().enumerate().take(n) {
            *kx = cubic(((x + xmin) as f64 - center + 0.5) / fs);
            ww += *kx;
        }
        for x in 0..n {
            let v = if ww != 0.0 { k[x] / ww } else { k[x] } * (1u32 << 22) as f64;
            kk[xx * ksize + x] = if v < 0.0 { (v - 0.5) as i32 } else { (v + 0.5) as i32 };
        }
        bounds.push((xmin, n));
    }
    (bounds, kk, ksize)
}

/// Pillow's Image.resize(..., BICUBIC) on 8-bit RGB: columns first, then
/// rows, each pass rounded to 8 bits.
pub fn resize(src: &Rgb, w: usize, h: usize) -> Rgb {
    let clip = |v: i32| (v >> 22).clamp(0, 255) as u8;
    let wide = if w == src.w {
        None
    } else {
        let (b, kk, ks) = taps(src.w, w);
        let mut px = vec![0u8; w * src.h * 3];
        for y in 0..src.h {
            let row = &src.px[y * src.w * 3..][..src.w * 3];
            for x in 0..w {
                let (x0, n) = b[x];
                let k = &kk[x * ks..][..n];
                let mut s = [1i32 << 21; 3];
                for (i, kv) in k.iter().enumerate() {
                    let p = &row[(x0 + i) * 3..][..3];
                    s[0] += p[0] as i32 * kv;
                    s[1] += p[1] as i32 * kv;
                    s[2] += p[2] as i32 * kv;
                }
                px[(y * w + x) * 3..][..3].copy_from_slice(&s.map(clip));
            }
        }
        Some(px)
    };
    let mid: &[u8] = wide.as_deref().unwrap_or(&src.px);
    if h == src.h {
        return Rgb { w, h, px: mid.to_vec() };
    }
    let (b, kk, ks) = taps(src.h, h);
    let mut px = vec![0u8; w * h * 3];
    let mut acc = vec![0i32; w * 3];
    for y in 0..h {
        let (y0, n) = b[y];
        acc.fill(1 << 21);
        for i in 0..n {
            let kv = kk[y * ks + i];
            let row = &mid[(y0 + i) * w * 3..][..w * 3];
            for (a, p) in acc.iter_mut().zip(row) {
                *a += *p as i32 * kv;
            }
        }
        for (o, a) in px[y * w * 3..][..w * 3].iter_mut().zip(&acc) {
            *o = clip(*a);
        }
    }
    Rgb { w, h, px }
}

/// The part of a photo (upright, at its full size) the model is shown.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Crop {
    pub x0: u32,
    pub y0: u32,
    pub w: u32,
    pub h: u32,
}

/// What the photos' headers say before any is decoded: the shape the set is
/// worked in, which photos are held the other way, and the part of each
/// photo that has that shape.
pub struct Survey {
    /// Upright width and height of a photo of the shape, and held the way,
    /// most photos are.
    pub shape: (u32, u32),
    /// Upright size of every photo.
    pub sizes: Vec<(u32, u32)>,
    pub crops: Vec<Crop>,
    /// Photos worked on the grid turned a quarter: upright ones in a set of
    /// wide ones, or the other way round.
    pub turned: Vec<bool>,
    /// How many photos are of another shape, whichever way they are held.
    pub odd: usize,
}

/// Two sizes of one shape: aspect ratios within 1%, as the reference allows.
fn same_shape(a: (u32, u32), b: (u32, u32)) -> bool {
    let (ra, rb) = (a.0 as f64 / a.1 as f64, b.0 as f64 / b.1 as f64);
    (ra - rb).abs() <= 0.01 * ra.max(rb)
}

/// The grid every photo is worked on. Its shape is the one most photos
/// have, whichever way they are held; it lies the way most of those are
/// held (among equals, the way of the earliest). A photo held the other way
/// is worked whole on the grid turned a quarter. A photo of another shape
/// gives its middle, cut to the shape: still an exact camera, only its
/// centre is no longer the photo's. With `stretch` the whole photo is
/// squeezed onto the grid instead, which no pinhole camera describes.
pub fn shapes(sizes: &[(u32, u32)], stretch: bool) -> ((u32, u32), Vec<Crop>, Vec<bool>, usize) {
    let lying = |s: (u32, u32)| (s.0.max(s.1), s.0.min(s.1));
    let mut classes: Vec<((u32, u32), usize)> = Vec::new();
    for s in sizes {
        match classes.iter_mut().find(|c| same_shape(c.0, lying(*s))) {
            Some(c) => c.1 += 1,
            None => classes.push((lying(*s), 1)),
        }
    }
    // max_by_key keeps the last of equals: reversed, that is the earliest.
    let class = classes.iter().rev().max_by_key(|c| c.1).map(|c| c.0).unwrap_or((1, 1));
    let members = || sizes.iter().filter(move |s| same_shape(lying(**s), class));
    let tall = members().filter(|s| s.0 < s.1).count();
    let wide = members().count() - tall;
    let is_tall = if tall == wide { members().next().is_some_and(|s| s.0 < s.1) } else { tall > wide };
    let shape = members().find(|s| (s.0 < s.1) == is_tall).copied().unwrap_or((1, 1));
    let across = (shape.1, shape.0);

    let (mut crops, mut turned, mut odd) = (Vec::with_capacity(sizes.len()), Vec::with_capacity(sizes.len()), 0);
    for &(w, h) in sizes {
        let fits = same_shape((w, h), shape) || same_shape((w, h), across);
        // An odd photo takes whichever way the grid lies that is nearer its own.
        // (A square grid is the same both ways and turns nothing.)
        let turn = !same_shape(shape, across) && !same_shape((w, h), shape) && (same_shape((w, h), across) || (w < h) != is_tall);
        let ratio = if turn { across.0 as f64 / across.1 as f64 } else { shape.0 as f64 / shape.1 as f64 };
        crops.push(if stretch || fits {
            Crop { x0: 0, y0: 0, w, h }
        } else if w as f64 / h as f64 > ratio {
            let cw = ((h as f64 * ratio).round() as u32).clamp(1, w);
            Crop { x0: (w - cw) / 2, y0: 0, w: cw, h }
        } else {
            let ch = ((w as f64 / ratio).round() as u32).clamp(1, h);
            Crop { x0: 0, y0: (h - ch) / 2, w, h: ch }
        });
        turned.push(turn);
        odd += !fits as usize;
    }
    (shape, crops, turned, odd)
}

/// Read every photo's header.
pub fn survey(paths: &[PathBuf], stretch: bool) -> Result<Survey, String> {
    let mut sizes = Vec::with_capacity(paths.len());
    for p in paths {
        let (w, h) = crate::exif::info(p)?.upright();
        if w == 0 || h == 0 {
            return Err(format!("{}: the header says the photo is {w}x{h}", p.display()));
        }
        sizes.push((w, h));
    }
    let (shape, crops, turned, odd) = shapes(&sizes, stretch);
    Ok(Survey { shape, sizes, crops, turned, odd })
}

fn cut(src: Rgb, c: Crop) -> Rgb {
    let (x0, y0, w, h) = (c.x0 as usize, c.y0 as usize, c.w as usize, c.h as usize);
    if (x0, y0, w, h) == (0, 0, src.w, src.h) {
        return src;
    }
    let mut px = Vec::with_capacity(w * h * 3);
    for y in y0..y0 + h {
        px.extend_from_slice(&src.px[(y * src.w + x0) * 3..][..w * 3]);
    }
    Rgb { w, h, px }
}

/// Every frame at the working size, [h][w][3] bytes each, and that size.
/// A turned frame is [w][h][3]: the same grid, a quarter round.
pub fn load_all(paths: &[PathBuf], sv: &Survey, long: usize) -> Result<(usize, usize, Vec<Vec<u8>>), String> {
    let (h, w) = size(sv.shape.1 as usize, sv.shape.0 as usize, long);
    let slots: Mutex<Vec<Option<Result<Vec<u8>, String>>>> = Mutex::new((0..paths.len()).map(|_| None).collect());
    // Files are read one at a time and decoded many at a time: a hard disk
    // asked for twelve files at once spends its time seeking between them.
    let next = Mutex::new(0usize);
    let workers = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(paths.len());
    std::thread::scope(|s| {
        for _ in 0..workers {
            s.spawn(|| loop {
                let (i, file) = {
                    let mut at = next.lock().unwrap();
                    let i = *at;
                    if i >= paths.len() {
                        break;
                    }
                    *at += 1;
                    (i, std::fs::read(&paths[i]).map_err(|e| format!("{}: {e}", paths[i].display())))
                };
                let c = sv.crops[i];
                let r = file.and_then(|bytes| load(&paths[i], &bytes, shrink_for(c.w.max(c.h), long))).and_then(|(im, k)| {
                    // The plan and the cameras go by the header; the pixels must agree with it.
                    let part = |v: u32| (v as usize).div_ceil(k);
                    if (im.w, im.h) != (part(sv.sizes[i].0), part(sv.sizes[i].1)) {
                        return Err(format!("{}: the header says {}x{} but it decodes to {}x{} at 1/{k}", paths[i].display(), sv.sizes[i].0, sv.sizes[i].1, im.w, im.h));
                    }
                    // The part of the photo to show, in the pixels of the smaller decode.
                    let (x0, y0) = (c.x0 as usize / k, c.y0 as usize / k);
                    let c = Crop { x0: x0 as u32, y0: y0 as u32, w: part(c.w).min(im.w - x0) as u32, h: part(c.h).min(im.h - y0) as u32 };
                    let (fw, fh) = if sv.turned[i] { (h, w) } else { (w, h) };
                    Ok(resize(&cut(im, c), fw, fh).px)
                });
                slots.lock().unwrap()[i] = Some(r);
            });
        }
    });
    let frames = slots.into_inner().unwrap().into_iter().map(|s| s.unwrap()).collect::<Result<Vec<_>, _>>()?;
    Ok((h, w, frames))
}

/// The frames `which`, all of them h x w, as the encoder wants them:
/// [n][3][h][w] in 0..1.
pub fn planar(frames: &[Vec<u8>], which: &[usize], h: usize, w: usize) -> Vec<f32> {
    let mut v = vec![0f32; which.len() * 3 * h * w];
    for (i, fr) in which.iter().map(|f| &frames[*f]).enumerate() {
        for c in 0..3 {
            let plane = &mut v[(i * 3 + c) * h * w..][..h * w];
            for (o, p) in plane.iter_mut().zip(fr.chunks(3)) {
                *o = p[c] as f32 / 255.0;
            }
        }
    }
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_photo_held_the_other_way_is_whole_and_an_odd_one_gives_its_middle() {
        // Three wide photos, one taken upright, one smaller, one of another shape.
        let sizes = [(4000, 3000), (4000, 3000), (3000, 4000), (4000, 3000), (2000, 1500), (1920, 1080), (1080, 1920)];
        let (shape, crops, turned, odd) = shapes(&sizes, false);
        assert_eq!((shape, odd), ((4000, 3000), 2));
        assert_eq!(turned, [false, false, true, false, false, false, true]);
        assert_eq!(crops[2], Crop { x0: 0, y0: 0, w: 3000, h: 4000 }, "held the other way: whole, on the grid turned");
        assert_eq!(crops[4], Crop { x0: 0, y0: 0, w: 2000, h: 1500 }, "another size of the same shape is whole");
        // 1080 high at 4:3 is 1440 wide, taken from the middle of 1920; upright, the same turned.
        assert_eq!(crops[5], Crop { x0: 240, y0: 0, w: 1440, h: 1080 });
        assert_eq!(crops[6], Crop { x0: 0, y0: 240, w: 1080, h: 1440 });
        // Squeezing uses every photo whole, on the grid lying its way.
        let (_, crops, turned, _) = shapes(&sizes, true);
        assert!(crops.iter().zip(&sizes).all(|(c, s)| (c.w, c.h) == *s) && turned[6]);
        // Most photos decide how the grid lies, not the first; among equals the earliest does.
        assert_eq!(shapes(&[(3000, 4000), (4000, 3000), (4000, 3000)], false).0, (4000, 3000));
        assert_eq!(shapes(&[(3000, 4000), (4000, 3000)], false).0, (3000, 4000));
        assert_eq!(shapes(&[(3000, 4000), (4000, 3000)], false).2, [false, true]);
        // The shape most photos have wins whichever way they are held: two 4:3 against one 16:9.
        assert_eq!(shapes(&[(1920, 1080), (3000, 4000), (4000, 3000)], false).0, (3000, 4000));
        // A square set turns nothing.
        assert_eq!(shapes(&[(500, 500), (300, 400)], false).2, [false, false]);
        let img = Rgb { w: 3, h: 2, px: (0..18).collect() };
        let c = cut(img, Crop { x0: 1, y0: 1, w: 2, h: 1 });
        assert_eq!((c.w, c.h, c.px), (2, 1, vec![12, 13, 14, 15, 16, 17]));
    }

    #[test]
    fn a_large_photo_is_decoded_smaller_but_never_under_twice_what_is_needed() {
        assert_eq!(shrink_for(6048, 512), 4, "1512 is over 1024; an eighth, 756, is not");
        assert_eq!(shrink_for(6048, 256), 8);
        assert_eq!(shrink_for(4000, 448), 4);
        assert_eq!(shrink_for(1024, 512), 1, "the reference's own pixels when there is nothing to spare");
        assert_eq!(shrink_for(2047, 512), 1);
    }

    #[test]
    fn working_size_follows_the_reference() {
        assert_eq!(size(678, 1024, 512), (336, 512));
        assert_eq!(size(3000, 4000, 512), (384, 512));
        assert_eq!(size(4000, 3000, 512), (512, 384));
        assert_eq!(size(100, 4000, 512), (16, 512), "never less than one patch");
        assert_eq!(size(1080, 1920, 512), (288, 512));
        // 1000 x 1048: 1000 * 512 / 1048 / 16 = 30.53 -> 31 patches.
        assert_eq!(size(1000, 1048, 512), (496, 512));
    }

    #[test]
    fn resize_keeps_flat_colour_and_exact_size() {
        let src = Rgb { w: 37, h: 23, px: [10u8, 200, 77].repeat(37 * 23) };
        for (w, h) in [(16, 16), (37, 16), (64, 23), (80, 48)] {
            let r = resize(&src, w, h);
            assert_eq!((r.w, r.h, r.px.len()), (w, h, w * h * 3));
            assert!(r.px.chunks(3).all(|p| p == [10, 200, 77]), "{w}x{h}");
        }
    }

    #[test]
    fn taps_sum_to_one() {
        for (i, o) in [(4000, 512), (678, 336), (100, 400), (16, 16)] {
            let (b, kk, ks) = taps(i, o);
            for (x, (x0, n)) in b.iter().enumerate() {
                assert!(x0 + n <= i);
                let s: i64 = kk[x * ks..][..*n].iter().map(|v| *v as i64).sum();
                assert!((s - (1 << 22)).abs() <= *n as i64, "{i}->{o} at {x}: {s}");
            }
        }
    }

    #[test]
    fn orientations_turn_the_right_way() {
        // A 2 x 1 image: left pixel red, right pixel green.
        let img = || Rgb { w: 2, h: 1, px: vec![255, 0, 0, 0, 255, 0] };
        let red_at = |r: &Rgb| r.px.chunks(3).position(|p| p[0] == 255).unwrap();
        assert_eq!(red_at(&upright(img(), 1)), 0);
        assert_eq!(red_at(&upright(img(), 2)), 1);
        assert_eq!(red_at(&upright(img(), 3)), 1);
        // 6: rotate a quarter turn clockwise: the left pixel ends on top.
        let r = upright(img(), 6);
        assert_eq!((r.w, r.h, red_at(&r)), (1, 2, 0));
        // 8: a quarter turn the other way: the left pixel ends at the bottom.
        let r = upright(img(), 8);
        assert_eq!((r.w, r.h, red_at(&r)), (1, 2, 1));
    }

    #[test]
    fn exif_orientation_is_read_in_both_byte_orders() {
        let le = [b"II\x2a\x00\x08\x00\x00\x00\x01\x00".as_slice(), b"\x12\x01\x03\x00\x01\x00\x00\x00\x06\x00\x00\x00"].concat();
        let be = [b"MM\x00\x2a\x00\x00\x00\x08\x00\x01".as_slice(), b"\x01\x12\x00\x03\x00\x00\x00\x01\x00\x08\x00\x00"].concat();
        assert_eq!(orientation(&le), Some(6));
        assert_eq!(orientation(&be), Some(8));
        assert_eq!(orientation(b"junk"), None);
    }
}
