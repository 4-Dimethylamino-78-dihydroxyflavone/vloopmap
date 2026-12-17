//! Which pixels become points.
//!
//! LoopMap has no confidence output: its depth head ends in one number per
//! pixel. What the family calls `-c` ("drop this fraction of the least
//! trusted points") therefore needs a stand-in for trust. The stand-in is
//! `doubt`, computed per pixel from the depth map alone; the `-c` fraction
//! of pixels with the highest doubt, over the whole scene, is left out of
//! scene.ply. Cameras and depth are never touched by it.

/// How little to trust one pixel's depth, given its own depth `d` and the
/// depths of its four neighbours (left, right, up, down; a neighbour outside
/// the image repeats `d`). All depths are positive and finite.
///
/// Larger = dropped earlier. Only the order matters, not the scale.
///
/// What a depth network gets wrong is the rim of things: between a near
/// object and the wall behind it the head has to output *some* depth, and
/// those in-between pixels become the streaks ("flying pixels") that trail
/// from every silhouette in the cloud.
pub fn doubt(d: f32, near: [f32; 4]) -> f32 {
    // TODO(human): choose the measure. Until then: the largest jump to a
    // neighbour, relative to the nearer of the two depths, so a step of
    // 10 cm at 1 m counts like a step of 1 m at 10 m.
    near.iter().map(|n| (d - n).abs() / d.min(*n)).fold(0.0, f32::max)
}

/// `doubt` of every pixel of one [h][w] depth map, as the 16 high bits of
/// the float: 2 bytes a pixel instead of 4, and for positive floats those
/// bits sort the same way the numbers do. Depth that is not a positive
/// finite number gets the highest value and never becomes a point.
pub fn doubts(depth: &[f32], h: usize, w: usize) -> Vec<u16> {
    let ok = |v: f32| v.is_finite() && v > 0.0;
    let mut out = vec![u16::MAX; h * w];
    for y in 0..h {
        for x in 0..w {
            let d = depth[y * w + x];
            if !ok(d) {
                continue;
            }
            let at = |yy: usize, xx: usize| {
                let v = depth[yy * w + xx];
                if ok(v) {
                    v
                } else {
                    d
                }
            };
            let near = [at(y, x.saturating_sub(1)), at(y, (x + 1).min(w - 1)), at(y.saturating_sub(1), x), at((y + 1).min(h - 1), x)];
            let s = doubt(d, near);
            out[y * w + x] = if s.is_finite() && s >= 0.0 { ((s.to_bits() >> 16) as u16).min(u16::MAX - 1) } else { u16::MAX - 1 };
        }
    }
    out
}

/// Where to cut when the `drop` fraction (0-1) of the usable pixels is to be
/// left out: pixels whose doubt is below the returned limit become points,
/// and the count says how many that is. Pixels of equal doubt stay or go
/// together, so slightly fewer than asked may be dropped, never more.
pub fn cut(all: &[Vec<u16>], drop: f32) -> (u32, usize) {
    let mut hist = vec![0usize; 1 << 16];
    for v in all.iter().flatten() {
        hist[*v as usize] += 1;
    }
    let usable: usize = hist[..u16::MAX as usize].iter().sum();
    let want = usable - (usable as f64 * drop.clamp(0.0, 1.0) as f64).floor() as usize;
    let (mut kept, mut limit) = (0usize, 0u32);
    for (i, n) in hist[..u16::MAX as usize].iter().enumerate() {
        if kept >= want {
            break;
        }
        kept += n;
        limit = i as u32 + 1;
    }
    (limit, kept)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_flat_wall_is_trusted_more_than_a_rim() {
        // 4 x 3: a wall at 2 m with one column of a near object at 1 m.
        let d = [2.0, 2.0, 1.0, 1.0, 2.0, 2.0, 1.0, 1.0, 2.0, 2.0, 1.0, 1.0];
        let s = doubts(&d, 3, 4);
        assert_eq!(s[0], s[4], "same surroundings, same doubt");
        assert!(s[1] > s[0], "the wall pixel beside the object is a rim");
        assert!(s[2] > s[3], "so is the object's own edge");
    }

    #[test]
    fn bad_depth_never_becomes_a_point() {
        let d = [1.0, f32::NAN, 1.0, f32::INFINITY, 1.0, 0.0, 1.0, -3.0, 1.0];
        let s = doubts(&d, 3, 3);
        assert_eq!(s.iter().filter(|v| **v == u16::MAX).count(), 4);
        let (limit, kept) = cut(&[s.clone()], 0.0);
        assert_eq!(kept, 5);
        assert!(s.iter().filter(|v| (**v as u32) < limit).count() == 5);
    }

    #[test]
    fn the_cut_drops_no_more_than_asked() {
        let s: Vec<u16> = (0..1000u16).collect();
        let (limit, kept) = cut(&[s], 0.25);
        assert_eq!((limit, kept), (750, 750));
        // Ties stay together: half asked, but all pixels are equal.
        let (_, kept) = cut(&[vec![7u16; 100]], 0.5);
        assert_eq!(kept, 100);
        assert_eq!(cut(&[vec![7u16; 100]], 1.0), (0, 0));
    }
}
