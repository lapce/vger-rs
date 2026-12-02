//! Stages the regions added to an atlas since the last frame in one buffer.
//!
//! Every region goes up inside a zero frame of [`FRAME`] texels. Glyph quads
//! sample at most two texels beyond their region (one texel of bounds plus
//! linear filtering), and the packer keeps regions `RECT_PADDING` apart, so the
//! stale texels a region can reach after a clear are rewritten together with
//! it. A cleared atlas therefore needs no full-texture zero upload, and
//! `wgpu` zero-initializes the staging buffer (`mapped_at_creation: true`), so
//! the zero frames cost no extra copying.

use crate::atlas::Atlas;

/// Zero texels uploaded around each region: half the packer's spacing, so the
/// frames of neighbouring regions meet but never cover another region.
pub(crate) const FRAME: u32 = (Atlas::RECT_PADDING / 2) as u32;

const ROW_ALIGN: u32 = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;

/// One framed region: where it sits in the staging buffer and in the atlas.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Placement {
    /// Byte offset of the frame's top-left texel in the staging buffer.
    pub offset: u64,
    /// Top-left texel of the frame in the atlas.
    pub origin: (u32, u32),
    /// Width and height of the region including its frame.
    pub extent: (u32, u32),
}

/// The staging layout of one upload.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct UploadPlan {
    pub bytes_per_row: u32,
    /// Size of the staging buffer, a multiple of `COPY_BUFFER_ALIGNMENT`.
    pub size: u64,
    pub placements: Vec<Placement>,
}

/// Shelf-packs the framed regions (`x, y, width, height` in the atlas) into a
/// staging image about as wide as it is tall and at most `max_width` texels
/// wide, so one buffer carries every region of a frame.
pub(crate) fn plan(
    regions: &[(u32, u32, u32, u32)],
    texel_bytes: u32,
    max_width: u32,
) -> UploadPlan {
    let framed = |side: u32| side + 2 * FRAME;
    let widest = regions.iter().map(|r| framed(r.2)).max().unwrap_or(1);
    let area: u64 = regions
        .iter()
        .map(|r| u64::from(framed(r.2)) * u64::from(framed(r.3)))
        .sum();
    let square = (area as f64).sqrt().ceil() as u32;
    let width = square.min(max_width).max(widest);
    let bytes_per_row = (width * texel_bytes).next_multiple_of(ROW_ALIGN);
    let row_texels = bytes_per_row / texel_bytes;

    let (mut x, mut y, mut shelf) = (0u32, 0u32, 0u32);
    let mut placements = Vec::with_capacity(regions.len());
    for &(left, top, w, h) in regions {
        let (w, h) = (framed(w), framed(h));
        if x + w > row_texels {
            (x, y, shelf) = (0, y + shelf, 0);
        }
        debug_assert!(left >= FRAME && top >= FRAME, "packer border padding");
        placements.push(Placement {
            offset: u64::from(y) * u64::from(bytes_per_row) + u64::from(x * texel_bytes),
            origin: (left.saturating_sub(FRAME), top.saturating_sub(FRAME)),
            extent: (w, h),
        });
        x += w;
        shelf = shelf.max(h);
    }
    let size = (u64::from(y + shelf) * u64::from(bytes_per_row))
        .next_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT)
        .max(wgpu::COPY_BUFFER_ALIGNMENT);
    UploadPlan {
        bytes_per_row,
        size,
        placements,
    }
}

/// Copies a region's rows inside its frame using `put(offset, row_bytes)`;
/// the surrounding frame remains untouched.
pub(crate) fn write_with(
    plan: &UploadPlan,
    place: &Placement,
    texel_bytes: u32,
    data: &[u8],
    mut put: impl FnMut(usize, &[u8]),
) {
    let row = ((place.extent.0 - 2 * FRAME) * texel_bytes) as usize;
    let rows = (place.extent.1 - 2 * FRAME) as usize;
    if row == 0 || rows == 0 {
        return;
    }
    let stride = plan.bytes_per_row as usize;
    let first = place.offset as usize + FRAME as usize * stride + (FRAME * texel_bytes) as usize;
    for (i, src) in data.chunks_exact(row).take(rows).enumerate() {
        put(first + i * stride, src);
    }
}

/// Copies a region's rows inside its frame; the frame stays zero.
#[cfg(test)]
pub(crate) fn write(
    staging: &mut [u8],
    plan: &UploadPlan,
    place: &Placement,
    texel_bytes: u32,
    data: &[u8],
) {
    write_with(plan, place, texel_bytes, data, |at, src| {
        staging[at..at + src.len()].copy_from_slice(src);
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn staging_rect(p: &Placement, bytes_per_row: u32, texel_bytes: u32) -> (u64, u64, u64, u64) {
        let row = p.offset / u64::from(bytes_per_row);
        let column = (p.offset % u64::from(bytes_per_row)) / u64::from(texel_bytes);
        (column, row, u64::from(p.extent.0), u64::from(p.extent.1))
    }

    fn overlap(a: (u64, u64, u64, u64), b: (u64, u64, u64, u64)) -> bool {
        a.0 < b.0 + b.2 && b.0 < a.0 + a.2 && a.1 < b.1 + b.3 && b.1 < a.1 + a.3
    }

    #[test]
    fn one_glyph_is_staged_with_its_zero_frame() {
        assert_eq!(FRAME, 3);
        let p = plan(&[(6, 6, 24, 30)], 1, 1024);
        assert_eq!(p.bytes_per_row, 256);
        assert_eq!(
            p.placements,
            vec![Placement {
                offset: 0,
                origin: (3, 3),
                extent: (30, 36),
            }]
        );
        assert_eq!(p.size, 36 * 256);
    }

    #[test]
    fn a_frame_of_glyphs_shares_one_compact_buffer() {
        for texel_bytes in [1, 4] {
            let regions: Vec<_> = (0..2000u32)
                .map(|i| {
                    (
                        6 + (i % 100) * 40,
                        6 + (i / 100) * 40,
                        10 + i % 25,
                        12 + i % 23,
                    )
                })
                .collect();
            let p = plan(&regions, texel_bytes, 4096);
            assert_eq!(p.placements.len(), regions.len());
            assert_eq!(p.bytes_per_row % wgpu::COPY_BYTES_PER_ROW_ALIGNMENT, 0);
            assert_eq!(p.size % wgpu::COPY_BUFFER_ALIGNMENT, 0);
            let rects: Vec<_> = p
                .placements
                .iter()
                .map(|place| staging_rect(place, p.bytes_per_row, texel_bytes))
                .collect();
            for (i, (place, r)) in p.placements.iter().zip(&rects).enumerate() {
                let (x, y, w, h) = regions[i];
                assert_eq!(place.origin, (x - FRAME, y - FRAME));
                assert_eq!(place.extent, (w + 2 * FRAME, h + 2 * FRAME));
                assert_eq!(place.offset % u64::from(texel_bytes), 0);
                assert!((r.0 + r.2) * u64::from(texel_bytes) <= u64::from(p.bytes_per_row));
                assert!((r.1 + r.3) * u64::from(p.bytes_per_row) <= p.size);
            }
            for (i, a) in rects.iter().enumerate() {
                for (j, b) in rects.iter().enumerate().skip(i + 1) {
                    assert!(!overlap(*a, *b), "staged regions {i} and {j} overlap");
                }
            }
            let framed: u64 = regions
                .iter()
                .map(|r| u64::from((r.2 + 6) * (r.3 + 6) * texel_bytes))
                .sum();
            assert!(p.size < framed * 2, "{} bytes for {framed} framed", p.size);
        }
    }

    #[test]
    fn a_region_wider_than_the_square_gets_its_own_row() {
        let p = plan(&[(6, 6, 2000, 10), (6, 30, 8, 8)], 4, 4096);
        assert!(p.bytes_per_row >= (2000 + 6) * 4);
        let wide = staging_rect(&p.placements[0], p.bytes_per_row, 4);
        let small = staging_rect(&p.placements[1], p.bytes_per_row, 4);
        assert!(!overlap(wide, small));
    }

    #[test]
    fn rows_land_inside_the_frame_and_the_frame_stays_zero() {
        let p = plan(&[(6, 6, 2, 2)], 4, 1024);
        let mut staging = vec![0u8; p.size as usize];
        let pixels: Vec<u8> = (1..=16).collect();
        write(&mut staging, &p, &p.placements[0], 4, &pixels);
        let stride = p.bytes_per_row as usize;
        for row in 0..8 {
            for column in 0..8 {
                let texel = &staging[row * stride + column * 4..][..4];
                let inside = (3..5).contains(&row) && (3..5).contains(&column);
                if inside {
                    let first = ((row - 3) * 2 + (column - 3)) * 4 + 1;
                    assert_eq!(
                        texel,
                        &[
                            first as u8,
                            first as u8 + 1,
                            first as u8 + 2,
                            first as u8 + 3
                        ]
                    );
                } else {
                    assert_eq!(texel, &[0; 4], "frame texel {row},{column}");
                }
            }
        }
        let empty = plan(&[(6, 6, 0, 0)], 1, 1024);
        let mut staging = vec![0u8; empty.size as usize];
        write(&mut staging, &empty, &empty.placements[0], 1, &[]);
        assert!(staging.iter().all(|&b| b == 0));
    }
}
