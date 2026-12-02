use crate::atlas::{Atlas, AtlasContent};
use linebender_resource_handle::Blob;
use rect_packer::Rect;
use std::collections::HashMap;

#[derive(Copy, Clone, Debug)]
pub struct AtlasInfo {
    pub rect: Option<Rect>,
    pub left: i32,
    pub top: i32,
    pub colored: bool,
}

pub enum PixelFormat {
    //TODO: add Rgb(currently we assume Rgba everywhere)
    Rgba,
}

pub struct Image {
    pub width: u32,
    pub height: u32,
    pub data: Blob<u8>,
    pub pixel_format: PixelFormat,
}

/// Rasterized glyph image data (replaces cosmic_text::SwashImage).
pub struct GlyphImage {
    pub data: Blob<u8>,
    pub width: u32,
    pub height: u32,
    pub left: i32,
    pub top: i32,
    /// true = color glyph (goes in color atlas), false = mask glyph (goes in mask atlas)
    pub colored: bool,
}

pub struct GlyphCache {
    pub size: u32,
    pub mask_atlas: Atlas,
    pub color_atlas: Atlas,
    #[allow(clippy::type_complexity)]
    glyph_infos: HashMap<
        (
            u64,      // font blob id
            u16,      // glyph id
            u32,      // font size
            (u8, u8), // subpixel bins (x, y)
            u32,      // synthesis bits (embolden flag + skew)
        ),
        AtlasInfo,
    >,
    svg_infos: HashMap<Vec<u8>, HashMap<(u32, u32), AtlasInfo>>,
    img_infos: HashMap<Vec<u8>, AtlasInfo>,
    frames_since_clear: u32,
}

impl GlyphCache {
    pub fn new(device: &wgpu::Device) -> Self {
        let size = 1024;
        Self {
            size,
            mask_atlas: Atlas::new(device, AtlasContent::Mask, size, size),
            color_atlas: Atlas::new(device, AtlasContent::Color, size, size),
            glyph_infos: HashMap::new(),
            img_infos: HashMap::new(),
            svg_infos: HashMap::new(),
            frames_since_clear: 0,
        }
    }

    pub fn get_image_mask(&mut self, hash: &[u8], image_fn: impl FnOnce() -> Image) -> AtlasInfo {
        if let Some(info) = self.img_infos.get(hash) {
            return *info;
        }

        let image = image_fn();
        let rect = self
            .color_atlas
            .add_region(image.data.data(), image.width, image.height);
        let info = AtlasInfo {
            rect,
            left: 0,
            top: 0,
            colored: true,
        };
        self.img_infos.insert(hash.to_vec(), info);

        info
    }

    pub fn get_svg_mask(
        &mut self,
        hash: &[u8],
        width: u32,
        height: u32,
        image: impl FnOnce() -> Vec<u8>,
    ) -> AtlasInfo {
        if !self.svg_infos.contains_key(hash) {
            self.svg_infos.insert(hash.to_vec(), HashMap::new());
        }

        {
            let svg_infos = self.svg_infos.get(hash).unwrap();
            if let Some(info) = svg_infos.get(&(width, height)) {
                return *info;
            }
        }

        let data = image();
        let rect = self.color_atlas.add_region(&data, width, height);
        let info = AtlasInfo {
            rect,
            left: 0,
            top: 0,
            colored: true,
        };

        let svg_infos = self.svg_infos.get_mut(hash).unwrap();
        svg_infos.insert((width, height), info);

        info
    }

    /// Look up or rasterize a glyph.
    ///
    /// `synthesis` is an opaque discriminator that differentiates glyphs
    /// rendered with different synthesis settings (e.g. faux bold or italic).
    /// Callers should encode embolden state and skew angle into this value.
    pub fn get_glyph_mask(
        &mut self,
        font_id: u64,
        glyph_id: u16,
        size: u32,
        subpx: (u8, u8),
        synthesis: u32,
        image: impl FnOnce() -> GlyphImage,
    ) -> AtlasInfo {
        let key = (font_id, glyph_id, size, subpx, synthesis);
        if let Some(rect) = self.glyph_infos.get(&key) {
            return *rect;
        }

        let image = image();
        let rect = if image.colored {
            self.color_atlas
                .add_region(image.data.data(), image.width, image.height)
        } else {
            self.mask_atlas
                .add_region(image.data.data(), image.width, image.height)
        };
        let info = AtlasInfo {
            rect,
            left: image.left,
            top: image.top,
            colored: image.colored,
        };
        self.glyph_infos.insert(key, info);
        info
    }

    pub fn update(&mut self, device: &wgpu::Device, encoder: &mut wgpu::CommandEncoder) {
        self.mask_atlas.update(device, encoder);
        self.color_atlas.update(device, encoder);
    }

    pub fn check_usage(&mut self, device: &wgpu::Device) -> bool {
        let needed = (self.mask_atlas.max_seen as f32 * 2.0)
            .max(self.color_atlas.max_seen as f32 * 2.0) as u32;
        let full = self.mask_atlas.exhausted()
            || self.color_atlas.exhausted()
            || self.mask_atlas.usage() > 0.7
            || self.color_atlas.usage() > 0.7;
        let limit = device.limits().max_texture_dimension_2d.min(MAX_ATLAS_SIZE);
        match plan_atlas(self.size, needed, full, self.frames_since_clear, limit) {
            AtlasPlan::Keep => {
                self.frames_since_clear = self.frames_since_clear.saturating_add(1);
                false
            }
            AtlasPlan::Clear => {
                self.clear();
                false
            }
            AtlasPlan::Grow(size) => {
                self.size = size;
                self.mask_atlas.resize(device, size, size);
                self.color_atlas.resize(device, size, size);
                self.clear();
                true
            }
        }
    }

    pub fn clear(&mut self) {
        self.mask_atlas.clear();
        self.color_atlas.clear();
        self.glyph_infos.clear();
        self.svg_infos.clear();
        self.img_infos.clear();
        self.frames_since_clear = 0;
    }
}

/// Largest atlas edge reached by growth for one frame's glyphs.
pub(crate) const MAX_ATLAS_SIZE: u32 = 4096;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AtlasPlan {
    Keep,
    Clear,
    Grow(u32),
}

/// Clearing a full atlas evicts glyphs that scrolled away, so scrolling keeps
/// a bounded footprint. When the only frame drawn since the last clear already
/// filled the atlas, clearing again would re-rasterize and re-upload every
/// visible glyph every frame, so the atlas doubles up to `limit`.
pub(crate) fn plan_atlas(
    size: u32,
    needed: u32,
    full: bool,
    frames_since_clear: u32,
    limit: u32,
) -> AtlasPlan {
    if needed > size && size < limit {
        AtlasPlan::Grow(needed.min(limit))
    } else if !full {
        AtlasPlan::Keep
    } else if frames_since_clear == 0 && size < limit {
        AtlasPlan::Grow(size.saturating_mul(2).min(limit))
    } else {
        AtlasPlan::Clear
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const LIMIT: u32 = MAX_ATLAS_SIZE;

    #[test]
    fn keeps_an_atlas_with_room() {
        assert_eq!(plan_atlas(1024, 64, false, 0, LIMIT), AtlasPlan::Keep);
        assert_eq!(plan_atlas(1024, 64, false, 900, LIMIT), AtlasPlan::Keep);
    }

    #[test]
    fn clears_an_atlas_that_filled_over_several_frames() {
        assert_eq!(plan_atlas(1024, 64, true, 1, LIMIT), AtlasPlan::Clear);
        assert_eq!(plan_atlas(1024, 64, true, 10_000, LIMIT), AtlasPlan::Clear);
    }

    #[test]
    fn grows_when_one_frame_fills_the_atlas() {
        assert_eq!(plan_atlas(1024, 64, true, 0, LIMIT), AtlasPlan::Grow(2048));
        assert_eq!(plan_atlas(2048, 64, true, 0, LIMIT), AtlasPlan::Grow(4096));
    }

    #[test]
    fn growth_stops_at_the_ceiling() {
        assert_eq!(plan_atlas(LIMIT, 64, true, 0, LIMIT), AtlasPlan::Clear);
        assert_eq!(plan_atlas(3000, 64, true, 0, LIMIT), AtlasPlan::Grow(LIMIT));
        assert_eq!(plan_atlas(2048, 64, true, 0, 2048), AtlasPlan::Clear);
    }

    #[test]
    fn an_oversized_glyph_resizes_the_atlas_within_limit() {
        assert_eq!(
            plan_atlas(1024, 1500, false, 7, LIMIT),
            AtlasPlan::Grow(1500)
        );
        assert_eq!(
            plan_atlas(1024, 8000, false, 7, LIMIT),
            AtlasPlan::Grow(LIMIT)
        );
        assert_eq!(plan_atlas(LIMIT, 8000, false, 7, LIMIT), AtlasPlan::Keep);
    }

    #[test]
    fn empty_raster_has_no_pixels_to_place() {
        assert!(!Atlas::holds_pixels(0, 0));
        assert!(!Atlas::holds_pixels(0, 12));
        assert!(!Atlas::holds_pixels(9, 0));
        assert!(Atlas::holds_pixels(1, 1));
    }
}
