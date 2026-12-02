use crate::atlas_upload;
use rect_packer::{Packer, Rect};

#[derive(Debug)]
struct ImageData {
    rect: Rect,
    data: Vec<u8>,
}

pub enum AtlasContent {
    Mask,
    Color,
}

impl AtlasContent {
    fn texel_bytes(&self) -> u32 {
        match self {
            AtlasContent::Mask => 1,
            AtlasContent::Color => 4,
        }
    }
}

pub struct Atlas {
    pub(crate) max_seen: u32,
    width: u32,
    height: u32,
    packer: Packer,
    new_data: Vec<ImageData>,
    pub atlas_texture: wgpu::Texture,
    area_used: i32,
    content: AtlasContent,
}

impl Atlas {
    pub const RECT_PADDING: i32 = 6;

    fn get_packer_config(width: u32, height: u32) -> rect_packer::Config {
        rect_packer::Config {
            width: width as i32,
            height: height as i32,

            border_padding: Atlas::RECT_PADDING,
            rectangle_padding: Atlas::RECT_PADDING,
        }
    }

    pub fn get_texture_desc(width: u32, height: u32) -> wgpu::TextureDescriptor<'static> {
        let texture_size = wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };

        wgpu::TextureDescriptor {
            size: texture_size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R8Unorm,
            usage: wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::COPY_DST
                | wgpu::TextureUsages::TEXTURE_BINDING,
            label: Some("atlas_texture"),
            view_formats: &[wgpu::TextureFormat::R8Unorm],
        }
    }

    pub fn new(device: &wgpu::Device, content: AtlasContent, width: u32, height: u32) -> Self {
        let atlas_texture = Self::get_atlas_texture(device, &content, width, height);

        Self {
            max_seen: 0,
            width,
            height,
            packer: Packer::new(Atlas::get_packer_config(width, height)),
            new_data: vec![],
            atlas_texture,
            area_used: 0,
            content,
        }
    }

    pub fn resize(&mut self, device: &wgpu::Device, width: u32, height: u32) {
        self.width = width;
        self.height = height;
        self.atlas_texture = Self::get_atlas_texture(device, &self.content, width, height);
        self.clear();
    }

    fn get_atlas_texture(
        device: &wgpu::Device,
        content: &AtlasContent,
        width: u32,
        height: u32,
    ) -> wgpu::Texture {
        let texture_size = wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };
        let format = match content {
            AtlasContent::Mask => wgpu::TextureFormat::R8Unorm,
            AtlasContent::Color => wgpu::TextureFormat::Rgba8Unorm,
        };
        let desc = wgpu::TextureDescriptor {
            size: texture_size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::COPY_DST
                | wgpu::TextureUsages::TEXTURE_BINDING,
            label: Some("atlas_texture"),
            view_formats: &[format],
        };
        device.create_texture(&desc)
    }

    pub fn add_region(&mut self, data: &[u8], width: u32, height: u32) -> Option<Rect> {
        let max_seen = width.max(height);
        if max_seen > self.max_seen {
            self.max_seen = max_seen;
        }
        if let Some(rect) = self.packer.pack(width as i32, height as i32, false) {
            self.new_data.push(ImageData {
                rect,
                data: data.into(),
            });
            self.area_used +=
                (rect.width + Atlas::RECT_PADDING) * (rect.height + Atlas::RECT_PADDING);

            Some(rect)
        } else {
            None
        }
    }

    /// Records pending texture uploads.
    ///
    /// All regions added since the last frame share one staging buffer, each
    /// inside a zero frame (see [`crate::atlas_upload`]), so neither a clear
    /// nor a frame full of new glyphs costs a buffer per region or a
    /// full-texture upload.
    pub fn update(&mut self, device: &wgpu::Device, encoder: &mut wgpu::CommandEncoder) {
        if self.new_data.is_empty() {
            return;
        }
        let texel_bytes = self.content.texel_bytes();
        let regions: Vec<_> = self
            .new_data
            .iter()
            .map(|d| {
                let r = d.rect;
                (r.x as u32, r.y as u32, r.width as u32, r.height as u32)
            })
            .collect();
        let plan = atlas_upload::plan(&regions, texel_bytes, self.width);
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("atlas staging buffer"),
            size: plan.size,
            usage: wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: true,
        });
        {
            let mut staging = buffer.slice(..).get_mapped_range_mut();
            let mut view = staging.slice(..);
            for (data, place) in self.new_data.iter().zip(&plan.placements) {
                atlas_upload::write_with(&plan, place, texel_bytes, &data.data, |at, src| {
                    view.slice(at..at + src.len()).copy_from_slice(src);
                });
            }
        }
        buffer.unmap();
        for place in &plan.placements {
            encoder.copy_buffer_to_texture(
                wgpu::TexelCopyBufferInfo {
                    buffer: &buffer,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: place.offset,
                        bytes_per_row: Some(plan.bytes_per_row),
                        rows_per_image: None,
                    },
                },
                wgpu::TexelCopyTextureInfo {
                    texture: &self.atlas_texture,
                    mip_level: 0,
                    aspect: wgpu::TextureAspect::All,
                    origin: wgpu::Origin3d {
                        x: place.origin.0,
                        y: place.origin.1,
                        z: 0,
                    },
                },
                wgpu::Extent3d {
                    width: place.extent.0,
                    height: place.extent.1,
                    depth_or_array_layers: 1,
                },
            );
        }

        self.new_data.clear();
    }

    pub fn create_view(&self) -> wgpu::TextureView {
        self.atlas_texture
            .create_view(&wgpu::TextureViewDescriptor::default())
    }

    pub fn usage(&self) -> f32 {
        (self.area_used as f32) / ((self.width * self.height) as f32)
    }

    pub fn clear(&mut self) {
        self.packer = Packer::new(Atlas::get_packer_config(self.width, self.height));
        self.area_used = 0;
        self.new_data.clear();
    }
}
