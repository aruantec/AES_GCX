//! Puts the pictures of the TV and the GamePad together, for hosts with one window.
//!
//! Nothing here belongs to the console. The host decides which pictures it wants and where
//! each one goes, and what it decides does not reach the title or a saved state.

/// Place of a picture: x, y, width and height.
pub type Place = [u32; 4];

/// A picture in memory with 0x00RRGGBB for each pixel, its width and height, its place and
/// how much of it covers what is below, 0 to 1.
pub type Pixels<'a> = (&'a [u32], usize, usize, Place, f32);

/// The pictures in memory as one, later ones over earlier ones. Each pixel is the mean of
/// the area that it covers.
pub fn compose(size: [u32; 2], pictures: &[Pixels]) -> Vec<u32> {
    let [width, height] = size.map(|v| v as usize);
    let mut out = vec![0; width * height];
    for &(pixels, w, h, place, opacity) in pictures {
        let [x0, y0, pw, ph] = place.map(|v| v as usize);
        if w * h == 0 || pixels.len() != w * h || x0 + pw > width || y0 + ph > height {
            continue;
        }
        let share = (opacity.clamp(0., 1.) * 256.) as u32;
        // The pixels from `at` to the next place, at least one.
        let part = |at: usize, places: usize, all: usize| {
            let start = at * all / places;
            start..((at + 1) * all / places).max(start + 1)
        };
        let columns: Vec<_> = (0..pw).map(|x| part(x, pw, w)).collect();
        for y in 0..ph {
            let rows = part(y, ph, h);
            let line = &mut out[(y0 + y) * width + x0..][..pw];
            for (to, columns) in line.iter_mut().zip(&columns) {
                let mut sum = [0; 3];
                for row in rows.clone() {
                    for p in &pixels[row * w..][columns.clone()] {
                        for (i, sum) in sum.iter_mut().enumerate() {
                            *sum += p >> (8 * i) & 255;
                        }
                    }
                }
                let count = (rows.len() * columns.len()) as u32;
                let old = *to;
                *to = (0..3).fold(0, |all, i| {
                    let (new, old) = (sum[i] / count, old >> (8 * i) & 255);
                    all | (new * share + old * (256 - share)) >> 8 << (8 * i)
                });
            }
        }
    }
    out
}

/// The same on the device of the host.
#[cfg(feature = "host-gpu")]
pub struct Composer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::RenderPipeline,
    sampler: wgpu::Sampler,
    target: Option<wgpu::Texture>,
}

#[cfg(feature = "host-gpu")]
const PROGRAM: &str = r"
@group(0) @binding(0) var picture: texture_2d<f32>;
@group(0) @binding(1) var smoothly: sampler;
struct Corner {
    @builtin(position) position: vec4<f32>,
    @location(0) place: vec2<f32>,
}
@vertex fn vertex(@builtin(vertex_index) i: u32) -> Corner {
    let p = vec2<f32>(f32(i & 1u), f32(i >> 1u));
    return Corner(vec4<f32>(p.x * 2.0 - 1.0, 1.0 - p.y * 2.0, 0.0, 1.0), p);
}
@fragment fn fragment(corner: Corner) -> @location(0) vec4<f32> {
    // The mean of the area of a pixel. Each sample already has two texels in a row.
    let area = vec2<f32>(dpdx(corner.place.x), dpdy(corner.place.y));
    let texels = abs(area) * vec2<f32>(textureDimensions(picture));
    let n = vec2<i32>(clamp(ceil(texels / 2.0 - 0.01), vec2<f32>(1.0), vec2<f32>(4.0)));
    var sum = vec3<f32>();
    for (var y = 0; y < n.y; y++) {
        for (var x = 0; x < n.x; x++) {
            let step = (vec2<f32>(vec2<i32>(x, y)) + 0.5) / vec2<f32>(n) - 0.5;
            sum += textureSampleLevel(picture, smoothly, corner.place + area * step, 0.0).rgb;
        }
    }
    return vec4<f32>(sum / f32(n.x * n.y), 1.0);
}
";

#[cfg(feature = "host-gpu")]
impl Composer {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Wii U screens"),
            source: wgpu::ShaderSource::Wgsl(PROGRAM.into()),
        });
        let mix = wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::Constant,
            dst_factor: wgpu::BlendFactor::OneMinusConstant,
            operation: wgpu::BlendOperation::Add,
        };
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Wii U screens"),
            layout: None,
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vertex"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleStrip,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fragment"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    blend: Some(wgpu::BlendState {
                        color: mix,
                        alpha: mix,
                    }),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        Self {
            device: device.clone(),
            queue: queue.clone(),
            pipeline,
            sampler,
            target: None,
        }
    }
    /// The pictures as one Rgba8Unorm texture, which the next call changes.
    pub fn compose(
        &mut self,
        [width, height]: [u32; 2],
        pictures: &[(&wgpu::Texture, Place, f32)],
    ) -> Option<&wgpu::Texture> {
        let most = self.device.limits().max_texture_dimension_2d;
        if width == 0 || height == 0 || width.max(height) > most {
            return None;
        }
        let fits = |t: &wgpu::Texture| t.width() == width && t.height() == height;
        if !self.target.as_ref().is_some_and(fits) {
            self.target = Some(self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("Wii U screens"),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            }));
        }
        let target = self.target.as_ref()?;
        let mut encoder = self.device.create_command_encoder(&Default::default());
        {
            let view = target.create_view(&Default::default());
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Wii U screens"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
            pass.set_pipeline(&self.pipeline);
            for (picture, [x, y, w, h], opacity) in pictures {
                if *w == 0 || *h == 0 || x + w > width || y + h > height {
                    continue;
                }
                let group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &self.pipeline.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::TextureView(
                                &picture.create_view(&Default::default()),
                            ),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::Sampler(&self.sampler),
                        },
                    ],
                });
                let share = f64::from(opacity.clamp(0., 1.));
                pass.set_blend_constant(wgpu::Color {
                    r: share,
                    g: share,
                    b: share,
                    a: 1.,
                });
                pass.set_viewport(*x as f32, *y as f32, *w as f32, *h as f32, 0., 1.);
                pass.set_bind_group(0, &group, &[]);
                pass.draw(0..4, 0..1);
            }
        }
        self.queue.submit([encoder.finish()]);
        self.target.as_ref()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pictures_keep_their_places() {
        // Four colors, enlarged on the left and as their mean in one pixel on the right.
        let picture = [0xff0000, 0x00ff00, 0x0000ff, 0x000000];
        let out = compose(
            [5, 4],
            &[
                (&picture, 2, 2, [0, 0, 4, 4], 1.),
                (&picture, 2, 2, [4, 3, 1, 1], 1.),
            ],
        );
        assert_eq!(out[..5], [0xff0000, 0xff0000, 0xff00, 0xff00, 0]);
        assert_eq!(out[15..], [0xff, 0xff, 0, 0, 0x3f3f3f]);
        // Half of the upper picture, and nothing of one outside.
        let out = compose(
            [1, 1],
            &[
                (&[0xc80000], 1, 1, [0, 0, 1, 1], 1.),
                (&[0x0000c8], 1, 1, [0, 0, 1, 1], 0.5),
                (&[0xffffff], 1, 1, [1, 0, 1, 1], 1.),
            ],
        );
        assert_eq!(out, [0x640064]);
    }
}
