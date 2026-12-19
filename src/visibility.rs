//! Opaque GX batches can reduce to one visible primitive per scaled
//! sample. The hardware depth test breaks ties in FIFO order. Shading
//! the winner retains the integer TEV and fog semantics of the EFB.
use wgpu::*;

pub(super) struct Visibility {
    draw: RenderPipeline,
    resolve: ComputePipeline,
    geometry: BindGroup,
    shading: BindGroup,
    ids: TextureView,
    depth: TextureView,
}
impl Visibility {
    pub fn new(device: &Device, scene: &Buffer, bin: &Buffer, fb: &Buffer, k: u32) -> Self {
        let module = device.create_shader_module(include_wgsl!("raster.wgsl"));
        let constants = [("scale", k as f64)];
        let options = || PipelineCompilationOptions {
            constants: &constants,
            ..Default::default()
        };
        let draw = device.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("GX opaque depth and primitive ID"),
            layout: None,
            vertex: VertexState {
                module: &module,
                entry_point: Some("project"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(FragmentState {
                module: &module,
                entry_point: Some("visible"),
                targets: &[Some(ColorTargetState {
                    format: TextureFormat::R32Uint,
                    blend: None,
                    write_mask: ColorWrites::ALL,
                })],
                compilation_options: options(),
            }),
            primitive: Default::default(),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
            depth_stencil: Some(DepthStencilState {
                format: TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(CompareFunction::LessEqual),
                stencil: Default::default(),
                bias: Default::default(),
            }),
        });
        let resolve = device.create_compute_pipeline(&ComputePipelineDescriptor {
            label: Some("GX visible sample combiner"),
            layout: None,
            module: &module,
            entry_point: Some("resolve"),
            compilation_options: options(),
            cache: None,
        });
        let view = |format, usage| {
            device
                .create_texture(&TextureDescriptor {
                    label: Some("Scaled GX visibility"),
                    size: Extent3d {
                        width: 640 * k,
                        height: 528 * k,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: TextureDimension::D2,
                    format,
                    usage: TextureUsages::RENDER_ATTACHMENT | usage,
                    view_formats: &[],
                })
                .create_view(&Default::default())
        };
        let depth = view(TextureFormat::Depth32Float, TextureUsages::empty());
        let ids = view(TextureFormat::R32Uint, TextureUsages::TEXTURE_BINDING);
        let bindings = [
            BindGroupEntry {
                binding: 0,
                resource: scene.as_entire_binding(),
            },
            BindGroupEntry {
                binding: 1,
                resource: bin.as_entire_binding(),
            },
            BindGroupEntry {
                binding: 2,
                resource: fb.as_entire_binding(),
            },
            BindGroupEntry {
                binding: 3,
                resource: BindingResource::TextureView(&ids),
            },
        ];
        let geometry = device.create_bind_group(&BindGroupDescriptor {
            label: None,
            layout: &draw.get_bind_group_layout(0),
            entries: &bindings[..2],
        });
        let shading = device.create_bind_group(&BindGroupDescriptor {
            label: None,
            layout: &resolve.get_bind_group_layout(0),
            entries: &bindings,
        });
        Self {
            draw,
            resolve,
            geometry,
            shading,
            ids,
            depth,
        }
    }
    pub fn encode(&self, encoder: &mut CommandEncoder, k: u32, count: u32) {
        {
            let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                label: Some("GX opaque geometry"),
                color_attachments: &[Some(RenderPassColorAttachment {
                    view: &self.ids,
                    depth_slice: None,
                    resolve_target: None,
                    ops: Operations {
                        load: LoadOp::Clear(Color::TRANSPARENT),
                        store: StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                    view: &self.depth,
                    depth_ops: Some(Operations {
                        load: LoadOp::Clear(1.),
                        store: StoreOp::Discard,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            pass.set_pipeline(&self.draw);
            pass.set_bind_group(0, &self.geometry, &[]);
            pass.draw(0..count * 3, 0..1);
        }
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&self.resolve);
        pass.set_bind_group(0, &self.shading, &[]);
        pass.dispatch_workgroups(80 * k, 66 * k, 1);
    }
}
