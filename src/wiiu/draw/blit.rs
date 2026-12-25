//! Copies that change the size, the format, the number of samples or depth to color.
use super::{Front, worker::*};
use wgpu as w;

/// Everything that needs another pipeline.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct Key {
    pub from: w::TextureFormat,
    pub to: w::TextureFormat,
    pub samples: u32,
    pub target_samples: u32,
    /// So many texels in each direction become one with their average.
    pub average: u32,
    /// Full alpha. A screen shows only the colors, whatever a title leaves in the alpha of
    /// its picture, but an application may blend the texture with something behind it.
    pub opaque: bool,
}

/// What the shader reads: "f32", "u32", "i32" or "depth".
fn class(format: w::TextureFormat) -> Option<&'static str> {
    match format
        .sample_type(Some(w::TextureAspect::DepthOnly), None)
        .or(format.sample_type(None, None))
    {
        _ if format.is_depth_stencil_format() => Some("depth"),
        Some(w::TextureSampleType::Float { .. }) => Some("f32"),
        Some(w::TextureSampleType::Uint) => Some("u32"),
        Some(w::TextureSampleType::Sint) => Some("i32"),
        _ => None,
    }
}

pub(super) fn possible(from: w::TextureFormat, to: w::TextureFormat) -> bool {
    match (class(from), class(to)) {
        (Some("depth" | "f32"), Some("depth" | "f32")) => true,
        (from, to) => from.is_some() && from == to,
    }
}

fn shader(key: Key) -> String {
    let source = class(key.from).unwrap_or("f32");
    let target = class(key.to).unwrap_or("f32");
    let multisampled = if key.samples > 1 { "multisampled_" } else { "" };
    let (texture, wide) = if source == "depth" {
        (
            format!("texture_depth_{multisampled}2d"),
            "vec4<f32>(v, 0., 0., 1.)",
        )
    } else {
        (format!("texture_{multisampled}2d<{source}>"), "v")
    };
    // Integers and depth have no average.
    let value = if key.samples * key.average > 1 && source == "f32" {
        let (n, layers) = (key.average, key.samples);
        let texels: Vec<_> = (0..n * n * layers)
            .map(|i| {
                let (x, y) = (i / layers % n, i / layers / n);
                format!(
                    "textureLoad(t, p / {n} * {n} + vec2({x}, {y}), {})",
                    i % layers
                )
            })
            .collect();
        format!("({}) / {}.", texels.join(" + "), texels.len())
    } else {
        "textureLoad(t, p, 0)".into()
    };
    let (result, value_of) = match target {
        "depth" => ("@builtin(frag_depth) f32", "c.x".to_owned()),
        kind => match kind {
            "u32" => ("@location(0) vec4<u32>", "c".into()),
            "i32" => ("@location(0) vec4<i32>", "c".into()),
            _ if key.opaque => ("@location(0) vec4<f32>", "vec4<f32>(c.rgb, 1.)".into()),
            _ => ("@location(0) vec4<f32>", "c".into()),
        },
    };
    format!(
        "@group(0) @binding(0) var t: {texture};
struct V {{ @builtin(position) at: vec4<f32>, @location(0) uv: vec2<f32> }}
@vertex fn vertex(@builtin(vertex_index) i: u32) -> V {{
    let uv = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return V(vec4<f32>(uv.x * 2. - 1., 1. - uv.y * 2., 0., 1.), uv);
}}
@fragment fn fragment(in: V) -> {result} {{
    let size = vec2<f32>(textureDimensions(t));
    let p = vec2<i32>(clamp(in.uv * size, vec2<f32>(), size - 1.));
    let v = {value};
    let c = {wide};
    return {value_of};
}}
"
    )
}

fn group_layout(device: &w::Device, key: Key) -> w::BindGroupLayout {
    let sample_type = match class(key.from) {
        Some("depth") => w::TextureSampleType::Depth,
        Some("u32") => w::TextureSampleType::Uint,
        Some("i32") => w::TextureSampleType::Sint,
        _ => w::TextureSampleType::Float { filterable: false },
    };
    device.create_bind_group_layout(&w::BindGroupLayoutDescriptor {
        label: Some("Wii U copy"),
        entries: &[w::BindGroupLayoutEntry {
            binding: 0,
            visibility: w::ShaderStages::FRAGMENT,
            ty: w::BindingType::Texture {
                sample_type,
                view_dimension: w::TextureViewDimension::D2,
                multisampled: key.samples > 1,
            },
            count: None,
        }],
    })
}

fn pipeline(device: &w::Device, key: Key, layout: &w::BindGroupLayout) -> w::RenderPipeline {
    let module = device.create_shader_module(w::ShaderModuleDescriptor {
        label: Some("Wii U copy"),
        source: w::ShaderSource::Wgsl(shader(key).into()),
    });
    let depth = key.to.is_depth_stencil_format();
    let layout = device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
        label: Some("Wii U copy"),
        bind_group_layouts: &[Some(layout)],
        immediate_size: 0,
    });
    let target = [Some(w::ColorTargetState {
        format: key.to,
        blend: None,
        write_mask: w::ColorWrites::ALL,
    })];
    device.create_render_pipeline(&w::RenderPipelineDescriptor {
        label: Some("Wii U copy"),
        layout: Some(&layout),
        vertex: w::VertexState {
            module: &module,
            entry_point: Some("vertex"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        primitive: Default::default(),
        depth_stencil: depth.then(|| w::DepthStencilState {
            format: key.to,
            depth_write_enabled: Some(true),
            depth_compare: Some(w::CompareFunction::Always),
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: w::MultisampleState {
            count: key.target_samples,
            ..Default::default()
        },
        fragment: Some(w::FragmentState {
            module: &module,
            entry_point: Some("fragment"),
            compilation_options: Default::default(),
            targets: if depth { &[] } else { &target },
        }),
        multiview_mask: None,
        cache: None,
    })
}

/// The pipeline for a copy, which another thread builds.
pub(super) fn prepare(front: &mut Front, key: Key) -> &(w::BindGroupLayout, Pipe) {
    let Front {
        blits,
        device,
        shaders,
        ..
    } = front;
    blits.entry(key).or_insert_with(|| {
        let layout = group_layout(device, key);
        let build = {
            let (device, layout) = (device.clone(), layout.clone());
            move || pipeline(&device, key, &layout)
        };
        (layout, shaders.build_copy(key, build))
    })
}

/// Draws a level over another one. `size` is that of the whole source in texels of the
/// target, only `area` from the origin is written. The values stay as they are stored.
pub(super) fn blit(front: &mut Front, from: &Spot, to: &Spot, size: [f32; 2], area: [u32; 2]) {
    convert(front, from, to, [false; 2], 1, size, area);
}

/// The same with sRGB views of the source or the target, or with the average of
/// `average` texels in each direction.
pub(super) fn convert(
    front: &mut Front,
    from: &Spot,
    to: &Spot,
    srgb: [bool; 2],
    average: u32,
    size: [f32; 2],
    area: [u32; 2],
) {
    copy(front, from, to, srgb, (average, false), size, area);
}

/// The picture of a screen, which has no transparent places.
pub(super) fn picture(front: &mut Front, from: &Spot, to: &Spot, srgb: [bool; 2], size: [u32; 2]) {
    let all = size.map(|v| v as f32);
    copy(front, from, to, srgb, (1, true), all, size);
}

fn copy(
    front: &mut Front,
    from: &Spot,
    to: &Spot,
    srgb: [bool; 2],
    (average, opaque): (u32, bool),
    size: [f32; 2],
    area: [u32; 2],
) {
    let format = |spot: &Spot, reading: bool| match spot.texture.format().remove_srgb_suffix() {
        format if srgb[usize::from(!reading)] => format.add_srgb_suffix(),
        format => format,
    };
    let key = Key {
        from: format(from, true),
        to: format(to, false),
        samples: from.texture.sample_count(),
        target_samples: to.texture.sample_count(),
        average,
        opaque,
    };
    let (layout, pipeline) = prepare(front, key).clone();
    let view = |spot: &Spot, reading: bool| {
        let format = format(spot, reading);
        let depth = format.is_depth_stencil_format();
        spot.texture.create_view(&w::TextureViewDescriptor {
            format: (!depth).then_some(format),
            dimension: Some(w::TextureViewDimension::D2),
            aspect: if depth && reading {
                w::TextureAspect::DepthOnly
            } else {
                w::TextureAspect::All
            },
            base_mip_level: spot.mip,
            mip_level_count: Some(1),
            base_array_layer: spot.slice,
            array_layer_count: Some(1),
            ..Default::default()
        })
    };
    let group = front.device.create_bind_group(&w::BindGroupDescriptor {
        label: None,
        layout: &layout,
        entries: &[w::BindGroupEntry {
            binding: 0,
            resource: w::BindingResource::TextureView(&view(from, true)),
        }],
    });
    let target = view(to, false);
    let format = to.texture.format();
    let (colors, depth) = if format.is_depth_stencil_format() {
        let depth = DepthAttachment {
            view: target,
            clear: None,
            clear_stencil: None,
            stencil: format.has_stencil_aspect(),
            read_only: false,
        };
        (vec![], Some(depth))
    } else {
        let color = Attachment {
            view: target,
            depth_slice: None,
            resolve: None,
            clear: None,
        };
        (vec![Some(color)], None)
    };
    let at = front.batch.draws.len();
    let place = front.batch.pipelines.len() as u32;
    front.batch.pipelines.push(pipeline);
    let set = front.batch.groups.len() as u32;
    front.batch.groups.push(group);
    front.batch.draws.push(Draw {
        query: NONE,
        pipeline: place,
        groups: [set, NONE, NONE],
        uniform: None,
        vertices: 0..0,
        indices: None,
        count: 3,
        instances: 0..1,
        viewport: [0., 0., size[0], size[1], 0., 1.],
        scissor: [0, 0, area[0], area[1]],
        blend: [0.; 4],
        stencil: 0,
        optional: false,
    });
    front.batch.commands.push(Command::Pass(Pass {
        colors,
        depth,
        draws: at..at + 1,
    }));
}
