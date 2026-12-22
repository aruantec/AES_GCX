// Render pass over the scene of raster.wgsl for the enhanced picture. Fixed
// function depth and blending follow the PE state of each run of triangles.
struct Varying {
    @builtin(position) clip:vec4f,
    @location(0) @interpolate(linear) weights:vec3f,
    @location(1) @interpolate(flat) tri:u32,
    @location(2) @interpolate(flat) alphaPass:u32,
}
// Color target before the current run, for draws the blend unit cannot do.
@group(0) @binding(3) var previous:texture_2d<f32>;
// Enlarged EFB copies, see detail.rs.
@group(0) @binding(4) var<storage,read> details:array<u32>;

// Only draws which sample such a copy pay for the second buffer.
override ENLARGED:bool=false;
fn enlarged()->bool {return ENLARGED;}
fn word(i:u32)->u32 {
    if(ENLARGED && (i&0x20000000u)!=0u){return details[i&0x1fffffffu];}
    return scene[i];
}

@vertex
fn project(@builtin(vertex_index) vertex:u32,@builtin(instance_index) instance:u32)->Varying {
    let t=bins[bins[5280u]+vertex/3u];
    let corner=vertex%3u;
    let v=t+7u*corner;
    let rest=vec2f(vec2i(vec2u(scene[v],scene[v+1u]))>>vec2u(16u))/2048.;
    let xy=(vec2f(point(v))+rest)/vec2f(5120.,-4224.)+vec2f(-1.,1.);
    // W stays one. Depth and the weights are linear on the screen.
    let z=bitcast<f32>(scene[v+2u])/16777216.;
    let weights=select(vec3f(0.),vec3f(1.),vec3u(0,1,2)==vec3u(corner));
    return Varying(vec4f(xy,z,1.),weights,t,instance);
}
struct Surface { color:vec4i, z:u32, material:u32 }
fn surface(v:Varying)->Surface {
    density=bins[5285u];
    let t=v.tri;
    let pos=vec2u(v.clip.xy)/density;
    let lo=scene[t+21u];let hi=scene[t+22u];
    if(pos.x<(lo&65535u)||pos.y<(lo>>16u)||pos.x>=(hi&65535u)||pos.y>=(hi>>16u)){discard;}
    let m=scene[t+23u];
    let flags=code(m,5u);
    var z=sampleDepth(t,v.weights);
    let q=v.weights*values(t+3u);
    let uv=firstCoord(t,q);
    //<depth>
    if((flags&0xc00u)!=0u && code(m,7u)!=0u){z=textureDepth(m,uv,t,q,z);}
    //</depth>
    let s=combine(m,flags,uv,vertexColor(t,v.weights),t,q,v.weights,z);
    if(!s.keep){discard;}
    return Surface(s.color,z,m);
}
struct Deep { @location(0) color:vec4f, @builtin(frag_depth) z:f32 }

// The target is BGRA, so a sample reads back as the packed ARGB word.
fn output(v:Varying,s:Surface)->vec4f {
    let mode=scene[s.material+4u];
    var color=s.color;
    // A constant destination alpha replaces the source alpha unless the
    // blender still needs the latter. Then a second pass writes it.
    if((mode&0x1000000u)!=0u && ((mode&1u)==0u || v.alphaPass!=0u)){color.w=i32((mode>>16u)&255u);}
    return vec4f(color)/255.;
}
@fragment
fn paint(v:Varying)->@location(0) vec4f {
    return output(v,surface(v));
}
@fragment
fn paintDepth(v:Varying)->Deep {
    let s=surface(v);
    return Deep(output(v,s),f32(s.z)/16777216.);
}
// Logic operations, reinterpreted EFB formats and other cases which read the
// destination in the shader.
fn composed(v:Varying,s:Surface)->vec4f {
    let c=vec4u(textureLoad(previous,vec2i(v.clip.xy),0)*255.+vec4f(0.5));
    let stored=c.w<<24u|c.x<<16u|c.y<<8u|c.z;
    let flags=scene[s.material+5u];
    let next=store(blend(scene[s.material+4u],s.color,aliased(stored,flags)),stored,flags);
    return vec4f((vec4u(next)>>vec4u(16,8,0,24))&vec4u(255u))/255.;
}
@fragment
fn compose(v:Varying)->@location(0) vec4f {
    return composed(v,surface(v));
}
@fragment
fn composeDepth(v:Varying)->Deep {
    let s=surface(v);
    return Deep(composed(v,s),f32(s.z)/16777216.);
}

@vertex
fn wholeTarget(@builtin(vertex_index) i:u32)->@builtin(position) vec4f {
    let z=f32(bins[5284u]&0xffffffu)/16777216.;
    return vec4f(f32(i&1u)*4.-1.,f32(i>>1u)*4.-1.,z,1.);
}
@fragment
fn wipe()->@location(0) vec4f {
    return vec4f((vec4u(bins[5283u])>>vec4u(16,8,0,24))&vec4u(255u))/255.;
}
// Expand both native planes, bound as the scene, without a CPU readback.
@fragment
fn expand(@builtin(position) at:vec4f)->Deep {
    let pos=vec2u(at.xy)/bins[5285u];
    let i=pos.y*640u+pos.x;
    let c=(vec4u(scene[i])>>vec4u(16,8,0,24))&vec4u(255u);
    return Deep(vec4f(c)/255.,f32(scene[i+337920u])/16777216.);
}
