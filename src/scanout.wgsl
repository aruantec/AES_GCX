struct Params { width:u32, height:u32, scale:u32, flags:u32, x:u32,y:u32,step:u32,view:u32 }
@group(0) @binding(3) var<storage,read> enhanced:array<u32>;
var<private> subpixel:vec2u;
@group(0) @binding(0) var<uniform> cfg:Params;
@group(0) @binding(1) var<storage, read> xfb:array<u32>;
@group(0) @binding(2) var<storage, read_write> rgb:array<u32>;

// The copy may have read stored RGBA6 samples as RGB8, or the reverse.
fn viewed(c:u32)->u32{
    if((cfg.view&64u)!=0u){return (c&0xfc0000u)|((c<<2u)&0x3f000u)|((c<<4u)&0xfc0u)|(c>>26u);}
    if((cfg.view&128u)!=0u){
        let v=(vec3u(c)>>vec3u(18u,12u,6u))&vec3u(63u);
        let w=(v<<vec3u(2u))|(v>>vec3u(4u));
        return (w.x<<16u)|(w.y<<8u)|w.z;
    }
    return c;
}
fn samplePair(pos:vec2<u32>, offset:u32) -> vec3<i32> {
    let p = min(pos, vec2(cfg.width-1u, cfg.height-1u));
    if(cfg.step!=0u && offset==0u){
        let sx=(p.x+cfg.x)*cfg.scale+subpixel.x;
        let sy=cfg.y*cfg.scale+((p.y*cfg.scale+subpixel.y)*cfg.step>>8u);
        let b=viewed(enhanced[min(sy,528u*cfg.scale-1u)*640u*cfg.scale+sx]);
        return vec3i(vec3u(b>>16u,b>>8u,b)&vec3u(255));
    }
    let pair = xfb[offset + ((p.y * cfg.width + p.x) >> 1u)];
    let l = i32((pair >> select(24u, 8u, (p.x & 1u) != 0u)) & 255u);
    let u = i32((pair >> 16u) & 255u) - 128;
    let v = i32(pair & 255u) - 128;
    let y = 298 * (l - 16) + 128;
    let c = vec3(y + 409*v, y - 100*u - 208*v, y + 516*u);
    return clamp(c >> vec3(8u), vec3(0), vec3(255));
}
fn pixel(pos:vec2u)->vec3i {
    let p=min(pos,vec2u(cfg.width-1u,cfg.height-1u));
    let f=cfg.flags;
    var c=samplePair(p,0u);
    if((f&254u)==0u){return c;}
    let top=select(p.y-1u,min(1u,cfg.height-1u),p.y==0u);
    let bottom=select(p.y+1u,max(1u,p.y)-1u,p.y+1u==cfg.height);
    let u=samplePair(vec2u(p.x,top),0u);
    let d=samplePair(vec2u(p.x,bottom),0u);
    let v=(u+d+vec3i(1))/2;
    let mode=(f>>5u)&7u;
    if(mode==3u){
        c=(c+v+vec3i(1))/2;
    }else if(mode!=0u && (p.y&1u)!=((f>>8u)&1u)){
        var old=c;
        if((f&512u)!=0u){old=samplePair(p,cfg.width*cfg.height/2u);}
        let moving=any(abs(old-c)>vec3i(24));
        c=select(old,v,mode==2u || (mode==4u && moving));
    }
    let l=samplePair(vec2u(max(p.x,1u)-1u,p.y),0u);
    let r=samplePair(p+vec2u(1,0),0u);
    let mean=(u+d+l+r+vec3i(2))/4;
    let blur=select(vec3i(0),(c-v)/2,(f&16u)!=0u);
    let aa=select(vec3i(0),(mean-c)/2,(f&2u)!=0u);
    return clamp(c+blur+aa+(c-mean)*i32((f>>2u)&3u)/4,vec3i(0),vec3i(255));
}
fn sampleOutput(id:vec3u)->vec3i {
    let k = cfg.scale;
    let p = id.xy / k;
    subpixel=id.xy%k;
    var c = pixel(p);
    if (cfg.step==0u && k > 1u && (cfg.flags&1u)!=0u) {
        let fx = i32(id.x % k);
        let fy = i32(id.y % k);
        let n = i32(k);
        let top = c * (n-fx) + pixel(p + vec2(1u,0u)) * fx;
        let bottom = pixel(p + vec2(0u,1u)) * (n-fx) + pixel(p + vec2(1u,1u)) * fx;
        c = (top * (n-fy) + bottom * fy) / (n*n);
    }
    return c;
}
@compute @workgroup_size(8,8)
fn main(@builtin(global_invocation_id) id:vec3u) {
    if (id.x >= cfg.width*cfg.scale || id.y >= cfg.height*cfg.scale) { return; }
    let c=sampleOutput(id);
    rgb[id.y*cfg.width*cfg.scale + id.x] = u32(c.x<<16u | c.y<<8u | c.z);
}

@group(0) @binding(4) var surface:texture_storage_2d<rgba8unorm,write>;
@compute @workgroup_size(8,8)
fn direct(@builtin(global_invocation_id) id:vec3u) {
    if(any(id.xy>=textureDimensions(surface))){return;}
    textureStore(surface,id.xy,vec4f(vec3f(sampleOutput(id))/255.0,1.0));
}
