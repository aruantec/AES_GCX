// Write one little-endian word of the guest's big-endian byte stream. The
// guest's copy reads the native planes. An enlarged copy for the enhanced
// picture reads that picture, with every length multiplied by the scale.
struct CopyParams {
    rect: vec4u, // x, y, width, height
    info: vec4u, // format, sampling step, words per row, pixel format
    out: vec4u,  // first word of the result, samples per pixel, words between rows
}
@group(0) @binding(0) var<uniform> params: CopyParams;
@group(0) @binding(2) var<storage,read_write> packed: array<u32>;

// RGB8 and RGBA6 share one 24-bit cell. Bits 6 and 7 of the pixel format
// ask to read stored RGBA6 samples as RGB8, or the reverse.
fn color(at: vec2u) -> u32 {
    let c = stored(at);
    if ((params.info.w & 64u) != 0u) {
        return 0xff000000u|(c&0xfc0000u)|((c<<2u)&0x3f000u)|((c<<4u)&0xfc0u)|(c>>26u);
    }
    if ((params.info.w & 128u) != 0u) {
        let v = (vec4u(c) >> vec4u(0,18,12,6)) & vec4u(63);
        let w = (v << vec4u(2)) | (v >> vec4u(4));
        return (w.x<<24u)|(w.y<<16u)|(w.z<<8u)|w.w;
    }
    return c;
}
fn components(p: u32) -> vec4u {
    return (vec4u(p) >> vec4u(16, 8, 0, 24)) & vec4u(255);
}
fn pixel(xy: vec2u) -> vec4u {
    let limit=params.rect.zw-vec2u(1);
    let c = params.rect.xy + min(xy,limit);
    if ((params.info.w&7u) == 3u) { return components(deep(c)); }
    let a = components(color(c));
    if (params.info.y == 1u || any(xy>=limit)) { return a; }
    return (a + components(color(c+vec2u(1u,0u))) + components(color(c+vec2u(0u,1u))) +
            components(color(c+vec2u(1u)))) >> vec4u(2);
}
fn word(bytes: vec4u) -> u32 {
    return bytes.x | (bytes.y<<8u) | (bytes.z<<16u) | (bytes.w<<24u);
}
fn y(c: vec3i) -> i32 { return ((66*c.r + 129*c.g + 25*c.b + 128)>>8u)+16; }

fn alpha(c:vec4u)->u32 {
    return select(255u,c.a,(params.info.w&7u)==1u);
}
fn intensity(c:vec4u)->u32 {
    if((params.info.w&7u)!=3u && (params.info.x&32u)!=0u){return u32(y(vec3i(c.rgb)));}
    return c.r;
}
fn pair(c:vec4u,fmt:u32)->vec2u{
    let a=alpha(c);
    switch(fmt){
        case 4u:{return vec2u((c.r&248u)|(c.g>>5u),((c.g&28u)<<3u)|(c.b>>3u));}
        case 5u:{
            if(a<224u){return vec2u(((a>>5u)<<4u)|(c.r>>4u),(c.g&240u)|(c.b>>4u));}
            return vec2u(128u|((c.r>>3u)<<2u)|(c.g>>6u),(((c.g>>3u)&7u)<<5u)|(c.b>>3u));
        }
        case 11u:{return c.gr;}
        case 12u:{return c.bg;}
        default:{return vec2u(a,intensity(c));}
    }
}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= params.info.z) {return;}
    let out = params.out.x + id.y * select(params.out.z, params.info.z, params.out.z == 0u) + id.x;
    let fmt = params.info.x & 31u;
    if (fmt == 17u) {packed[out] = stored(params.rect.xy+id.xy);return;}
    if (fmt == 18u) {packed[out] = deep(params.rect.xy+id.xy);return;}
    if (fmt == 16u) {
        let c = params.rect.xy + vec2u(id.x * 2u, (id.y * params.info.y)>>8u);
        let a = vec3i(components(color(c)).rgb);
        let b = vec3i(components(color(c+vec2u(1u,0u))).rgb);
        let s = a + b;
        let u = 128 + ((-38*s.r - 74*s.g + 112*s.b + 256)>>9u);
        let v = 128 + ((112*s.r - 94*s.g - 18*s.b + 256)>>9u);
        packed[out] = word(vec4u(vec4i(y(a),u,y(b),v)));
        return;
    }
    if(fmt==0u || fmt==1u || fmt==2u || (fmt>=7u && fmt<=10u)){
        let n=select(4u,8u,fmt==0u);
        let x=(id.x/8u)*8u+((id.x&7u)*n)%8u;
        let row=id.y*n+((id.x&7u)*n)/8u;
        var bytes=0u;
        for(var i=0u;i<4u;i++){
            let pos=vec2u(x+i*n/4u,row)*params.info.y;
            let c=pixel(pos);
            var v=intensity(c);
            switch(fmt){
                case 0u:{v=(v&240u)|(intensity(pixel(pos+vec2u(params.info.y,0u)))>>4u);}
                case 2u:{v=(alpha(c)&240u)|(v>>4u);}
                case 7u:{v=alpha(c);}
                case 9u:{v=c.g;}
                case 10u:{v=c.b;}
                default:{}
            }
            bytes|=v<<(8u*i);
        }
        packed[out]=bytes;
        return;
    }
    let tile = id.x / select(8u,16u,fmt==6u);
    let xy = vec2u(tile*4u + (id.x&1u)*2u, id.y*4u + ((id.x>>1u)&3u))*params.info.y;
    let a = pixel(xy);
    let b = pixel(xy+vec2u(params.info.y,0u));
    if (fmt != 6u) {
        packed[out] = word(vec4u(pair(a,fmt),pair(b,fmt)));
    } else {
        let aa = select(255u,a.a,(params.info.w&7u)==1u);
        let ba = select(255u,b.a,(params.info.w&7u)==1u);
        packed[out] = select(word(vec4u(aa,a.r,ba,b.r)), word(vec4u(a.gb,b.gb)), (id.x&8u)!=0u);
    }
}
