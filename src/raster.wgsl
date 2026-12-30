// The scene buffer holds draw programs, tiled texture bytes and triangles.
// All offsets are word offsets except for the texture addresses.
@group(0) @binding(0) var<storage,read> scene:array<u32>;
//<exact>
@group(0) @binding(1) var<storage,read> bins:array<u32>;
@group(0) @binding(2) var<storage,read_write> fb:array<u32>;
//</exact>
// Samples per native pixel on each axis. Enhanced entry points raise it.
var<private> density:u32=1u;
// `word` reads texture memory and `enlarged` tells whether a stage may have an
// enlarged EFB copy. Both belong to the module which includes this file.
// Specialized shaders leave out unused parts between two tags. The stage
// parts are repeated for each stage.
// `code` reads a word of a draw program for its structure. `stages` and
// `taps` loop over stages and texels. See general.wgsl and shape.rs.
// The parts for triangles from the CPU have replacements in paint.wgsl.

fn byteAt(addr:u32)->u32 {
    return (word(addr>>2u) >> ((addr&3u)*8u)) & 255u;
}
// All 16-bit GX texels, endpoints and palette entries are aligned.
fn halfAt(addr:u32)->u32 {
    let v=word(addr>>2u)>>((addr&2u)*8u);
    return ((v&255u)<<8u)|((v>>8u)&255u);
}
fn unpackColor(n:u32)->vec4i {
    return vec4i((vec4u(n)>>vec4u(24,16,8,0)) & vec4u(255));
}
fn rgb565(n:u32)->vec4i {
    let v=i32(n);
    return vec4i((v>>11u)*255/31,((v>>5u)&63)*255/63,(v&31)*255/31,255);
}
fn coord(v:i32,n:u32,mode:u32)->u32 {
    let size=i32(n);
    if ((mode&3u)==1u) {
        if ((n & (n-1u))==0u){return u32(v)&(n-1u);}
        let r=v%size;
        return u32(select(r,r+size,r<0));
    }
    if ((mode&3u)==2u) {
        let span=size*2;
        if ((n&(n-1u))==0u){
            let t=u32(v)&(2u*n-1u);
            return min(t,2u*n-1u-t);
        }
        let r=v%span;
        let a=select(r,r+span,r<0);
        return u32(min(a,span-1-a));
    }
    return u32(clamp(v,0,size-1));
}
//<stage>
// `fine` is the address of an enlarged base level, or zero, and the columns and rows of
// texels that it has if there are not all of them. The others are in the native texture.
// `o` is the offset of a stage or an indirect binding in draw program `m`.
fn texel(m:u32,o:u32,uv:vec2f,delta:vec2f,level:u32,filtered:bool,fine:vec2u)->vec4i {
    let st=m+o;
    var base=code(m,o+5u);
    if (base==0xffffffffu){return vec4i(255);}
    let desc=code(m,o+3u);
    let mode=code(m,o+4u);
    var size=vec2u((desc&1023u)+1u,((desc>>10u)&1023u)+1u);
    let su=scene[st+6u];
    var xy=uv*vec2f(f32((su&65535u)+1u),f32((su>>16u)+1u))+delta;
    //<lod>
    if(level!=0u){
        // Levels follow each other in memory, each a whole number of tiles.
        let fmt=(desc>>20u)&15u;
        let tall=fmt==0u || fmt==8u || fmt==14u;
        let shift=vec2u(select(2u,3u,tall || fmt==1u || fmt==2u || fmt==9u),select(2u,3u,tall));
        for(var i=0u;i<level;i++){
            let tiles=((size-vec2u(1u))>>shift)+vec2u(1u);
            base+=(tiles.x*tiles.y)<<select(5u,6u,fmt==6u);
            size=max(size>>vec2u(1u),vec2u(1u));
        }
        xy*=bitcast<f32>((127u-level)<<23u);
    }
    //</lod>
    var pitch=size.x;
    if(level==0u && fine.x!=0u){
        let have=vec2u(fine.y&65535u,fine.y>>16u);
        let inside=(xy>=vec2f(0.)) & (xy<vec2f(have)-vec2f(0.5/f32(density)));
        if(all((have==vec2u(0u)) | inside)){
            let fmt=(desc>>20u)&15u;
            let sx=select(2u,3u,fmt==0u || fmt==1u || fmt==2u || fmt==8u || fmt==9u || fmt==14u);
            pitch=((((size.x-1u)>>sx)+1u)<<sx)*density;
            base=fine.x;
            size*=density;
            xy*=f32(density);
        }
    }
    var linear=filtered || (density>1u && (code(m,o)&0x2000000u)!=0u);
    let pos=xy-select(vec2f(0.),vec2f(0.5),linear);
    // The four bilinear taps share two wrapped positions on each axis.
    // Derive the second one from the first texel index. Adding one to the
    // coordinate can round differently and skip the adjacent texel.
    let whole=floor(pos);
    let cell=vec2i(whole);
    let x0=coord(cell.x,size.x,mode);
    let y0=coord(cell.y,size.y,mode>>2u);
    let frac=vec2i((pos-whole)*128.);
    linear=linear && any(frac!=vec2i(0));
    if(!linear){return sampleTexel(base,desc,mode,select(size.x,pitch,fine.x!=0u),x0,y0);}
    let x1=coord(cell.x+1,size.x,mode);
    let y1=coord(cell.y+1,size.y,mode>>2u);
    let sum=taps(base,desc,mode,select(size.x,pitch,fine.x!=0u),vec2u(x0,x1),vec2u(y0,y1),frac);
    return (sum+vec4i(8192))>>vec4u(14);
}
//</stage>
//<stage>
fn sampleTexel(base:u32,desc:u32,mode:u32,width:u32,x:u32,y:u32)->vec4i {
    let fmt=(desc>>20u)&15u;
    let tall=fmt==0u || fmt==8u || fmt==14u;
    let sx=select(2u,3u,tall || fmt==1u || fmt==2u || fmt==9u);
    let sy=select(2u,3u,tall);
    let cols=((width-1u)>>sx)+1u;
    let tile=base+(((y>>sy)*cols+(x>>sx))<<select(5u,6u,fmt==6u));
    let i=((y&((1u<<sy)-1u))<<sx)|(x&((1u<<sx)-1u));
    switch fmt {
        //<palette>
        case 8u,9u,10u: {
            var index=0u;
            if(fmt==8u){index=(byteAt(tile+i/2u)>>select(4u,0u,(i&1u)!=0u))&15u;}
            else if(fmt==9u){index=byteAt(tile+i);}
            else{index=halfAt(tile+i*2u)&16383u;}
            let t=i32(halfAt((mode>>6u)+index*2u));
            let encoding=(mode>>4u)&3u;
            if(encoding==1u){return rgb565(u32(t));}
            if(encoding==2u){
                if ((t&32768)!=0){return vec4i(((t>>10u)&31)*255/31,((t>>5u)&31)*255/31,(t&31)*255/31,255);}
                return vec4i(((t>>8u)&15)*17,((t>>4u)&15)*17,(t&15)*17,((t>>12u)&7)*255/7);
            }
            return vec4i(vec3i(t&255),t>>8u);
        }
        //</palette>
        //<format0>
        case 0u: {
            let t=byteAt(tile+i/2u);
            return vec4i(i32((t>>select(4u,0u,(i&1u)!=0u))&15u)*17);
        }
        //</format0>
        //<format1>
        case 1u: { return vec4i(i32(byteAt(tile+i))); }
        //</format1>
        //<format2>
        case 2u: { let t=i32(byteAt(tile+i));return vec4i(vec3i((t&15)*17),(t>>4u)*17); }
        //</format2>
        //<format3>
        case 3u: { let t=i32(halfAt(tile+i*2u));return vec4i(vec3i(t&255),t>>8u); }
        //</format3>
        //<format4>
        case 4u: { return rgb565(halfAt(tile+i*2u)); }
        //</format4>
        //<format5>
        case 5u: {
            let t=i32(halfAt(tile+i*2u));
            if ((t&32768)!=0){return vec4i(((t>>10u)&31)*255/31,((t>>5u)&31)*255/31,(t&31)*255/31,255);}
            return vec4i(((t>>8u)&15)*17,((t>>4u)&15)*17,(t&15)*17,((t>>12u)&7)*255/7);
        }
        //</format5>
        //<format6>
        case 6u: {
            let ar=i32(halfAt(tile+i*2u));
            let gb=i32(halfAt(tile+i*2u+32u));
            return vec4i(ar&255,gb>>8u,gb&255,ar>>8u);
        }
        //</format6>
        //<format14>
        case 14u: {
            let p=tile+(y&4u)*4u+(x&4u)*2u;
            let n=halfAt(p);let m=halfAt(p+2u);
            let a=rgb565(n);let b=rgb565(m);
            let sel=(byteAt(p+4u+(y&3u))>>(6u-2u*(x&3u)))&3u;
            if (sel==0u){return a;}
            if (sel==1u){return b;}
            if (n<=m){return vec4i((a.xyz+b.xyz)/2,select(255,0,sel==3u));}
            let k=select(3,5,sel==2u);
            return (a*k+b*(8-k))/8;
        }
        //</format14>
        default: {return vec4i(255);}
    }
}
//</stage>
fn testValue(func:u32,a:u32,b:u32)->bool{
    switch (func&7u){
        case 0u:{return false;} case 1u:{return a<b;}
        case 2u:{return a==b;} case 3u:{return a<=b;}
        case 4u:{return a>b;} case 5u:{return a!=b;}
        case 6u:{return a>=b;} default:{return true;}
    }
}
fn operand(ce:u32,ae:u32,k:u32,r0:vec4i,r1:vec4i,r2:vec4i,r3:vec4i,tex:vec4i,ras:vec4i,konst:vec4i)->vec4i{
    let c=(ce>>(k*4u))&15u;
    let a=(ae>>(4u+k*3u))&7u;
    // Select the register bank and channel independently so each
    // combiner operand has a fixed instruction sequence.
    let even=select(r0,r1,(c&2u)!=0u);
    let odd=select(r2,r3,(c&2u)!=0u);
    let lo=select(even,odd,(c&4u)!=0u);
    let high=select(select(tex,ras,(c&2u)!=0u),
        select(vec4i(255,255,255,128),vec4i(konst.rgb,0),(c&2u)!=0u),(c&4u)!=0u);
    let v=select(lo,high,(c&8u)!=0u);
    let rgb=select(v.rgb,vec3i(v.w),(c&1u)!=0u);
    let lowA=select(select(r0.w,r1.w,(a&1u)!=0u),select(r2.w,r3.w,(a&1u)!=0u),(a&2u)!=0u);
    let highA=select(select(tex.w,ras.w,(a&1u)!=0u),select(konst.w,0,(a&1u)!=0u),(a&2u)!=0u);
    let alpha=select(lowA,highA,(a&4u)!=0u);
    return vec4i(rgb,alpha);
}
fn factor(code:u32,other:vec3i,a:i32,da:i32)->vec3i{
    switch (code&7u){
       case 1u:{return vec3i(255);} case 6u:{return vec3i(da);} case 7u:{return vec3i(255-da);} case 2u:{return other;} case 3u:{return vec3i(255)-other;}
       case 4u:{return vec3i(a);} case 5u:{return vec3i(255-a);} default:{return vec3i(0);}
    }
}
fn reg(m:u32)->vec4i{
    let n=unpackColor(scene[m])+256*unpackColor(scene[m+8u]);
    return (n<<vec4u(21))>>vec4u(21);
}
//<exact>
// Attributes of texture coordinate k at the three vertices: S, T and the
// divisor of a projective generator.
struct Attributes { s:vec3f, t:vec3f, q:vec3f }
fn attributes(m:u32,o:u32,t:u32,projective:bool)->Attributes {
    let index=(code(m,o+3u)>>24u)&3u;
    let upper=(code(m,o)&0x4000000u)!=0u;
    var a:Attributes;
    if(upper){
        let at=t+45u+6u*index;
        a.s=bitcast<vec3f>(vec3u(scene[at],scene[at+2u],scene[at+4u]));
        a.t=bitcast<vec3f>(vec3u(scene[at+1u],scene[at+3u],scene[at+5u]));
    }else{
        let at=t+select(22u+2u*index,4u,index==0u);
        a.s=values(at);
        a.t=values(at+1u);
    }
    a.q=vec3f(1.);
    if(projective){
        let at=t+69u+index+select(0u,4u,upper);
        a.q=bitcast<vec3f>(vec3u(scene[at],scene[at+8u],scene[at+16u]));
    }
    return a;
}
fn stageUV(m:u32,o:u32,uv:vec2f,t:u32,q:vec3f,projective:bool)->vec2f{
    if((code(m,o+3u)&0x3000000u)==0u && (code(m,o)&0x4000000u)==0u && !projective){return uv;}
    let a=attributes(m,o,t,projective);
    return vec2f(dot(q,a.s),dot(q,a.t))*(1.0/dot(q,a.q));
}
// Level of detail in 1/32 steps from the larger texel step to the adjacent
// column or row. Bit 31 marks magnification.
fn detail(m:u32,o:u32,uv:vec2f,t:u32,q:vec3f,projective:bool)->u32{
    let a=point(t);let b=point(t+7u);let c=point(t+14u);
    let per=16./(f32(edge(a,b,c))*f32(density));
    let iw=values(t+3u);
    let dx=vec3f(vec3i(b.y-c.y,c.y-a.y,a.y-b.y))*per*iw;
    let dy=vec3f(vec3i(c.x-b.x,a.x-c.x,b.x-a.x))*per*iw;
    let st=m+o;
    let v=attributes(m,o,t,projective);
    let inv=1.0/dot(q,v.q);
    let sx=abs((vec2f(dot(dx,v.s),dot(dx,v.t))-uv*dot(dx,v.q))*inv);
    let sy=abs((vec2f(dot(dy,v.s),dot(dy,v.t))-uv*dot(dy,v.q))*inv);
    let su=scene[st+6u];
    let rho=max(sx,sy)*vec2f(f32((su&65535u)+1u),f32((su>>16u)+1u));
    let limits=scene[st+7u];
    let bias=bitcast<i32>(limits<<8u)>>24u;
    let level=i32(bitcast<u32>(max(rho.x,rho.y))>>18u)-4064+bias;
    let lo=(limits&255u)<<1u;let hi=((limits>>8u)&255u)<<1u;
    return min(max(u32(max(level,0)),lo),hi)|select(0u,0x80000000u,level<=0);
}
fn secondColor(s:Sample)->vec4i {
    let c=vec4f(unpackColor(scene[s.t+30u]))*s.weights.x+vec4f(unpackColor(scene[s.t+37u]))*s.weights.y+vec4f(unpackColor(scene[s.t+44u]))*s.weights.z;
    return vec4i(floor(c+vec4f(0.5)));
}
//</exact>
//<indirect>
// An indirect map and the texture it moves often share their texel edges. A
// small step, larger than the rounding of both, puts samples right at an edge
// behind it in both of them.
fn texels(m:u32,o:u32,uv:vec2f)->vec2f{
    let su=scene[m+o+6u];
    return (uv+vec2f(0.00000095367431640625))*vec2f(f32((su&65535u)+1u),f32((su>>16u)+1u));
}
//</indirect>
//<stage>
fn sampleStage(m:u32,o:u32,uv:vec2f,t:u32,q:vec3f,projective:bool)->vec4i{
    var base=stageUV(m,o,uv,t,q,projective);
    let flags=code(m,o);
    var level=0u;
    var part=0;
    var linear=(flags&0x1000000u)!=0u;
    //<lod>
    if((flags&0x10000000u)!=0u){
        let lod=detail(m,o,base,t,q,projective);
        if((lod>>31u)!=0u){linear=(flags&0x8000000u)!=0u;}
        let n=lod&0xffffu;
        if((flags&0x20000000u)!=0u){level=n>>5u;part=i32(n&31u);}
        else{level=(n+16u)>>5u;}
    }
    //</lod>
    let rel=code(m,o+1u)>>24u;
    var delta=vec2f(0.);
    //<indirect>
    if(rel!=0u){
        // ADDPREV accumulates offsets in texels, even when each stage
        // uses a different texture unit. Stop at the first replacement.
        var at=o;
        loop {
            let rel=code(m,at+1u)>>24u;
            if(rel==0u){delta+=texels(m,at,base);break;}
            let p=m+at+rel;
            let cmd=code(m,at+rel+7u);
            let place=texels(m,at+rel,stageUV(m,at+rel,uv,t,q,projective));
            let tex=texel(m,at+rel,vec2f(0.),place,0u,(code(m,at+rel)&0x1000000u)!=0u,vec2u(0u));
            let mask=vec3u(16,32,64);
            let v=tex.abg-select(vec3i(0),vec3i(128),(vec3u(cmd)&mask)!=vec3u(0));
            let mat=vec3u(scene[p],scene[p+1u],scene[p+2u]);
            let k=((mat.x>>22u)&3u)|((mat.y>>20u)&12u)|((mat.z>>18u)&48u);
            let scaleBy=bitcast<f32>((100u+k)<<23u);
            let a=vec3i(mat<<vec3u(21))>>vec3u(21);
            let b=vec3i(mat<<vec3u(10))>>vec3u(21);
            let offset=vec2f(f32(dot(a,v)),f32(dot(b,v)))*scaleBy;
            base=select(base,vec2f(0.),((vec2u(cmd)>>vec2u(13,16))&vec2u(7))==vec2u(6));
            delta+=texels(m,at,base)+offset;
            if(at==14u || (cmd&0x100000u)==0u){break;}
            at-=8u;
            base=stageUV(m,at,uv,t,q,projective);
        }
        base=vec2f(0.);
    }
    //</indirect>
    // Blend two mipmap levels when the filter asks for it.
    var fine=vec2u(0u);
    if(enlarged() && (flags>>31u)!=0u){
        let at=m-1u-(o-14u)/4u;
        fine=vec2u(scene[at],scene[at-1u]);
    }
    var color=texel(m,o,base,delta,level,linear,fine);
    //<lod>
    if(part!=0){
        color=(color*(32-part)+texel(m,o,base,delta,level+1u,linear,vec2u(0u))*part+vec4i(16))>>vec4u(5);
    }
    //</lod>
    return color;
}
//</stage>
fn swizzle(c:vec4i,table:u32)->vec4i{
    return vec4i(c[table&3u],c[(table>>2u)&3u],c[(table>>4u)&3u],c[(table>>6u)&3u]);
}
// RGB8 and RGBA6 share one 24-bit EFB cell. Samples keep eight bits per
// component, so a reinterpreted draw converts on the way in and out.
fn asRgb8(c:u32)->u32{
    return 0xff000000u|(c&0xfc0000u)|((c<<2u)&0x3f000u)|((c<<4u)&0xfc0u)|(c>>26u);
}
fn asRgba6(c:u32)->u32{
    let v=(vec4u(c)>>vec4u(0,18,12,6))&vec4u(63);
    let w=(v<<vec4u(2))|(v>>vec4u(4));
    return (w.x<<24u)|(w.y<<16u)|(w.z<<8u)|w.w;
}
fn aliased(c:u32,flags:u32)->u32{
    if((flags&64u)!=0u){return asRgb8(c);}
    if((flags&128u)!=0u){return asRgba6(c);}
    return c;
}
fn store(c:u32,old:u32,flags:u32)->u32{
    if((flags&128u)!=0u){return asRgb8(c);}
    if((flags&64u)==0u){return c;}
    // Components with unchanged stored bits keep their host precision.
    let next=asRgba6(c);
    let changed=((vec4u(next^old)>>vec4u(0,8,16,24))&vec4u(0xfc))!=vec4u(0);
    let m=select(vec4u(0),vec4u(255u,0xff00u,0xff0000u,0xff000000u),changed);
    let mask=m.x|m.y|m.z|m.w;
    return (old&~mask)|(next&mask);
}
fn comparison(a:vec4i,b:vec4i,env:u32)->vec4<bool>{
    let mode=(env>>20u)&3u;
    let equal=(env&0x40000u)!=0u;
    if(mode==3u){return select(a>b,a==b,equal);}
    let mask=(1<<(8u+8u*mode))-1;
    let x=(a.x|(a.y<<8u)|(a.z<<16u))&mask;
    let y=(b.x|(b.y<<8u)|(b.z<<16u))&mask;
    return vec4<bool>(select(x>y,x==y,equal));
}
fn shade(m:u32,uv:vec2f,primary:vec4i,stored:u32,t:u32,q:vec3f,weights:vec3f,z:u32)->vec2u {
    let flags=scene[m+5u];
    let dst=aliased(stored,flags);
    let sample=combine(m,flags,uv,primary,t,q,weights,z);
    if(!sample.keep){return vec2u(0u);}
    return vec2u(store(blend(scene[m+4u],sample.color,dst),stored,flags),1u);
}
// Color of a covering sample before the PE stage. A failed alpha test
// clears the flag.
struct Shaded { color:vec4i, keep:bool }
// The four TEV registers and the last result.
struct Tev { r0:vec4i, r1:vec4i, r2:vec4i, r3:vec4i, src:vec4i }
struct Sample { uv:vec2f, primary:vec4i, t:u32, q:vec3f, weights:vec3f, projective:bool }
//<stage>
fn stage(m:u32,i:u32,p:ptr<function,Tev>,s:Sample) {
    let o=14u+i*8u;
    let ce=code(m,o)&0xffffffu;let ae=code(m,o+1u)&0xffffffu;
    let r0=(*p).r0;let r1=(*p).r1;let r2=(*p).r2;let r3=(*p).r3;
    let primary=s.primary;
    // A Z texture has already been fetched by the depth test.
    if(ce==0x8fff0u && (ae&0xfffff0u)==0x8ff80u){
        (*p).src=clamp(r0,vec4i(0),vec4i(255));(*p).r0=(*p).src;return;
    }
    let konst=unpackColor(scene[m+o+2u]);var tex=sampleStage(m,o,s.uv,s.t,s.q,s.projective);
    let channel=(code(m,o+3u)>>26u)&3u;
    var ras=primary;
    if(channel==1u){
        ras=secondColor(s);
    }else if(channel>1u){ras=vec4i(0);}
    if((code(m,o)&0x40000000u)!=0u){
        let tables=code(m,13u);
        ras=swizzle(ras,tables>>(8u*(ae&3u)));
        tex=swizzle(tex,tables>>(8u*((ae>>2u)&3u)));
    }
    // Plain register moves and clamped modulates have no general
    // bias, compare or multi-register destination. Bypass the four
    // input multiplexers when both channels use these operations.
    // Doubled texture modulation with constant alpha, one TEV stage.
    if(ce==0x18f8afu && (ae&0xfffff0u)==0x8dff0u){
        let src=vec4i(min(vec3i(255),((tex.rgb*ras.rgb+vec3i(127))/255)*2),konst.w);
        (*p).src=src;(*p).r0=src;
        return;
    }
    let alphaOp=ae&0xffff0u;
    let rgbOp=ce&0xfffffu;
    if((ce>>20u)==0u && (ae>>20u)==0u &&
       (alphaOp==0x8fff0u || alphaOp==0xfff0u || alphaOp==0x8f2f0u || alphaOp==0x8f670u ||
        alphaOp==0x8ff90u || alphaOp==0x8ffd0u || alphaOp==0x8ffc0u) &&
       (rgbOp==0x8f8a2u || rgbOp==0x8f8afu || rgbOp==0x8fffau || rgbOp==0x8fff2u ||
        rgbOp==0x8f380u || rgbOp==0x8f830u || rgbOp==0x8f850u || rgbOp==0x8fff8u)){
        var rgb=ras.rgb;
        if(rgbOp==0x8f8a2u || rgbOp==0x8f8afu){
            rgb=(tex.rgb*ras.rgb+vec3i(127))/255 + select(vec3i(0),r1.rgb,rgbOp==0x8f8a2u);
        }else if(rgbOp==0x8fff2u){rgb=r1.rgb;}
        else if(rgbOp==0x8fff8u){rgb=tex.rgb;}
        else if(rgbOp!=0x8fffau){
            let a=select(r1.w,r2.w,rgbOp==0x8f850u)&255;
            rgb=r0.rgb+(tex.rgb*a+vec3i(127))/255;
        }
        var alpha=0;
        if(alphaOp==0x8f2f0u || alphaOp==0x8f670u){alpha=(ras.w*tex.w+127)/255;}
        else if(alphaOp==0x8ff90u){alpha=r1.w;}
        else if(alphaOp==0x8ffd0u){alpha=ras.w;}
        else if(alphaOp==0x8ffc0u){alpha=tex.w;}
        let src=clamp(vec4i(rgb,alpha),vec4i(0),vec4i(255));
        (*p).src=src;(*p).r0=src;
        return;
    }
    let a=operand(ce,ae,3u,r0,r1,r2,r3,tex,ras,konst) & vec4i(255);
    let b=operand(ce,ae,2u,r0,r1,r2,r3,tex,ras,konst) & vec4i(255);
    let c=operand(ce,ae,1u,r0,r1,r2,r3,tex,ras,konst) & vec4i(255);
    let d=operand(ce,ae,0u,r0,r1,r2,r3,tex,ras,konst);
    let interp=(a*(vec4i(255)-c)+b*c+vec4i(127))/255;
    let env=vec4u(ce,ce,ce,ae);
    let bias=(env>>vec4u(16))&vec4u(3);
    let offset=select(select(vec4i(0),vec4i(128),bias==vec4u(1)),vec4i(-128),bias==vec4u(2));
    let v=d+offset+select(interp,-interp,(env&vec4u(0x40000))!=vec4u(0));
    let scale=(env>>vec4u(20))&vec4u(3);
    var value=select(v<<scale,v/2,scale==vec4u(3));
    if(bias.x==3u){value=vec4i(d.rgb+select(vec3i(0),c.rgb,comparison(a,b,ce).rgb),value.w);}
    if(bias.w==3u){value.w=d.w+select(0,c.w,comparison(a,b,ae).w);}
    let src=select(clamp(value,vec4i(-1024),vec4i(1023)),clamp(value,vec4i(0),vec4i(255)),(env&vec4u(0x80000))!=vec4u(0));
    let to=env>>vec4u(22);
    (*p).src=src;
    (*p).r0=select(r0,src,to==vec4u(0));(*p).r1=select(r1,src,to==vec4u(1));
    (*p).r2=select(r2,src,to==vec4u(2));(*p).r3=select(r3,src,to==vec4u(3));
}
//</stage>
fn combine(m:u32,flags:u32,uv:vec2f,primary:vec4i,t:u32,q:vec3f,weights:vec3f,z:u32)->Shaded {
    var tev=Tev(reg(m),reg(m+1u),reg(m+2u),reg(m+3u),primary);
    stages(m,&tev,Sample(uv,primary,t,q,weights,(flags&32u)!=0u));
    var src=tev.src&vec4i(255);let test=code(m,6u);
    if (test!=0u) {
        let a=testValue(test>>16u,u32(src.w),test&255u);
        let b=testValue(test>>19u,u32(src.w),(test>>8u)&255u);
        let op=test>>22u;
        if(!select(select(a&&b,a||b,op==1u),select(a!=b,a==b,op==3u),op>=2u)){return Shaded(src,false);}
    }
    //<fog>
    if((flags&0x20000000u)!=0u){
        let w=14u+code(m,7u)*8u;
        let fog=m+w;
        let a=bitcast<f32>(scene[fog]);
        let control=code(m,w+3u);
        var eye=a*(f32(z)/16777216.0);
        if((control&0x100000u)==0u){
            let b=f32(scene[fog+1u])-f32(z>>scene[fog+2u]);
            eye=select(a*16777216.0/b,1.0,b==0.0);
        }
        let t=clamp(eye-bitcast<f32>(control<<12u),0.0,1.0);
        var weight=t;
        switch(control>>21u){
            case 4u:{weight=1.0-exp2(-8.0*t);}
            case 5u:{weight=1.0-exp2(-8.0*t*t);}
            case 6u:{weight=exp2(-8.0*(1.0-t));}
            case 7u:{weight=exp2(-8.0*(1.0-t)*(1.0-t));}
            default:{}
        }
        let k=i32(weight*256.0+0.5);
        let fogColor=unpackColor(scene[fog+4u]).yzw;
        src=vec4i((src.rgb*(256-k)+fogColor*k+vec3i(128))>>vec3u(8),src.w);
    }
    //</fog>
    return Shaded(src,true);
}
// Blending, logic operations and write masks for one packed EFB sample.
fn blend(mode:u32,src:vec4i,dst:u32)->u32 {
    let hasAlpha=(mode&0x2000000u)!=0u;
    var alpha=dst>>24u;
    let da=select(255,i32(alpha),hasAlpha);
    if(hasAlpha && (mode&16u)!=0u){
        if((mode&0x1000000u)!=0u){
            alpha=(mode>>16u)&255u;
        }else if((mode&1u)!=0u){
            let sf=factor(mode>>8u,vec3i(da),src.w,da).x;
            let df=factor(mode>>5u,vec3i(src.w),src.w,da).x;
            let mixed=(src.w*sf+da*df+127)/255;
            alpha=u32(clamp(select(mixed,da-src.w,(mode&2048u)!=0u),0,255));
        }else{alpha=u32(src.w);}
    }
    if((mode&65535u)!=0u && (mode&8u)==0u){return (dst&0xffffffu)|(alpha<<24u);}
    var out=src.xyz;
    if((mode&1u)!=0u){
        let back=unpackColor(dst).yzw;
        out=(src.rgb*factor(mode>>8u,back,src.w,da)+back*factor(mode>>5u,src.rgb,src.w,da)+vec3i(127))/255;
        if((mode&2048u)!=0u){out=back-src.rgb;}
    }
    if((mode&3u)==2u){
        // Apply the logic truth table once to packed RGB, preserving PE alpha.
        let a=u32(src.x)<<16u|u32(src.y)<<8u|u32(src.z);
        let bits=vec4u(0)-((vec4u(mode)>>vec4u(12,13,14,15))&vec4u(1));
        let result=(a&dst&bits.x)|(a&~dst&bits.y)|(~a&dst&bits.z)|(~a&~dst&bits.w);
        return alpha<<24u|(result&0xffffffu);
    }
    let rgb=vec3u(clamp(out,vec3i(0),vec3i(255)));
    return alpha<<24u|rgb.x<<16u|rgb.y<<8u|rgb.z;
}
//<exact>
// A position on the hardware's grid of 1/16 pixel. The upper halves hold
// the way to the exact corner, for the enhanced picture.
fn point(i:u32)->vec2i{return vec2i(i32(scene[i]&65535u),i32(scene[i+1u]&65535u));}
fn edge(a:vec2i,b:vec2i,p:vec2i)->i32{
    let d=b-a;
    return d.x*(p.y-a.y)-d.y*(p.x-a.x);
}
fn covered(a:vec2i,b:vec2i,e:i32)->bool{
    return e>0 || (e==0 && (b.y<a.y || (b.y==a.y && b.x>a.x)));
}
fn values(i:u32)->vec3f{
    return bitcast<vec3f>(vec3u(scene[i],scene[i+7u],scene[i+14u]));
}
fn clearPlanes(c:u32,z:u32)->vec2u {
    let v=bins[5284u];
    let mask=select(0u,0xffffffu,(v&0x1000000u)!=0u)|select(0u,0xff000000u,(v&0x2000000u)!=0u);
    return vec2u((c&mask)|(bins[5283u]&~mask),select(v&0xffffffu,z,(v&0x4000000u)!=0u));
}
fn sampleDepth(t:u32,weights:vec3f)->u32 {
    // A plane through the first vertex keeps constant depths exact, so equal
    // layers pass LEQUAL everywhere.
    let z=values(t+2u);
    return u32(clamp(floor(z.x+dot(weights.yz,z.yz-vec2f(z.x))+0.5),0.,16777215.));
}
fn vertexColor(t:u32,weights:vec3f)->vec4i {
    let rgba=vec4f(unpackColor(scene[t+6u]))*weights.x+vec4f(unpackColor(scene[t+13u]))*weights.y+vec4f(unpackColor(scene[t+20u]))*weights.z;
    return vec4i(floor(rgba+vec4f(0.5)));
}
fn firstCoord(t:u32,q:vec3f)->vec2f {
    return vec2f(dot(q,values(t+4u)),dot(q,values(t+5u)))*(1.0/(q.x+q.y+q.z));
}
//</exact>
//<depth>
// Depth of a draw whose last stage samples a Z texture.
fn textureDepth(m:u32,uv:vec2f,t:u32,q:vec3f,z:u32)->u32 {
    let zmode=code(m,5u);
    let mode=zmode>>8u;
    let c=vec4u(sampleStage(m,14u+(code(m,7u)-1u)*8u,uv,t,q,(zmode&32u)!=0u));
    var d=c.r<<16u|c.g<<8u|c.b;
    if((mode&3u)==0u){d=c.a;}
    if((mode&3u)==1u){d=c.a<<8u|c.r;}
    return (d+scene[m+12u]+select(0u,z,(mode&12u)==4u))&0xffffffu;
}
//</depth>
//<native>
// The native picture, the only one the guest can read.
@compute @workgroup_size(8,8)
fn main(@builtin(global_invocation_id) id:vec3u,@builtin(workgroup_id) tile:vec3u){
    let pos=id.xy;
    let idx=tile.y*80u+tile.x;
    let end=bins[idx+1u];
    let clearMin=bins[5281u];let clearMax=bins[5282u];
    let clear=pos.x>=(clearMin&65535u) && pos.y>=(clearMin>>16u) && pos.x<(clearMax&65535u) && pos.y<(clearMax>>16u);
    if(bins[idx]==end && !clear){return;}
    let xy=id.y*640u+id.x;
    let p=vec2i(id.xy*16u+vec2u(8));
    var color=fb[xy];var depth=fb[xy+337920u];
    if(clear){let planes=clearPlanes(color,depth);color=planes.x;depth=planes.y;}
    for(var j=bins[idx];j<end;j++){
        let t=bins[j];
        let lo=scene[t+21u];let hi=scene[t+22u];
        if(pos.x<(lo&65535u)||pos.y<(lo>>16u)||pos.x>=(hi&65535u)||pos.y>=(hi>>16u)){continue;}
        let a=point(t);let b=point(t+7u);let c=point(t+14u);
        let e=vec3i(edge(b,c,p),edge(c,a,p),edge(a,b,p));
        if(!covered(b,c,e.x)||!covered(c,a,e.y)||!covered(a,b,e.z)){continue;}
        let m=scene[t+23u];let zmode=scene[m+5u];
        let weights=vec3f(e)*(1.0/f32(e.x+e.y+e.z));
        var z=sampleDepth(t,weights);
        let texturedZ=(zmode&0xc00u)!=0u && scene[m+7u]!=0u;
        if(!texturedZ && (zmode&1u)!=0u && !testValue(zmode>>1u,z,depth)){continue;}
        if((zmode&0x8000000u)!=0u){
            color=(color&scene[m+20u])^scene[m+12u];
            if((zmode&17u)==17u){depth=z;}
            continue;
        }
        let q=weights*values(t+3u);
        let uv=firstCoord(t,q);
        if(texturedZ){
            z=textureDepth(m,uv,t,q,z);
            if((zmode&1u)!=0u && !testValue(zmode>>1u,z,depth)){continue;}
        }
        let value=shade(m,uv,vertexColor(t,weights),color,t,q,weights,z);
        if(value.y!=0u){
            color=value.x;
            if((zmode&17u)==17u){depth=z;}
        }
    }
    fb[xy]=color;fb[xy+337920u]=depth;
}
//</native>
