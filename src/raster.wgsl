// The scene buffer holds draw programs, tiled texture bytes and triangles.
// All offsets are word offsets except for the texture addresses.
@group(0) @binding(0) var<storage,read> scene:array<u32>;
@group(0) @binding(1) var<storage,read> bins:array<u32>;
@group(0) @binding(2) var<storage,read_write> fb:array<u32>;

fn byteAt(addr:u32)->u32 {
    return (scene[addr>>2u] >> ((addr&3u)*8u)) & 255u;
}
// All 16-bit GX texels, endpoints and palette entries are aligned.
fn halfAt(addr:u32)->u32 {
    let v=scene[addr>>2u]>>((addr&2u)*8u);
    return ((v&255u)<<8u)|((v>>8u)&255u);
}
fn unpackColor(n:u32)->vec4i {
    return vec4i((vec4u(n)>>vec4u(24,16,8,0)) & vec4u(255));
}
fn rgb565(n:u32)->vec4i {
    let v=i32(n);
    return vec4i((v>>11u)*255/31,((v>>5u)&63)*255/63,(v&31)*255/31,255);
}
fn coord(f:f32,n:u32,mode:u32)->u32 {
    let v=i32(floor(f));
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
fn texel(st:u32,uv:vec2f)->vec4i {
    let base=scene[st+5u];
    if (base==0xffffffffu){return vec4i(255);}
    let desc=scene[st+3u];
    let mode=scene[st+4u];
    let width=(desc&1023u)+1u;
    let height=((desc>>10u)&1023u)+1u;
    let su=scene[st+6u];
    let xy=uv*vec2f(f32((su&65535u)+1u),f32((su>>16u)+1u));
    let linear=(scene[st]&0x1000000u)!=0u || (scale>1u && (scene[st]&0x2000000u)!=0u);
    let pos=xy-select(vec2f(0.),vec2f(0.5),linear);
    // The four bilinear taps share two wrapped positions on each axis.
    // Keep coordinate rounding and the 7-bit interpolation weights identical.
    let x0=coord(pos.x,width,mode);
    let y0=coord(pos.y,height,mode>>2u);
    var x1=x0;
    var y1=y0;
    if(linear){
        x1=coord(pos.x+1.,width,mode);
        y1=coord(pos.y+1.,height,mode>>2u);
    }
    let frac=vec2i(fract(pos)*128.);
    var sum=vec4i(0);
    for(var i=0u;i<4u;i++){
        let delta=vec2u(i&1u,i>>1u);
        let x=select(x0,x1,delta.x!=0u);
        let y=select(y0,y1,delta.y!=0u);
        let tap=sampleTexel(base,desc,mode,width,x,y);
        if(!linear){return tap;}
        let w=select(vec2i(128)-frac,frac,delta!=vec2u(0));
        sum+=tap*(w.x*w.y);
    }
    return (sum+vec4i(8192))>>vec4u(14);
}
fn sampleTexel(base:u32,desc:u32,mode:u32,width:u32,x:u32,y:u32)->vec4i {
    let fmt=(desc>>20u)&15u;
    let tall=fmt==0u || fmt==8u || fmt==14u;
    let sx=select(2u,3u,tall || fmt==1u || fmt==2u || fmt==9u);
    let sy=select(2u,3u,tall);
    let cols=((width-1u)>>sx)+1u;
    let tile=base+(((y>>sy)*cols+(x>>sx))<<select(5u,6u,fmt==6u));
    let i=((y&((1u<<sy)-1u))<<sx)|(x&((1u<<sx)-1u));
    switch fmt {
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
        case 0u: {
            let t=byteAt(tile+i/2u);
            return vec4i(i32((t>>select(4u,0u,(i&1u)!=0u))&15u)*17);
        }
        case 1u: { return vec4i(i32(byteAt(tile+i))); }
        case 2u: { let t=i32(byteAt(tile+i));return vec4i(vec3i((t&15)*17),(t>>4u)*17); }
        case 3u: { let t=i32(halfAt(tile+i*2u));return vec4i(vec3i(t&255),t>>8u); }
        case 4u: { return rgb565(halfAt(tile+i*2u)); }
        case 5u: {
            let t=i32(halfAt(tile+i*2u));
            if ((t&32768)!=0){return vec4i(((t>>10u)&31)*255/31,((t>>5u)&31)*255/31,(t&31)*255/31,255);}
            return vec4i(((t>>8u)&15)*17,((t>>4u)&15)*17,(t&15)*17,((t>>12u)&7)*255/7);
        }
        case 6u: {
            let ar=i32(halfAt(tile+i*2u));
            let gb=i32(halfAt(tile+i*2u+32u));
            return vec4i(ar&255,gb>>8u,gb&255,ar>>8u);
        }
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
        default: {return vec4i(255);}
    }
}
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
fn sampleStage(st:u32,uv:vec2f,t:u32,q:vec3f)->vec4i{
    let index=(scene[st+3u]>>24u)&3u;
    var coord0=uv;
    if(index!=0u){
        let offset=t+22u+2u*index;
        coord0=vec2f(dot(q,values(offset)),dot(q,values(offset+1u)))/(q.x+q.y+q.z);
    }
    return texel(st,coord0);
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
fn shade(m:u32,uv:vec2f,primary:vec4i,dst:u32,t:u32,q:vec3f,weights:vec3f,z:u32)->vec2u {
    var r0=reg(m);var r1=reg(m+1u);
    var r2=reg(m+2u);var r3=reg(m+3u);
    var src=primary;
    let count=scene[m+7u];
    for(var i=0u;i<count;i++){
        let st=m+13u+i*7u;
        let ce=scene[st]&0xffffffu;let ae=scene[st+1u];
        let konst=unpackColor(scene[st+2u]);let tex=sampleStage(st,uv,t,q);
        let channel=(scene[st+3u]>>26u)&3u;
        var ras=primary;
        if(channel==1u){
            let second=vec4f(unpackColor(scene[t+30u]))*weights.x+vec4f(unpackColor(scene[t+37u]))*weights.y+vec4f(unpackColor(scene[t+44u]))*weights.z;
            ras=vec4i(floor(second+vec4f(0.5)));
        }else if(channel>1u){ras=vec4i(0);}
        // Plain register moves and clamped modulates have no general
        // bias, compare or multi-register destination. Bypass the four
        // input multiplexers when both channels use these operations.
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
            src=clamp(vec4i(rgb,alpha),vec4i(0),vec4i(255));
            r0=src;
            continue;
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
        src=select(clamp(value,vec4i(-1024),vec4i(1023)),clamp(value,vec4i(0),vec4i(255)),(env&vec4u(0x80000))!=vec4u(0));
        let to=env>>vec4u(22);
        r0=select(r0,src,to==vec4u(0));r1=select(r1,src,to==vec4u(1));
        r2=select(r2,src,to==vec4u(2));r3=select(r3,src,to==vec4u(3));
    }
    src=src&vec4i(255);let test=scene[m+6u];
    if (test!=0u) {
        let a=testValue(test>>16u,u32(src.w),test&255u);
        let b=testValue(test>>19u,u32(src.w),(test>>8u)&255u);
        let op=test>>22u;
        if(!select(select(a&&b,a||b,op==1u),select(a!=b,a==b,op==3u),op>=2u)){return vec2u(0);}
    }
    if((scene[m+5u]&0x20000000u)!=0u){
        let fog=m+13u+count*7u;
        let a=bitcast<f32>(scene[fog]);
        let control=scene[fog+3u];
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
    let mode=scene[m+4u];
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
    if((mode&65535u)!=0u && (mode&8u)==0u){return vec2u((dst&0xffffffu)|(alpha<<24u),1u);}
    var out=src.xyz;
    if((mode&1u)!=0u){
        let back=unpackColor(dst).yzw;
        out=(src.rgb*factor(mode>>8u,back,src.w,da)+back*factor(mode>>5u,src.rgb,src.w,da)+vec3i(127))/255;
        if((mode&2048u)!=0u){out=back-src.rgb;}
    }
    let rgb=vec3u(clamp(out,vec3i(0),vec3i(255)));
    return vec2u(alpha<<24u|rgb.x<<16u|rgb.y<<8u|rgb.z,1u);
}
fn point(i:u32)->vec2i{return vec2i(i32(scene[i]),i32(scene[i+1u]));}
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
override scale:u32=1u;
fn drawMaterial(t:u32)->u32 {
    let m=scene[t+23u];
    if(scale>1u && (scene[m+5u]&0x10000000u)!=0u){return scene[m-1u];}
    return m;
}
@compute @workgroup_size(8,8)
fn main(@builtin(global_invocation_id) raw:vec3u,@builtin(workgroup_id) group:vec3u,
        @builtin(num_workgroups) grid:vec3u){
    var tile=group;
    var id=raw;
    if(scale==1u && bins[5288u]!=0u){
        let first=bins[5287u];let last=bins[5288u];
        let lo=vec2u(first&65535u,first>>16u);
        let hi=vec2u(last&65535u,last>>16u);
        // Full-width dispatches must never blend the early tiles twice.
        if(grid.x!=80u){
            if(group.x>=80u){return;}
            tile+=vec3u(lo,0u);
            id+=vec3u(lo*8u,0u);
        }else if(all(group.xy>=lo) && all(group.xy<hi)){return;}
    }
    let pos=id.xy/scale;
    if(scale>1u){
        let first=bins[5285u];let last=bins[5286u];
        if(pos.x>=(first&65535u) && pos.y>=(first>>16u) && pos.x<(last&65535u) && pos.y<(last>>16u)){return;}
    }
    let idx=(tile.y/scale)*80u+tile.x/scale;
    let end=bins[idx+1u];
    let clearMin=bins[5281u];let clearMax=bins[5282u];
    let clear=pos.x>=(clearMin&65535u) && pos.y>=(clearMin>>16u) && pos.x<(clearMax&65535u) && pos.y<(clearMax>>16u);
    if(bins[idx]==end && !clear){return;}
    let xy=id.y*640u*scale+id.x;
    let p=vec2i((id.xy*16u+vec2u(8))/scale);
    var color=fb[xy];var depth=fb[xy+337920u*scale*scale];
    if(clear){color=bins[5283u];depth=bins[5284u];}
    for(var j=bins[idx];j<end;j++){
        let t=bins[j];
        let lo=scene[t+21u];let hi=scene[t+22u];
        if(pos.x<(lo&65535u)||pos.y<(lo>>16u)||pos.x>=(hi&65535u)||pos.y>=(hi>>16u)){continue;}
        let a=point(t);let b=point(t+7u);let c=point(t+14u);
        let e=vec3i(edge(b,c,p),edge(c,a,p),edge(a,b,p));
        if(!covered(b,c,e.x)||!covered(c,a,e.y)||!covered(a,b,e.z)){continue;}
        let m=drawMaterial(t);let zmode=scene[m+5u];
        let weights=vec3f(e)*(1.0/f32(e.x+e.y+e.z));
        var z=u32(clamp(floor(dot(weights,values(t+2u))+0.5),0.,16777215.));

        let texturedZ=(zmode&0xc00u)!=0u && scene[m+7u]!=0u;
        if(!texturedZ && (zmode&1u)!=0u && !testValue(zmode>>1u,z,depth)){continue;}
        let q=weights*values(t+3u);
        let uv=vec2f(dot(q,values(t+4u)),dot(q,values(t+5u)))*(1.0/(q.x+q.y+q.z));
        let mode=zmode>>8u;
        let count=scene[m+7u];
        if(texturedZ){
            let t=vec4u(sampleStage(m+13u+(count-1u)*7u,uv,t,q));
            var d=t.r<<16u|t.g<<8u|t.b;
            if((mode&3u)==0u){d=t.a;}
            if((mode&3u)==1u){d=t.a<<8u|t.r;}
            z=(d+scene[m+12u]+select(0u,z,(mode&12u)==4u))&0xffffffu;
            if((zmode&1u)!=0u && !testValue(zmode>>1u,z,depth)){continue;}
        }
        let rgba=vec4f(unpackColor(scene[t+6u]))*weights.x+vec4f(unpackColor(scene[t+13u]))*weights.y+vec4f(unpackColor(scene[t+20u]))*weights.z;
        let value=shade(m,uv,vec4i(floor(rgba+vec4f(0.5))),color,t,q,weights,z);
        if(value.y!=0u){
            color=value.x;
            if((zmode&17u)==17u){depth=z;}
        }
    }
    fb[xy]=color;fb[xy+337920u*scale*scale]=depth;
}

// The visible ID is independent of the existing EFB for opaque LEQUAL
// batches. The final depth comparison against that EFB happens in resolve.
struct ClipVertex {
    @builtin(position) clip:vec4f,
    @location(0) @interpolate(flat) tri:u32,
}
@vertex
fn project(@builtin(vertex_index) vertex:u32)->ClipVertex {
    let t=bins[bins[5280u]+vertex/3u];
    let xy=vec2f(point(t+7u*(vertex%3u)));
    let ndc=xy/vec2f(5120.,-4224.)+vec2f(-1.,1.);
    return ClipVertex(vec4f(ndc,0.,1.),t);
}
struct Hit {
    @location(0) tri:u32,
    @builtin(frag_depth) depth:f32,
}
fn barycentric(t:u32,id:vec2u)->vec3f {
    let p=vec2i((id*16u+vec2u(8))/scale);
    let a=point(t);let b=point(t+7u);let c=point(t+14u);
    let e=vec3i(edge(b,c,p),edge(c,a,p),edge(a,b,p));
    return vec3f(e)*(1.0/f32(e.x+e.y+e.z));
}
fn sampleDepth(t:u32,weights:vec3f)->u32 {
    return u32(clamp(floor(dot(weights,values(t+2u))+0.5),0.,16777215.));
}
@fragment
fn visible(inV:ClipVertex)->Hit {
    let t=inV.tri;
    let id=vec2u(inV.clip.xy);
    let pos=id/scale;
    let lo=scene[t+21u];let hi=scene[t+22u];
    if(pos.x<(lo&65535u)||pos.y<(lo>>16u)||pos.x>=(hi&65535u)||pos.y>=(hi>>16u)){discard;}
    let z=sampleDepth(t,barycentric(t,id));
    return Hit(t+1u,f32(z)/16777216.);
}
@group(0) @binding(3) var ids:texture_2d<u32>;
@compute @workgroup_size(8,8)
fn resolve(@builtin(global_invocation_id) id:vec3u){
    let pos=id.xy/scale;
    let lo=bins[5281u];let hi=bins[5282u];
    let clear=pos.x>=(lo&65535u)&&pos.y>=(lo>>16u)&&pos.x<(hi&65535u)&&pos.y<(hi>>16u);
    let winner=textureLoad(ids,vec2i(id.xy),0).x;
    if(winner==0u && !clear){return;}
    let xy=id.y*640u*scale+id.x;
    let dz=xy+337920u*scale*scale;
    var color=select(fb[xy],bins[5283u],clear);
    var depth=select(fb[dz],bins[5284u],clear);
    if(winner!=0u){
        let t=winner-1u;
        let weights=barycentric(t,id.xy);
        let z=sampleDepth(t,weights);
        if(z<=depth){
            let m=drawMaterial(t);
            let q=weights*values(t+3u);
            let uv=vec2f(dot(q,values(t+4u)),dot(q,values(t+5u)))*(1.0/(q.x+q.y+q.z));
            let rgba=vec4f(unpackColor(scene[t+6u]))*weights.x+vec4f(unpackColor(scene[t+13u]))*weights.y+vec4f(unpackColor(scene[t+20u]))*weights.z;
            color=shade(m,uv,vec4i(floor(rgba+vec4f(0.5))),color,t,q,weights,z).x;
            depth=z;
        }
    }
    fb[xy]=color;fb[dz]=depth;
}
