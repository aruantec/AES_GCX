// Whole draws of the guest. The vertex index is the byte address of a vertex in
// the scene, the instance index the address of the draw's parameters. Memory of
// the guest follows the words of the batch in the same buffer.
//
// References: YAGCD, "Vertex Attribute Table", "XF memory" and "Lighting".
@group(0) @binding(1) var<storage,read> frame:array<u32>;
// Color target before the current run, for draws the blend unit cannot do.
@group(0) @binding(3) var previous:texture_2d<f32>;
// Enlarged EFB copies, see detail.rs.
@group(0) @binding(4) var<storage,read> details:array<u32>;

override ENLARGED:bool=false;
fn enlarged()->bool {return ENLARGED;}
fn word(i:u32)->u32 {
    if(ENLARGED && (i&0x20000000u)!=0u){return details[i&0x1fffffffu];}
    return scene[i];
}

struct Placed {
    @builtin(position) @invariant clip:vec4f,
    @location(0) @interpolate(linear) color0:vec4f,
    @location(1) @interpolate(linear) color1:vec4f,
    @location(2) c0:vec3f,
    @location(3) c1:vec3f,
    @location(4) c2:vec3f,
    @location(5) c3:vec3f,
    @location(6) c4:vec3f,
    @location(7) c5:vec3f,
    @location(8) c6:vec3f,
    @location(9) c7:vec3f,
    @location(10) @interpolate(flat) material:u32,
    @location(11) @interpolate(flat) alphaPass:u32,
}
struct Varying {
    @builtin(position) clip:vec4f,
    @location(0) @interpolate(linear) color0:vec4f,
    @location(1) @interpolate(linear) color1:vec4f,
    @location(2) c0:vec3f,
    @location(3) c1:vec3f,
    @location(4) c2:vec3f,
    @location(5) c3:vec3f,
    @location(6) c4:vec3f,
    @location(7) c5:vec3f,
    @location(8) c6:vec3f,
    @location(9) c7:vec3f,
    @location(10) @interpolate(flat) material:u32,
    @location(11) @interpolate(flat) alphaPass:u32,
}
//<vertices>
fn num(i:u32)->f32 {return bitcast<f32>(scene[i]);}
fn xyz(i:u32)->vec3f {return vec3f(num(i),num(i+1u),num(i+2u));}
// Four bytes at any address, the first one on top.
fn big(at:u32)->u32 {
    let i=at>>2u;
    let s=(at&3u)*8u;
    var v=scene[i];
    if(s!=0u){v=(v>>s)|(scene[i+1u]<<(32u-s));}
    return (v<<24u)|((v&0xff00u)<<8u)|((v>>8u)&0xff00u)|(v>>24u);
}
fn component(at:u32,ty:u32,shift:u32)->f32 {
    let v=big(at);
    var n=0.;
    switch ty {
        case 0u:{n=f32(v>>24u);}
        case 1u:{n=f32(bitcast<i32>(v)>>24u);}
        case 2u:{n=f32(v>>16u);}
        case 3u:{n=f32(bitcast<i32>(v)>>16u);}
        default:{return bitcast<f32>(v);}
    }
    return n*bitcast<f32>((127u-shift)<<23u);
}
fn unitSize(ty:u32)->u32 {return select(select(4u,2u,ty<4u),1u,ty<2u);}
// Three words for each attribute: how it is stored, its array and the stride.
fn located(f:u32,i:u32,v:u32)->u32 {
    let w=scene[f+3u*i];
    let at=v+(w>>16u);
    switch(w&3u){
        case 0u:{return 0u;}
        case 1u:{return at;}
        case 2u:{return scene[f+3u*i+1u]+scene[f+3u*i+2u]*(big(at)>>24u);}
        default:{return scene[f+3u*i+1u]+scene[f+3u*i+2u]*(big(at)>>16u);}
    }
}
fn vertexTint(f:u32,i:u32,v:u32)->vec4f {
    let at=located(f,i,v);
    if(at==0u){return vec4f(255.);}
    let c=big(at);
    switch((scene[f+3u*i]>>2u)&7u){
        case 0u:{return vec4f(vec4u((c>>27u)*255u/31u,((c>>21u)&63u)*255u/63u,((c>>16u)&31u)*255u/31u,255u));}
        case 3u:{return vec4f(((vec4u(c)>>vec4u(28u,24u,20u,16u))&vec4u(15u))*17u);}
        case 4u:{
            let n=(vec4u(c)>>vec4u(26u,20u,14u,8u))&vec4u(63u);
            return vec4f((n<<vec4u(2u))|(n>>vec4u(4u)));
        }
        case 5u:{return vec4f((vec4u(c)>>vec4u(24u,16u,8u,0u))&vec4u(255u));}
        default:{return vec4f(vec4u((vec3u(c)>>vec3u(24u,16u,8u))&vec3u(255u),255u));}
    }
}
fn vertexCoord(f:u32,i:u32,v:u32)->vec2f {
    let at=located(f,i,v);
    if(at==0u){return vec2f(0.);}
    let w=scene[f+3u*i];
    let ty=(w>>2u)&7u;
    let shift=(w>>8u)&31u;
    let x=component(at,ty,shift);
    if((w&32u)==0u){return vec2f(x,0.);}
    return vec2f(x,component(at+unitSize(ty),ty,shift));
}
fn rgba(c:u32)->vec4f {return vec4f((vec4u(c)>>vec4u(24u,16u,8u,0u))&vec4u(255u));}
fn row(i:u32,p:vec3f)->f32 {return num(i)*p.x+num(i+1u)*p.y+num(i+2u)*p.z+num(i+3u);}
fn rows(i:u32,p:vec3f)->vec3f {return vec3f(row(i,p),row(i+4u,p),row(i+8u,p));}
fn turned(i:u32,n:vec3f)->vec3f {return vec3f(dot(xyz(i),n),dot(xyz(i+3u),n),dot(xyz(i+6u),n));}
fn unit(v:vec3f)->vec3f {
    let d=dot(v,v);
    if(d>0.){return v*inverseSqrt(d);}
    return v;
}
// Unused terms may hold any bits, so they must not be multiplied.
fn poly(a:vec3f,x:f32,x2:f32)->f32 {
    var p=a.x;
    if(a.y!=0.){p+=a.y*x;}
    if(a.z!=0.){p+=a.z*x2;}
    return p;
}
fn lit(lights:u32,r:u32,id:u32,ctrl:u32,c:vec4f,n:vec3f,eye:vec3f)->vec4f {
    let material=select(rgba(scene[r+12u+id]),c,(ctrl&1u)!=0u);
    if((ctrl&2u)==0u){return material;}
    var sum=select(rgba(scene[r+10u+id]),c,(ctrl&64u)!=0u);
    var mask=((ctrl>>2u)&15u)|((ctrl>>7u)&240u);
    while(mask!=0u){
        let l=lights+16u*countTrailingZeros(mask);
        mask&=mask-1u;
        let delta=xyz(l+10u)-eye;
        let d2=dot(delta,delta);
        if(d2<=0.){continue;}
        let d=sqrt(d2);
        let dir=delta/d;
        let facing=dot(n,dir);
        var weight=1.;
        switch((ctrl>>7u)&3u){
            case 0u:{}
            case 1u:{weight=facing;}
            default:{weight=max(0.,facing);}
        }
        if((ctrl&512u)!=0u){
            let a=xyz(l+4u);
            let b=xyz(l+7u);
            let spot=(ctrl&1024u)!=0u;
            var cone=0.;
            if(any(a.yz!=vec2f(0.)) || (!spot && any(b.yz!=vec2f(0.)))){
                if(spot){cone=max(0.,dot(dir,xyz(l+13u)));}
                else if(facing>0.){cone=max(0.,dot(n,xyz(l+13u)));}
            }
            let fall=poly(b,select(cone,d,spot),select(cone*cone,d2,spot));
            if(fall<=0.){continue;}
            weight*=max(0.,poly(a,cone,cone*cone))/fall;
        }
        sum+=weight*rgba(scene[l+3u]);
    }
    return material*clamp(sum,vec4f(0.),vec4f(255.))/255.;
}
fn channel(lights:u32,r:u32,id:u32,c:vec4f,n:vec3f,eye:vec3f)->vec4f {
    let color=scene[r+14u+id];
    let alpha=scene[r+16u+id];
    let a=lit(lights,r,id,color,c,n,eye);
    if(alpha==color){return a;}
    return vec4f(a.rgb,lit(lights,r,id,alpha,c,n,eye).a);
}
fn whole(c:vec4f)->vec4f {return floor(clamp(c,vec4f(0.),vec4f(255.))+vec4f(0.5));}
// Matrix number 0 is for the position, the others for the coordinates. A vertex
// can start with bytes that replace the common ones.
fn matrixIndex(k:u32,v:u32,own:u32,r:u32)->u32 {
    if(((own>>k)&1u)!=0u){
        return (big(v+countOneBits(own&((1u<<k)-1u)))>>24u)&63u;
    }
    if(k<5u){return (scene[r+24u]>>(6u*k))&63u;}
    return (scene[r+25u]>>(6u*(k-5u)))&63u;
}
@vertex
fn place(@builtin(vertex_index) v:u32,@builtin(instance_index) id:u32)->Placed {
    let p=id&0x7fffffffu;
    let positions=scene[p+1u];
    let normals=scene[p+2u];
    let post=scene[p+3u];
    let lights=scene[p+4u];
    let r=scene[p+5u];
    let f=scene[p+6u];
    let own=scene[f+36u];
    var out:Placed;
    out.material=scene[p];
    out.alphaPass=id>>31u;

    let w0=scene[f];
    let ty=(w0>>2u)&7u;
    let shift=(w0>>8u)&31u;
    let at=located(f,0u,v);
    let step=unitSize(ty);
    var pos=vec3f(component(at,ty,shift),component(at+step,ty,shift),0.);
    if((w0&32u)!=0u){pos.z=component(at+2u*step,ty,shift);}
    var normal=vec3f(0.);
    let start=located(f,1u,v);
    if(start!=0u){
        let nt=(scene[f+3u]>>2u)&7u;
        let ns=unitSize(nt);
        let shrink=select(14u,6u,ns==1u);
        normal=vec3f(component(start,nt,shrink),component(start+ns,nt,shrink),component(start+2u*ns,nt,shrink));
    }
    var color0=vertexTint(f,2u,v);
    var color1=vertexTint(f,3u,v);
    let m=matrixIndex(0u,v,own,r);
    let nm=normals+3u*(m&31u);
    var clip=vec4f(pos,1.);
    if(scene[r+26u]!=0u){
        let eye=rows(positions+4u*m,pos);
        let flat=scene[r+38u]!=0u;
        let w=select(-eye.z,1.,flat);
        let off=select(eye.z,1.,flat);
        let view=vec3f(num(r+32u)*eye.x+num(r+33u)*off,
                       num(r+34u)*eye.y+num(r+35u)*off,
                       num(r+36u)*eye.z+num(r+37u));
        let origin=xyz(r+29u)-vec3f(num(p+7u),num(p+8u),0.);
        clip=vec4f(view*xyz(r+26u)+origin*w,w);
        let channels=scene[r+9u];
        if(channels!=0u){
            let n=unit(turned(nm,normal));
            color0=channel(lights,r,0u,color0,n,eye);
            if(channels>1u){color1=channel(lights,r,1u,color1,n,eye);}
        }
    }
    // Corners of flat shapes that close a gap to their neighbour, see seam.rs.
    let moved=scene[p+9u];
    if(moved!=0u){
        let i=moved+2u*((v-scene[p+10u])/scene[p+11u]);
        clip.x+=num(i);
        clip.y+=num(i+1u);
    }
    // The console clips against the EFB, and so does the host.
    out.clip=vec4f(clip.x/320.-clip.w,clip.w-clip.y/264.,clip.z/16777216.,clip.w);
    out.color0=whole(color0);
    out.color1=whole(color1);

    var coords=array<vec3f,8>(vec3f(0.,0.,1.),vec3f(0.,0.,1.),vec3f(0.,0.,1.),vec3f(0.,0.,1.),
        vec3f(0.,0.,1.),vec3f(0.,0.,1.),vec3f(0.,0.,1.),vec3f(0.,0.,1.));
    let count=min(8u,scene[r+63u]);
    for(var k=0u;k<count;k++){
        let config=scene[r+64u+k];
        let kind=(config>>4u)&7u;
        if(kind==2u){coords[k]=vec3f(color0.rg/255.,1.);continue;}
        if(kind==3u){coords[k]=vec3f(color1.rg/255.,1.);continue;}
        let source=(config>>7u)&31u;
        var a:vec3f;
        if(source==0u){a=pos;}
        else if(source==1u){a=normal;}
        else{
            let own=select(k,source-5u,source>=5u && source<=12u);
            a=vec3f(vertexCoord(f,4u+own,v),1.);
            if(kind!=0u || source<5u || source>12u){coords[k]=a;continue;}
        }
        if(kind!=0u){coords[k]=vec3f(vertexCoord(f,4u+k,v),1.);continue;}
        if((config&4u)==0u){a.z=1.;}
        var stq=rows(positions+4u*matrixIndex(k+1u,v,own,r),a);
        if((config&2u)==0u){stq.z=1.;}
        if((scene[r+18u]&1u)!=0u){
            let dual=scene[r+80u+k];
            if((dual&256u)!=0u){stq=unit(stq);}
            stq=rows(post+4u*(dual&63u),stq);
        }
        if(stq.z==0.){stq.z=1.;}
        coords[k]=stq;
    }
    out.c0=coords[0];out.c1=coords[1];out.c2=coords[2];out.c3=coords[3];
    out.c4=coords[4];out.c5=coords[5];out.c6=coords[6];out.c7=coords[7];
    return out;
}
//</vertices>

// Texture coordinates of the sample and their steps to the next column and row.
var<private> st:array<vec2f,8>;
var<private> across:array<vec2f,8>;
var<private> down:array<vec2f,8>;
var<private> second:vec4i;
//<general>
fn prepare(v:Varying) {
    var c=array<vec3f,8>(v.c0,v.c1,v.c2,v.c3,v.c4,v.c5,v.c6,v.c7);
    for(var k=0u;k<8u;k++){
        st[k]=c[k].xy/c[k].z;
        across[k]=dpdx(st[k]);
        down[k]=dpdy(st[k]);
    }
}
//</general>
fn coordOf(m:u32,o:u32)->u32 {
    return ((code(m,o+3u)>>24u)&3u)|select(0u,4u,(code(m,o)&0x4000000u)!=0u);
}
fn stageUV(m:u32,o:u32,uv:vec2f,t:u32,q:vec3f,projective:bool)->vec2f {return st[coordOf(m,o)];}
// Level of detail in 1/32 steps. Bit 31 marks magnification.
fn detail(m:u32,o:u32,uv:vec2f,t:u32,q:vec3f,projective:bool)->u32 {
    let k=coordOf(m,o);
    let su=scene[m+o+6u];
    let rho=max(abs(across[k]),abs(down[k]))*vec2f(f32((su&65535u)+1u),f32((su>>16u)+1u));
    let limits=scene[m+o+7u];
    let bias=bitcast<i32>(limits<<8u)>>24u;
    let level=i32(bitcast<u32>(max(rho.x,rho.y))>>18u)-4064+bias;
    let lo=(limits&255u)<<1u;let hi=((limits>>8u)&255u)<<1u;
    return min(max(u32(max(level,0)),lo),hi)|select(0u,0x80000000u,level<=0);
}
fn secondColor(s:Sample)->vec4i {return second;}

struct Surface { color:vec4i, z:u32, material:u32 }
fn surface(v:Varying)->Surface {
    density=frame[0];
    prepare(v);
    second=vec4i(floor(v.color1+vec4f(0.5)));
    let m=v.material;
    let flags=code(m,5u);
    var z=u32(clamp(floor(v.clip.z*16777216.+0.5),0.,16777215.));
    let uv=st[0];
    //<depth>
    if((flags&0xc00u)!=0u && code(m,7u)!=0u){z=textureDepth(m,uv,0u,vec3f(0.),z);}
    //</depth>
    let s=combine(m,flags,uv,vec4i(floor(v.color0+vec4f(0.5))),0u,vec3f(0.),vec3f(0.),z);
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
    if((mode&0x1000000u)!=0u && ((mode&0x10000001u)!=1u || v.alphaPass!=0u)){color.w=i32((mode>>16u)&255u);}
    return vec4f(color)/255.;
}
@fragment
fn paint(v:Varying)->@location(0) vec4f {return output(v,surface(v));}
@fragment
fn paintDepth(v:Varying)->Deep {
    let s=surface(v);
    return Deep(output(v,s),f32(s.z)/16777216.);
}
fn before(at:vec4f)->u32 {
    let c=vec4u(textureLoad(previous,vec2i(at.xy),0)*255.+vec4f(0.5));
    return c.w<<24u|c.x<<16u|c.y<<8u|c.z;
}
fn unpacked(c:u32)->vec4f {return vec4f((vec4u(c)>>vec4u(16u,8u,0u,24u))&vec4u(255u))/255.;}
// Everything the fixed functions cannot do. These pipelines don't cull either.
fn composed(v:Varying,s:Surface,front:bool)->vec4f {
    let mode=scene[s.material+4u];
    let cull=(mode>>26u)&3u;
    if(cull==3u || cull==select(2u,1u,front)){discard;}
    return unpacked(blend(mode,s.color,before(v.clip)));
}
@fragment
fn compose(v:Varying,@builtin(front_facing) front:bool)->@location(0) vec4f {
    return composed(v,surface(v),front);
}
@fragment
fn composeDepth(v:Varying,@builtin(front_facing) front:bool)->Deep {
    let s=surface(v);
    return Deep(composed(v,s,front),f32(s.z)/16777216.);
}
//<general>
struct Sheet { @builtin(position) clip:vec4f, @location(0) @interpolate(flat) color:u32 }
// Color and depth of a clear are the two words at the instance index.
@vertex
fn wholeTarget(@builtin(vertex_index) i:u32,@builtin(instance_index) p:u32)->Sheet {
    let z=f32(scene[p+1u]&0xffffffu)/16777216.;
    return Sheet(vec4f(f32(i&1u)*4.-1.,f32(i>>1u)*4.-1.,z,1.),scene[p]);
}
@fragment
fn wipe(s:Sheet)->@location(0) vec4f {return unpacked(s.color);}
// The planes of a state, bound as the scene.
@fragment
fn expand(s:Sheet)->Deep {
    let pos=vec2u(s.clip.xy)/frame[0];
    let i=pos.y*640u+pos.x;
    return Deep(unpacked(scene[i]),f32(scene[i+337920u])/16777216.);
}
// Both color formats share one 24-bit cell. A change of the format reads the
// stored bits in the other one.
@fragment
fn asEight(s:Sheet)->@location(0) vec4f {return unpacked(asRgb8(before(s.clip)));}
@fragment
fn asSix(s:Sheet)->@location(0) vec4f {return unpacked(asRgba6(before(s.clip)));}
//</general>
