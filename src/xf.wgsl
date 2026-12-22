// Input addresses are word offsets. Each invocation owns one raster endpoint.
@group(0) @binding(0) var<storage, read> data:array<u32>;
@group(0) @binding(1) var<storage, read_write> scene:array<u32>;
fn f(i:u32)->f32 {return bitcast<f32>(data[i]);}
fn xyz(i:u32)->vec3f {return vec3f(f(i),f(i+1),f(i+2));}
fn rgba(c:u32)->vec4f {return vec4f(vec4u(c>>24,(c>>16)&255,(c>>8)&255,c&255));}
fn pack(c:vec4f)->u32 {
    let clamped=clamp(c,vec4f(0),vec4f(255));
    let whole=floor(clamped);
    let v=vec4u(whole)+select(vec4u(0),vec4u(1),clamped-whole>=vec4f(0.5));
    return (v.r<<24)|(v.g<<16)|(v.b<<8)|v.a;
}
fn row(i:u32,p:vec3f)->f32 {
    return f(i)*p.x+f(i+1)*p.y+f(i+2)*p.z+f(i+3);
}
fn rows(i:u32,p:vec3f)->vec3f {
    return vec3f(row(i,p),row(i+4,p),row(i+8,p));
}
// Preserve the two binary32 rounding steps in 1/sqrt(x). Adapters
// may lower that expression to one approximate reciprocal square root.
// The residual in units of the 48-bit significand product is small:
// wrapping low-word arithmetic suffices for normalized inputs.
fn mantissa(bits:u32)->u32 {return (bits&0x7fffffu)|0x800000u;}
fn roundedRoot(d:f32)->f32 {
    let root=sqrt(d);
    let x=bitcast<u32>(d);
    let b=bitcast<u32>(root);
    if x<0x800000u || x>=0x7f800000u {return root;}
    let m=mantissa(b);
    let shift=(x>>23u)+150u-2u*(b>>23u);
    let error=bitcast<i32>((mantissa(x)<<shift)-m*m);
    let lower=select(i32(m),i32(m>>1u),m==0x800000u);
    let up=select(0u,1u,error>i32(m));
    let down=select(0u,1u,error <= -lower);
    return bitcast<f32>(b+up-down);
}
fn reciprocal(x:f32)->f32 {
    let inv=1.0/x;
    let a=bitcast<u32>(x);
    let b=bitcast<u32>(inv);
    if a<0x800000u || a>=0x7e800000u {return inv;}
    let m=mantissa(a);
    let error=bitcast<i32>(0u-2u*m*mantissa(b));
    let up=select(0u,1u,error>i32(m));
    let down=select(0u,1u,error< -i32(m));
    return bitcast<f32>(b+up-down);
}
fn dot3(a:vec3f,b:vec3f)->f32 {
    let v=select(vec3f(0),a*b,(a*b)!=vec3f(0));
    return (v.x+v.y)+v.z;
}
fn unit(v:vec3f)->vec3f {
    let d=dot3(v,v);
    if d>0.0 {return v*(reciprocal(roundedRoot(d)));}
    return v;
}
fn poly(a:vec3f,x:f32,x2:f32)->f32 {
    var p=a.x;
    if a.y!=0.0 {p+=a.y*x;}
    if a.z!=0.0 {p+=a.z*x2;}
    return p;
}
fn lit(s:u32,id:u32,ctrl:u32,c:vec4f,n:vec3f,eye:vec3f)->vec4f {
    let reg=s+128u;
    let mat=select(rgba(data[reg+12+id]),c,(ctrl&1)!=0);
    if (ctrl&2)==0 {return mat;}
    var light=select(rgba(data[reg+10+id]),c,(ctrl&64)!=0);
    var mask=((ctrl>>2)&15)|((ctrl>>7)&240);
    while mask!=0 {
        let l=s+16*countTrailingZeros(mask);
        mask&=mask-1;
        let delta=xyz(l+10)-eye;
        let d2=dot3(delta,delta);
        if d2<=0.0 {continue;}
        let d=roundedRoot(d2);
        let dir=delta*reciprocal(d);
        let cosv=dot3(n,dir);
        var weight=1.0;
        switch ((ctrl>>7)&3) {
            case 0u: {}
            case 1u: {weight=cosv;}
            default: {weight=max(0.0,cosv);}
        }
        if (ctrl&512)!=0 {
            let a=xyz(l+4);
            let b=xyz(l+7);
            let spot=(ctrl&1024)!=0;
            var cone=0.0;
            if any(a.yz!=vec2f(0)) || (!spot && any(b.yz!=vec2f(0))) {
                if spot {cone=max(0.0,dot3(dir,xyz(l+13)));}
                else if cosv>0.0 {cone=max(0.0,dot3(n,xyz(l+13)));}
            }
            let att=poly(b,select(cone,d,spot),select(cone*cone,d2,spot));
            if att<=0.0 {continue;}
            weight*=max(0.0,poly(a,cone,cone*cone))/att;
        }
        let term=weight*rgba(data[l+3]);light+=select(vec4f(0),term,term!=vec4f(0));
    }
    return mat*clamp(light,vec4f(0),vec4f(255))/255.0;
}
fn shade(s:u32,id:u32,c:vec4f,n:vec3f,eye:vec3f)->u32 {
    let ctrl=data[s+128+14+id];
    let alpha=data[s+128+16+id];
    let color=lit(s,id,ctrl,c,n,eye);
    if alpha==ctrl {return pack(color);}
    return pack(vec4f(color.rgb,lit(s,id,alpha,c,n,eye).a));
}
// Compact stream for lighting without recomputing clipping, depth or ST.
@compute @workgroup_size(64)
fn lighting(@builtin(global_invocation_id) tid:vec3u) {
    if tid.x>=data[1] {return;}
    let job=data[0]+4*(tid.x/3);
    let j=tid.x%3;
    let v=data[job+j+1];
    let s=data[v]&0xffffff;
    let nm=s+3*(data[v]>>24);
    let normal=xyz(v+4);
    let n=unit(vec3f(dot3(xyz(nm),normal),dot3(xyz(nm+3),normal),dot3(xyz(nm+6),normal)));
    let color=rgba(data[v+7]);
    scene[data[job]+j*7+6]=shade(s+104,0,color,n,xyz(v+1));
}
fn texgen(s:u32,v:u32,k:u32,idx:u32,p:vec3f,n:vec3f)->vec2f {
    let config=data[s+760+64+k];
    let source=(config>>7)&31;
    let tex=source>=5 && source<=8;
    let i=v+9+2*select(k,source-5,tex);
    let uv=vec2f(f(i),f(i+1));
    if (config&112)!=0 || (!tex && source>1) {return uv;}
    var a=select(p,vec3f(uv,1.0),tex);
    if source==1 {
        let nm=s+264+3*(data[v+17]&31);
        a=vec3f(dot3(xyz(nm),n),dot3(xyz(nm+3),n),dot3(xyz(nm+6),n));
    }
    if (config&4)==0 {a.z=1.0;}
    var stq=rows(s+4*idx,a);
    if (config&2)==0 {stq.z=1.0;}
    if (data[s+760+18]&1)!=0 {
        let dual=data[s+760+80+k];
        if (dual&256)!=0 {stq=unit(stq);}
        stq=rows(s+368+4*(dual&63),stq);
    }
    if stq.z==0.0 {return stq.xy;}
    return stq.xy/stq.z;
}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) tid:vec3u) {
    if tid.x>=data[1] {return;}
    let job=data[0]+4*(tid.x/3);
    let j=tid.x%3;
    let t=data[job];
    let dst=t+j*7;
    let v=data[job+j+1];
    let s=data[v];
    let r=s+760;
    let pos=xyz(v+1);
    let normal=xyz(v+4);
    let matrices=data[v+17];
    let m=matrices&63;
    let ext=(scene[scene[t+23]+5]>>31)!=0;
    var c=data[v+7];
    var c1=0u;
    if data[r+26]!=0 {
        let eye=rows(s+m*4,pos);
        let ortho=data[r+38]!=0;
        let w=select(-eye.z,1.0,ortho);
        let off=select(eye.z,1.0,ortho);
        let clip=vec3f(f(r+32)*eye.x+f(r+33)*off,
                       f(r+34)*eye.y+f(r+35)*off,
                       f(r+36)*eye.z+f(r+37));
        let win=clip*xyz(r+26)+(xyz(r+29)-vec3f(342,342,0))*w;
        let iw=1.0/w;
        // The host bins on an exact 1/16-pixel grid. Retain the host
        // endpoint at a rounding boundary if the adapter contracts a MAD.
        let xy=vec2u(clamp(floor(win.xy*iw*16.0+vec2f(0.5)),vec2f(0),vec2f(10240,8448)));
        if xy.x==(scene[dst]&65535) && xy.y==(scene[dst+1]&65535) {
            scene[dst+2]=bitcast<u32>(clamp(win.z*iw,0.0,16777215.0));
            scene[dst+3]=bitcast<u32>(iw);
        }
        if data[r+9]>0 {
            let nm=s+264+3*(m&31);
            let n=unit(vec3f(dot3(xyz(nm),normal),dot3(xyz(nm+3),normal),dot3(xyz(nm+6),normal)));
            c=shade(s+632,0,rgba(c),n,eye);
            if data[r+9]>1 {c1=shade(s+632,1,rgba(data[v+8]),n,eye);}
        }
    }
    scene[dst+6]=c;
    if ext {scene[dst+30]=c1;}
    let count=min(4u,data[r+63]);
    for(var k=0u;k<count;k++) {
        if k!=0 && !ext {break;}
        let uv=texgen(s,v,k,(matrices>>(6*(k+1)))&63,pos,normal);
        let at=dst+select(22+2*k,4u,k==0);
        scene[at]=bitcast<u32>(uv.x);
        scene[at+1]=bitcast<u32>(uv.y);
    }
}
