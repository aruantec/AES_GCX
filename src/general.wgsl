// The parts of raster.wgsl which specialized shaders replace, see shape.rs.
// Here every word of a draw program is read while drawing.
fn code(m:u32,w:u32)->u32 {return scene[m+w];}
fn stages(m:u32,p:ptr<function,Tev>,s:Sample) {
    let count=scene[m+7u];
    for(var i=0u;i<count;i++){stage(m,i,p,s);}
}
fn taps(base:u32,desc:u32,mode:u32,width:u32,x:vec2u,y:vec2u,frac:vec2i)->vec4i {
    var sum=vec4i(0);
    for(var i=0u;i<4u;i++){
        let odd=vec2u(i&1u,i>>1u)!=vec2u(0u);
        let tap=sampleTexel(base,desc,mode,width,select(x.x,x.y,odd.x),select(y.x,y.y,odd.y));
        let w=select(vec2i(128)-frac,frac,odd);
        sum+=tap*(w.x*w.y);
    }
    return sum;
}
