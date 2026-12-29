const LINEAR:bool=false;
fn overlay_rgb(rgb:vec3<f32>)->vec3<f32> {
 if !LINEAR {return rgb;}
 let linear=select(pow((rgb+vec3(0.055))/1.055,vec3(2.4)),rgb/12.92,rgb<=vec3(0.04045))*203.0;
 if screen.primaries==9u {
  return mat3x3(vec3(0.6274039,0.0690973,0.0163914),vec3(0.3292830,0.9195404,0.0880133),vec3(0.0433131,0.0113623,0.8955953))*linear;
 }
 return linear;
}
// `kinds`: bit k set draws the items of kind k (see the fragment shader); the others collapse.
struct Screen {
    width: f32, height: f32, radius: f32, shadow: f32,
    primaries: u32, kinds: u32,
    hud_alpha: f32, hud_dy: f32,
    panel_alpha: f32, panel_dy: f32,
    notice_alpha: f32, notice_dy: f32,
}
var<immediate> screen: Screen;
fn layer_alpha(q: u32) -> f32 {
    let layer = (words[q+7u] >> 24u) & 3u;
    if layer == 1u { return screen.hud_alpha; }
    if layer == 2u { return screen.panel_alpha; }
    if layer == 3u { return screen.notice_alpha; }
    return 1.0;
}
fn layer_dy(q: u32) -> f32 {
    let layer = (words[q+7u] >> 24u) & 3u;
    if layer == 1u { return screen.hud_dy; }
    if layer == 2u { return screen.panel_dy; }
    if layer == 3u { return screen.notice_dy; }
    return 0.0;
}
@group(0) @binding(0) var<storage, read> words: array<u32>;
struct Vertex { @builtin(position) position: vec4<f32>, @location(0) local: vec2<f32>, @location(1) @interpolate(flat) quad: u32 }
@vertex
fn vertex(@builtin(vertex_index) vertex: u32, @builtin(instance_index) instance: u32) -> Vertex {
    let corners = array(vec2(0.0,0.0),vec2(1.0,0.0),vec2(0.0,1.0),vec2(0.0,1.0),vec2(1.0,0.0),vec2(1.0,1.0));
    let q = 2u+instance*8u;
    let size = vec2(f32(words[q+2u]),f32(words[q+3u]));
    let local = corners[vertex]*size;
    let layer = (words[q+7u] >> 24u) & 3u;
    let la = layer_alpha(q);
    var dy = layer_dy(q);
    if layer == 1u && f32(bitcast<i32>(words[q+1u])) + size.y * 0.5 < screen.height * 0.45 { dy = -dy; }
    if size.y >= screen.height * 0.9 { dy = 0.0; }
    let pixel = vec2(f32(bitcast<i32>(words[q])),f32(bitcast<i32>(words[q+1u]))+dy)+local;
    var out: Vertex;
    out.position = vec4(pixel.x/screen.width*2.0-1.0,1.0-pixel.y/screen.height*2.0,0.0,1.0);
    if ((screen.kinds >> min(words[q+7u] & 255u,31u)) & 1u) == 0u || la <= 0.001 { out.position = vec4(-2.0,-2.0,0.0,1.0); }
    out.local = local; out.quad = q; return out;
}
// The item's RGBA word at `at` (for pictures, where word 5 is the atlas strip offset).
fn texel_rgba(q: u32, at: vec2<i32>) -> u32 {
    let atlas = 2u+words[1u]*8u;
    let strip = words[0u] >> 2u;
    return words[atlas+words[q+5u]*strip+u32(at.y)*words[0u]+words[q+4u]+u32(at.x)];
}
fn coverage(q: u32, at: vec2<i32>) -> f32 {
    let w = i32(words[q+2u]); let h = i32(words[q+3u]);
    if at.x < 0 || at.y < 0 || at.x >= w || at.y >= h { return 0.0; }
    let atlas = 2u+words[1u]*8u;
    let strip = words[0u] >> 2u;
    let ax = words[q+4u]+u32(at.x); let ay = words[q+5u]+u32(at.y);
    let word = words[atlas+ay*strip+(ax >> 2u)];
    return f32((word >> ((ax & 3u) * 8u)) & 255u)/255.0;
}
fn unpack(color: u32) -> vec4<f32> {
    return vec4(f32(color & 255u),f32((color >> 8u) & 255u),f32((color >> 16u) & 255u),f32(color >> 24u))/255.0;
}
// Coverage of a rounded rectangle at a pixel center, from its signed distance, with a one-pixel
// antialiased edge. `ui::draw::rounded_coverage` mirrors this for the unit tests.
fn rounded(local: vec2<f32>, size: vec2<f32>, radius: f32) -> f32 {
    return clamp(0.5-rounded_distance(local,size,radius),0.0,1.0);
}
fn rounded_distance(local: vec2<f32>, size: vec2<f32>, radius: f32) -> f32 {
    let r = min(radius,min(size.x,size.y)*0.5);
    let d = abs(local-size*0.5)-(size*0.5-vec2(r));
    return length(max(d,vec2(0.0)))+min(max(d.x,d.y),0.0)-r;
}
// Kind 2: rounded rectangle filled with a two-stop gradient (premultiplied, like CSS), times a
// second alpha ramp across the gradient. Word 4 holds the second color; word 5 the radius in
// 1/16 px, the direction (bit 16: horizontal) and, from bit 22, the stroke in 1/16 px of an
// outline drawn inside the edge (0 fills); word 7 the two mask alphas.
fn ign_dither(pos: vec2<f32>) -> f32 {
    return (fract(52.9829189 * fract(dot(pos, vec2(0.06711056, 0.00583715)))) - 0.5) / 255.0;
}
fn shape(q: u32, local: vec2<f32>, screen_pos: vec2<f32>) -> vec4<f32> {
    let size = vec2(f32(words[q+2u]),f32(words[q+3u]));
    let flags = words[q+5u];
    let a = unpack(words[q+6u]); let b = unpack(words[q+4u]);
    let horizontal = (flags & 65536u) != 0u;
    let smooth_curve = (flags & 131072u) != 0u;
    let radial_corner = (flags & 262144u) != 0u;
    var along = clamp(select(local.y/size.y,local.x/size.x,horizontal),0.0,1.0);
    var across = clamp(select(local.x/size.x,local.y/size.y,horizontal),0.0,1.0);
    if smooth_curve {
        along = along * along * (3.0 - 2.0 * along);
        across = across * across * (3.0 - 2.0 * across);
    }
    let premultiplied = mix(vec4(a.rgb*a.a,a.a),vec4(b.rgb*b.a,b.a),along);
    var ramp = mix(f32((words[q+7u] >> 8u) & 255u),f32((words[q+7u] >> 16u) & 255u),across)/255.0;
    if radial_corner {
        let corner = (flags >> 19u) & 3u;
        let origin = vec2(select(0.0, size.x, (corner & 1u) != 0u), select(0.0, size.y, (corner & 2u) != 0u));
        let d = length((local - origin) / max(size, vec2(1.0)));
        let falloff = clamp(1.0 - d, 0.0, 1.0);
        ramp = falloff * falloff * (3.0 - 2.0 * falloff);
    }
    let radius = f32(flags & 65535u)/16.0;
    var cover = rounded(local,size,radius);
    let stroke = f32(flags >> 22u)/16.0;
    if stroke > 0.0 { cover -= clamp(0.5-stroke-rounded_distance(local,size,radius),0.0,1.0); }
    let base_alpha = premultiplied.a*ramp*cover;
    let alpha = select(base_alpha, clamp(base_alpha + ign_dither(screen_pos), 0.0, 1.0), base_alpha > 0.0 && base_alpha < 1.0 && !LINEAR);
    if premultiplied.a <= 0.0 { return vec4(0.0); }
    return vec4(overlay_rgb(premultiplied.rgb/premultiplied.a)*alpha,alpha);
}
@fragment
fn fragment(input: Vertex) -> @location(0) vec4<f32> {
    let q = input.quad; let color = words[q+6u];
    let ink = vec3(f32(color & 255u),f32((color >> 8u) & 255u),f32((color >> 16u) & 255u))/255.0;
    let opacity = f32(color >> 24u)/255.0;
    // Word 7, low byte: 0 subtitle glyph (outline and shadow), 1 solid quad, 2 shape,
    // 3 interface glyph or icon (coverage only; byte 1 = optional dark drop-shadow alpha),
    // 4 picture (straight RGBA atlas words, its corner radius in the second byte of word 7),
    // 5 shade: a black shape drawn before the subtitles, so they stay bright over it.
    let kind = words[q+7u] & 255u;
    let la = layer_alpha(q);
    if kind == 1u { return vec4(overlay_rgb(ink)*opacity,opacity) * la; }
    if kind == 2u { return shape(q,input.local,input.position.xy) * la; }
    if kind == 5u {
        let a = shape(q,input.local,input.position.xy).a * la;
        // On the linear SDR canvas, darken as much as the same opacity does over encoded sRGB.
        return vec4(0.0,0.0,0.0,select(a,1.0-pow(1.0-a,2.2),LINEAR && screen.primaries != 9u));
    }
    if kind == 4u {
        let size = vec2(f32(words[q+2u]),f32(words[q+3u]));
        let c = unpack(texel_rgba(q,vec2<i32>(input.local)));
        let a = c.a*opacity*rounded(input.local,size,f32((words[q+7u] >> 8u) & 255u));
        return vec4(overlay_rgb(c.rgb)*a,a) * la;
    }
    let at = vec2<i32>(input.local);
    let alpha = coverage(q,at)*opacity;
    if kind == 3u {
        let sh = f32((words[q+7u] >> 8u) & 255u)/255.0;
        if sh > 0.0 {
            let sh_a = coverage(q,at-vec2(1,1))*sh*opacity;
            let out_a = alpha + sh_a * (1.0 - alpha);
            return vec4(overlay_rgb(ink)*alpha,out_a) * la;
        }
        return vec4(overlay_rgb(ink)*alpha,alpha) * la;
    }
    var outline = 0.0;
    let radius = i32(ceil(screen.radius));
    for (var y = -radius; y <= radius; y++) { for (var x = -radius; x <= radius; x++) {
        if f32(x*x+y*y) <= screen.radius*screen.radius+0.5 { outline = max(outline,coverage(q,at+vec2(x,y))); }
    } }
    let shadow = coverage(q,at-vec2(i32(round(screen.shadow))))*0.75;
    let total = max(alpha,max(outline*0.9,shadow));
    return vec4(overlay_rgb(ink)*alpha,total) * la;
}
