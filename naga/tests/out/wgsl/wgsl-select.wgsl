@compute @workgroup_size(1, 1, 1) 
fn main() {
    var x0_: vec2<i32> = vec2<i32>(1i, 2i);
    var i1_: vec2<f32>;

    let _e12 = x0_.x;
    let _e14 = x0_.y;
    i1_ = select(vec2<f32>(1f, 0f), vec2<f32>(0f, 1f), (_e12 < _e14));
    return;
}

@fragment 
fn literals(@location(0) labels: vec4<f32>, @location(1) x: f32) -> @location(0) vec4<f32> {
    let n = dot(select(vec4(0f), vec4(1f), (labels <= vec4(x))), vec4(1f));
    let edge = select(vec2(0f), vec2(0.5f), (labels.xy >= vec2(x)));
    return vec4<f32>(n, edge, 1f);
}
