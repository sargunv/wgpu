#version 310 es

precision highp float;
precision highp int;

layout(location = 0) smooth in vec4 _vs2fs_location0;
layout(location = 1) smooth in float _vs2fs_location1;
layout(location = 0) out vec4 _fs2p_location0;

void main() {
    vec4 labels = _vs2fs_location0;
    float x = _vs2fs_location1;
    float n = dot(mix(vec4(0.0), vec4(1.0), lessThanEqual(labels, vec4(x))), vec4(1.0));
    vec2 edge = mix(vec2(0.0), vec2(0.5), greaterThanEqual(labels.xy, vec2(x)));
    _fs2p_location0 = vec4(n, edge, 1.0);
    return;
}

