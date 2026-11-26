////////////////////////////////
// Entry point: "main" (comp) //
////////////////////////////////
#version 460
layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

void main()
{
    ivec2 _18 = ivec2(1, 2);
    vec2 _20 = vec2(0.0);
    _20 = mix(vec2(1.0, 0.0), vec2(0.0, 1.0), bvec2(_18.x < _18.y));
}


////////////////////////////////////
// Entry point: "literals" (frag) //
////////////////////////////////////
#version 460

layout(location = 0) in vec4 _38;
layout(location = 1) in float _41;
layout(location = 0) out vec4 _44;

void main()
{
    _44 = vec4(dot(vec4(lessThanEqual(_38, vec4(_41))), vec4(1.0)), mix(vec2(0.0), vec2(0.5), greaterThanEqual(_38.xy, vec2(_41))), 1.0);
}

