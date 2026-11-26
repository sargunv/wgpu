// language: metal1.0
#include <metal_stdlib>
#include <simd/simd.h>

using metal::uint;


kernel void main_(
) {
    metal::int2 x0_ = metal::int2(1, 2);
    metal::float2 i1_ = {};
    int _e12 = x0_.x;
    int _e14 = x0_.y;
    i1_ = (_e12 < _e14) ? metal::float2(0.0, 1.0) : metal::float2(1.0, 0.0);
    return;
}


struct literalsInput {
    metal::float4 labels [[user(loc0), center_perspective]];
    float x [[user(loc1), center_perspective]];
};
struct literalsOutput {
    metal::float4 member_1 [[color(0)]];
};
fragment literalsOutput literals(
  literalsInput varyings_1 [[stage_in]]
) {
    const auto labels = varyings_1.labels;
    const auto x = varyings_1.x;
    float n = metal::dot(metal::select(metal::float4(0.0), metal::float4(1.0), labels <= metal::float4(x)), metal::float4(1.0));
    metal::float2 edge = metal::select(metal::float2(0.0), metal::float2(0.5), labels.xy >= metal::float2(x));
    return literalsOutput { metal::float4(n, edge, 1.0) };
}
