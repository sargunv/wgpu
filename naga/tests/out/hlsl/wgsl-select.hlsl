struct FragmentInput_literals {
    float4 labels_1 : LOC0;
    float x_1 : LOC1;
};

[numthreads(1, 1, 1)]
void main()
{
    int2 x0_ = int2(int(1), int(2));
    float2 i1_ = (float2)0;

    int _e12 = x0_.x;
    int _e14 = x0_.y;
    i1_ = ((_e12 < _e14) ? float2(0.0f, 1.0f) : float2(1.0f, 0.0f));
    return;
}

float4 literals(FragmentInput_literals fragmentinput_literals) : SV_Target0
{
    float4 labels = fragmentinput_literals.labels_1;
    float x = fragmentinput_literals.x_1;
    float n = dot(((labels <= (x).xxxx) ? (1.0f).xxxx : (0.0f).xxxx), (1.0f).xxxx);
    float2 edge = ((labels.xy >= (x).xx) ? (0.5f).xx : (0.0f).xx);
    return float4(n, edge, 1.0f);
}
