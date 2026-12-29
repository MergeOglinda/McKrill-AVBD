#ifndef MCKRILL_AVBD_QUATERNION_INCLUDED
#define MCKRILL_AVBD_QUATERNION_INCLUDED

float4 AvbdQuatMul(float4 a, float4 b)
{
    return float4(a.w * b.xyz + b.w * a.xyz + cross(a.xyz, b.xyz),
                  a.w * b.w - dot(a.xyz, b.xyz));
}

float4 AvbdIntegrateAngular(float4 q, float3 dw)
{
    float4 r = q + 0.5 * AvbdQuatMul(float4(dw, 0.0), q);
    return normalize(r);
}

float4 AvbdQuatInverse(float4 q)
{
    return float4(-q.xyz, q.w) / dot(q, q);
}

float3 AvbdQuatRotate(float4 q, float3 v)
{
    float3 u = q.xyz;
    float3 t = cross(u, v) * 2.0;
    return v + t * q.w + cross(u, t);
}

float3 AvbdQuatDifference(float4 a, float4 b)
{
    return AvbdQuatMul(a, AvbdQuatInverse(b)).xyz * 2.0;
}

float4 AvbdQuatConjugate(float4 q)
{
    return float4(-q.xyz, q.w);
}

#endif
