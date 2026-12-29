#ifndef MCKRILL_AVBD_EXPLOSIONS_INCLUDED
#define MCKRILL_AVBD_EXPLOSIONS_INCLUDED

#define AVBD_MAX_EXPLOSIONS 16

#define AVBD_EXPLOSION_KICK 0.25

struct ExplosionRecord
{
    float4 centerRadius;
    float  impulse;
    uint   seed;
    uint   anchorSlot;
    float  padding;
    float4 anchorLocal;
};

uint AvbdExplosionHash(uint x)
{
    uint state = x * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

float3 AvbdExplosionRandom(uint slot, uint seed)
{
    uint h0 = AvbdExplosionHash(slot ^ AvbdExplosionHash(seed));
    uint h1 = AvbdExplosionHash(h0 + 0x9E3779B9u);
    uint h2 = AvbdExplosionHash(h1 + 0x9E3779B9u);
    return float3((float)(h0 >> 9u), (float)(h1 >> 9u), (float)(h2 >> 9u)) * (1.0 / 4194304.0) - 1.0;
}

#endif
