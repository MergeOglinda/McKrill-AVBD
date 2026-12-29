#ifndef MCKRILL_AVBD_BODY_RECORDS_INCLUDED
#define MCKRILL_AVBD_BODY_RECORDS_INCLUDED

#include "Packages/com.mckrill.avbd/Shaders/Include/AvbdCommon.hlsl"

#define AVBD_BODY_FLAG_FREE      (1u << 0)
#define AVBD_BODY_FLAG_KINEMATIC (1u << 1)
#define AVBD_BODY_FLAG_ASLEEP    (1u << 2)
#define AVBD_BODY_FLAG_DRIVEN    (1u << 3)
#define AVBD_BODY_FLAG_WAKE      (1u << 4)
#define AVBD_BODY_FLAG_NO_BROADPHASE (1u << 5)

#define AVBD_BODY_FLAGS_MASK 0x00FFFFFFu
#define AVBD_BODY_KIND_SHIFT 24

#define AVBD_KIND_BOX    0u
#define AVBD_KIND_SPHERE 1u
#define AVBD_KIND_HEIGHTFIELD 2u

uint AvbdBodyKind(uint flagsWord)
{
    return flagsWord >> AVBD_BODY_KIND_SHIFT;
}

struct BodyStateRecord
{
    float4 position;
    float4 rotation;
    float4 startPosition;
    float4 startRotation;
};

struct BodyPoseRecord
{
    float4 position;
    float4 rotation;
};

struct BodyInertialRecord
{
    float4 position;
    float4 rotation;
};

struct BodyMassRecord
{
    float4 momentMass;
};

struct BodyMotionRecord
{
    float4 linearVel;
    float4 angularVel;
    float4 prevLinearVel;
};

struct BodyShapeRecord
{
    float4 sizeFriction;
};

struct BodyMetaRecord
{
    uint4 ident;
    uint4 state;
};

struct BodyRangeRecord
{
    uint4 range;
};

struct BodySolveRecord
{
    float4 momentMass;
    uint4 info;
};

bool AvbdIsSolved(uint flagsWord, float mass)
{
    return (flagsWord & (AVBD_BODY_FLAG_FREE | AVBD_BODY_FLAG_KINEMATIC | AVBD_BODY_FLAG_ASLEEP)) == 0u && mass > 0.0;
}

uint AvbdFreeFlagsWord(uint kindBits)
{
    return (kindBits & ~AVBD_BODY_FLAGS_MASK) | AVBD_BODY_FLAG_FREE;
}

#endif
