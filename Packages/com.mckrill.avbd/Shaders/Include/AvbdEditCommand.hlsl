#ifndef MCKRILL_AVBD_EDIT_COMMAND_INCLUDED
#define MCKRILL_AVBD_EDIT_COMMAND_INCLUDED

#include "Packages/com.mckrill.avbd/Shaders/Include/AvbdCommon.hlsl"

#define AVBD_EDIT_SPAWN  1u
#define AVBD_EDIT_REMOVE 2u
#define AVBD_EDIT_SET    3u

#define AVBD_EDIT_FIELD_POSE       (1u << 0)
#define AVBD_EDIT_FIELD_VELOCITY   (1u << 1)
#define AVBD_EDIT_FIELD_SHAPE      (1u << 2)
#define AVBD_EDIT_FIELD_FRICTION   (1u << 3)
#define AVBD_EDIT_FIELD_GROUPMASK  (1u << 4)
#define AVBD_EDIT_FIELD_APPEARANCE (1u << 5)
#define AVBD_EDIT_FIELD_KINEMATIC  (1u << 6)
#define AVBD_EDIT_FIELD_WAKE       (1u << 7)

struct EditCommand
{
    uint4  header;
    float4 position;
    float4 rotation;
    float4 linearVel;
    float4 angularVel;
    float4 momentMass;
    float4 sizeFriction;
    uint4  meta;
};

#endif
