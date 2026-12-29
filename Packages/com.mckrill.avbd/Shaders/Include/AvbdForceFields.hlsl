#define AVBD_MAX_FORCE_FIELDS 16

#define AVBD_FORCE_NONE 0
#define AVBD_FORCE_CONSTANT 1
#define AVBD_FORCE_GRAVITY_SCALE 2
#define AVBD_FORCE_DRAG 3
#define AVBD_FORCE_WING 4
#define AVBD_FORCE_SPRING 5

#define AVBD_FORCE_FIXED_POINT 1024

#define AVBD_FORCE_FLAG_BODY_SPACE 1

struct ForceFieldRecord
{
    float4 value;
    float4 axis;
    float4 coefficients;
    uint4  ident;
};

