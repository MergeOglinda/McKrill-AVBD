#ifndef MCKRILL_AVBD_INDIRECT_INCLUDED
#define MCKRILL_AVBD_INDIRECT_INCLUDED

#include "Packages/com.mckrill.avbd/Shaders/Include/AvbdCommon.hlsl"

#define AVBD_INDIRECT_ARGS_STRIDE 12
#define AVBD_INDIRECT_ROW_GROUPS  65535u

uint3 AvbdIndirectGroups(uint count)
{
    uint groups = (count + AVBD_GROUP_SIZE - 1u) / AVBD_GROUP_SIZE;
    uint rows = max(1u, (groups + AVBD_INDIRECT_ROW_GROUPS - 1u) / AVBD_INDIRECT_ROW_GROUPS);
    return uint3(min(groups, AVBD_INDIRECT_ROW_GROUPS), rows, 1u);
}

uint AvbdIndirectItem(uint3 id)
{
    return id.y * (AVBD_INDIRECT_ROW_GROUPS * AVBD_GROUP_SIZE) + id.x;
}

#endif
