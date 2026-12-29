#ifndef MCKRILL_AVBD_CONTACT_WARM_START_INCLUDED
#define MCKRILL_AVBD_CONTACT_WARM_START_INCLUDED

#include "Packages/com.mckrill.avbd/Shaders/Include/AvbdContacts.hlsl"
#include "Packages/com.mckrill.avbd/Shaders/Include/AvbdBoxCollision.hlsl"

static int    g_oldCount;
static int    g_oldKey[AVBD_BOX_MAX_CONTACTS];
static float3 g_oldRA[AVBD_BOX_MAX_CONTACTS];
static float3 g_oldRB[AVBD_BOX_MAX_CONTACTS];
static float3 g_oldPenalty[AVBD_BOX_MAX_CONTACTS];
static float3 g_oldLambda[AVBD_BOX_MAX_CONTACTS];
static bool   g_oldStick[AVBD_BOX_MAX_CONTACTS];

static float3 g_contactC0[AVBD_BOX_MAX_CONTACTS];
static float3 g_contactPenalty[AVBD_BOX_MAX_CONTACTS];
static float3 g_contactLambda[AVBD_BOX_MAX_CONTACTS];
static bool   g_contactStick[AVBD_BOX_MAX_CONTACTS];

void AvbdInitContacts(float alpha, float gamma, float penaltyMin, float penaltyMax)
{
    float3 normal = g_normalBA;
    float3 t1 = AvbdContactTangent1(normal);
    float3 t2 = cross(normal, t1);

    for (int i = 0; i < g_contactCount; ++i)
    {
        float3 penalty = float3(0.0, 0.0, 0.0);
        float3 lambda = float3(0.0, 0.0, 0.0);
        bool stick = false;

        for (int j = 0; j < g_oldCount; ++j)
        {
            if (g_contactKey[i] == g_oldKey[j])
            {
                penalty = g_oldPenalty[j];
                lambda = g_oldLambda[j];
                stick = g_oldStick[j];
                if (g_oldStick[j] && g_contactKey[i] != AVBD_SPHERE_FEATURE)
                {
                    g_contactRA[i] = g_oldRA[j];
                    g_contactRB[i] = g_oldRB[j];
                }
                break;
            }
        }

        float3 xA = AvbdQuatRotate(g_rotA, g_contactRA[i]) + g_posA;
        float3 xB = AvbdQuatRotate(g_rotB, g_contactRB[i]) + g_posB;
        float3 d = xA - xB;
        g_contactC0[i] = float3(dot(normal, d) + AVBD_COLLISION_MARGIN, dot(t1, d), dot(t2, d));

        g_contactLambda[i] = lambda * alpha * gamma;
        g_contactPenalty[i] = clamp(penalty * gamma, penaltyMin, penaltyMax);
        g_contactStick[i] = stick;
    }
}

#endif
