using System;
using System.Runtime.InteropServices;
using Unity.Mathematics;

namespace McKrill.Avbd
{
    /// <summary>Constraint type, stored in the high 8 bits of the flags word (rule P7). Mirrors AVBD_CONSTRAINT_KIND_* in AvbdConstraintRecords.hlsl.</summary>
    internal enum ConstraintKind : uint
    {
        /// <summary>Ball-socket joint with an optional angle lock and fracture. Body A may be the world.</summary>
        Joint = 0,

        /// <summary>Linear spring between a point on body A and a point on body B. A plain force: no multiplier, no penalty.</summary>
        Spring = 1,

        /// <summary>
        /// One contact point of a box-box manifold, in the form the CPU oracle (<c>CpuContacts</c>) stores it. The GPU keeps the manifolds of the
        /// pool as <see cref="ContactPairRecord"/>s and <see cref="ContactPointRecord"/>s, and <see cref="ContactCodec.ToRecord"/> converts a point
        /// to this form. Never added by the user. See <see cref="ContactLayout"/>.
        /// </summary>
        Contact = 2,
    }

    /// <summary>
    /// Constraint flag bits (rule P7), in the low 24 bits of the flags word. Each bit has one owning writer.
    /// Mirrors AVBD_CONSTRAINT_FLAG_* in AvbdConstraintRecords.hlsl.
    /// </summary>
    [Flags]
    internal enum ConstraintFlags : uint
    {
        None = 0,

        /// <summary>
        /// The linear part is a hard constraint (stabilized, with a multiplier). The reference solver encodes this as an infinite
        /// stiffness; the record carries a flag instead, because GPU fast-math is not guaranteed to preserve infinity.
        /// The stored stiffness is then 0 and ignored. Owner: constraint creation.
        /// </summary>
        HardLinear = 1u << 0,

        /// <summary>The angular part is a hard constraint. The stored stiffness is then 0 and ignored. Owner: constraint creation.</summary>
        HardAngular = 1u << 1,

        /// <summary>The joint breaks when its angular multiplier exceeds the stored fracture value (c0Ang.w in the CPU form: see <see cref="ConstraintRecordCodec.Extra"/>). A soft angular row has no multiplier and never breaks. Owner: constraint creation.</summary>
        Fracturable = 1u << 2,

        /// <summary>The joint has fractured and exerts no force. Owner: stage D (not written by stage V).</summary>
        Broken = 1u << 3,

        /// <summary>
        /// A contact record of the CPU oracle held static friction in the last dual update. Owner: stage D (stage N only carries it over, to decide which
        /// anchors to keep). The GPU keeps these bits in the pair record (<see cref="ContactPairRecord.ident"/>.w, bit k for point k).
        /// </summary>
        Stick = 1u << 4,

        /// <summary>
        /// The joint is plastic in its angular row: its <see cref="PlasticRecord"/> is slot ident.w of the plastic array. Needs <see cref="HardAngular"/>.
        /// Without this flag and without <see cref="PlasticLinear"/>, ident.w means nothing (a contact record of the CPU oracle keeps its feature key there).
        /// Owner: constraint creation.
        /// </summary>
        Plastic = 1u << 5,

        /// <summary>A plastic joint breaks when it has bent further than <see cref="PlasticRecord.limits"/>.y radians off its original rest rotation. Owner: constraint creation.</summary>
        BendBreak = 1u << 6,

        /// <summary>The joint breaks when its linear multiplier exceeds the stored linear fracture value (<see cref="ConstraintRecord.reserved"/>.x in the CPU form: see <see cref="ConstraintRecordCodec.Extra"/>). Needs <see cref="HardLinear"/>. Owner: constraint creation.</summary>
        FracturableLinear = 1u << 7,

        /// <summary>
        /// The joint is plastic in its linear row: when the linear multiplier is above the yield value (<see cref="PlasticRecord.limits"/>.z) the anchor on body A
        /// moves to where the anchor on body B is, so the stretch stays. Needs <see cref="HardLinear"/>. The joint's <see cref="PlasticRecord"/> is slot ident.w
        /// of the plastic array, as with <see cref="Plastic"/> (a joint can have both). Owner: constraint creation.
        /// </summary>
        PlasticLinear = 1u << 8,

        /// <summary>A linearly plastic joint breaks when its anchor on body A has moved further than <see cref="PlasticRecord.limits"/>.w meters from where it started. Owner: constraint creation.</summary>
        StretchBreak = 1u << 9,
    }

    /// <summary>Packing of the constraint flags word: low 24 bits are flags, high 8 bits are the <see cref="ConstraintKind"/>.</summary>
    internal static class ConstraintFlagLayout
    {
        public const int KindShift = 24;
        public const uint FlagsMask = 0x00FFFFFFu;

        public static uint Pack(ConstraintFlags flags, ConstraintKind kind)
        {
            return ((uint)kind << KindShift) | ((uint)flags & FlagsMask);
        }

        public static ConstraintFlags FlagsOf(uint packed) => (ConstraintFlags)(packed & FlagsMask);

        public static ConstraintKind KindOf(uint packed) => (ConstraintKind)(packed >> KindShift);
    }

    /// <summary>Strides of the constraint arrays in bytes. Tests assert that the record structs have exactly these sizes.</summary>
    internal static class ConstraintRecordStrides
    {
        /// <summary>
        /// The joint or spring record on the GPU, <see cref="GpuConstraintRecord"/>: six 16 B words, three whole 32 B sectors (rule P3: the primal and dual stages
        /// gather constraints by id), which the primal sweep reads of every joint twice per iteration.
        /// </summary>
        public const int Constraint = 96;

        /// <summary>The per-joint word beside the record (_JointExtra, <see cref="ConstraintRecordCodec.Extra"/>): read by the dual update of a fracturable or yielding joint.</summary>
        public const int JointExtra = 16;

        /// <summary>The CPU form of a record, <see cref="ConstraintRecord"/> (ten 16 B words): what the oracles compute with. Packed into <see cref="Constraint"/> bytes for the GPU.</summary>
        public const int Logical = 160;
    }

    /// <summary>
    /// A joint or spring as the GPU stores it. Field-by-field mirror of ConstraintRecord in AvbdConstraintRecords.hlsl, which describes the words;
    /// <see cref="ConstraintRecordCodec"/> converts from and to the CPU form <see cref="ConstraintRecord"/>.
    /// </summary>
    [StructLayout(LayoutKind.Sequential)]
    internal struct GpuConstraintRecord
    {
        /// <summary>x = body A, y = body B, z = flags | kind &lt;&lt; 10 | mark &lt;&lt; 11 | torque arm (16-bit float) &lt;&lt; 16, w = C0 linear x | y &lt;&lt; 16.</summary>
        public uint4 head;

        /// <summary>xyz = anchor on A as float bits, w = C0 linear z | C0 angular x &lt;&lt; 16.</summary>
        public uint4 wordA;

        /// <summary>xyz = anchor on B as float bits, w = C0 angular y | z &lt;&lt; 16.</summary>
        public uint4 wordB;

        /// <summary>penaltyLin.xyz, penaltyAng.x.</summary>
        public float4 state0;

        /// <summary>penaltyAng.yz, lambdaLin.xy. Soft linear row: z = stiffness. Spring: z = stiffness, w = rest length.</summary>
        public float4 state1;

        /// <summary>lambdaLin.z, lambdaAng.xyz. Soft angular row: y = stiffness.</summary>
        public float4 state2;

        public ConstraintFlags Flags => (ConstraintFlags)(head.z & ConstraintRecordCodec.InfoFlagsMask);

        public ConstraintKind Kind => (ConstraintKind)((head.z >> ConstraintRecordCodec.InfoKindShift) & 1u);
    }

    /// <summary>Converts a constraint record between the CPU form (<see cref="ConstraintRecord"/>) and the GPU form (<see cref="GpuConstraintRecord"/> and the joint's extra word).</summary>
    internal static class ConstraintRecordCodec
    {
        // The info word, head.z (AVBD_CONSTRAINT_INFO_* in the HLSL).
        public const uint InfoFlagsMask = 0x000003FFu;
        public const int InfoKindShift = 10;
        public const int InfoMarkShift = 11;
        public const uint InfoMarkMask = 31u;
        public const int InfoTorqueShift = 16;

        /// <summary>
        /// A float as a 16-bit float, rounded toward zero as f32tof16 of the HLSL does on Direct3D, and clamped to the largest finite value.
        /// </summary>
        public static uint ToHalf(float value)
        {
            uint bits = math.asuint(value);
            uint sign = (bits >> 16) & 0x8000u;
            uint magnitude = bits & 0x7FFFFFFFu;
            if (magnitude > 0x7F800000u)
                return sign | 0x7E00u; // NaN stays NaN
            if (magnitude >= 0x477FE000u)
                return sign | 0x7BFFu; // 65504
            if (magnitude < 0x38800000u)
                return sign | (uint)(math.abs(value) * 16777216f); // below 2^-14: steps of 2^-24
            return sign | ((magnitude - 0x38000000u) >> 13);
        }

        /// <summary>The value that the GPU reads back from <see cref="ToHalf"/>: what a C0 or a torque arm becomes in the record.</summary>
        public static float Quantize(float value) => math.f16tof32(ToHalf(value));

        public static float3 Quantize(float3 value) => new float3(Quantize(value.x), Quantize(value.y), Quantize(value.z));

        /// <summary>
        /// The GPU form of a record, without <see cref="Extra"/>. C0 and the torque arm are rounded to 16 bits. A soft row's stiffness takes the word of its first
        /// multiplier (which is zero for such a row: a multiplier in the CPU form of a soft row is dropped), and a spring's stiffness and rest length those of the linear multiplier.
        /// </summary>
        public static GpuConstraintRecord Pack(in ConstraintRecord r)
        {
            ConstraintFlags flags = ConstraintFlagLayout.FlagsOf(r.ident.z);
            bool spring = ConstraintFlagLayout.KindOf(r.ident.z) == ConstraintKind.Spring;
            bool hardLinear = (flags & ConstraintFlags.HardLinear) != 0;
            bool hardAngular = (flags & ConstraintFlags.HardAngular) != 0;
            if ((flags & ConstraintFlags.FracturableLinear) != 0 && !hardLinear)
                throw new InvalidOperationException("A joint with a linear fracture value needs a hard linear row: the multiplier of a soft row is always zero.");

            float3 lambdaLin = r.lambdaLin.xyz;
            float3 lambdaAng = r.lambdaAng.xyz;
            if (spring)
            {
                lambdaLin = new float3(r.anchorA.w, r.anchorB.w, 0f);
                lambdaAng = float3.zero;
            }
            else
            {
                if (!hardLinear)
                    lambdaLin = new float3(r.anchorA.w, 0f, 0f);
                if (!hardAngular)
                    lambdaAng = new float3(r.anchorB.w, 0f, 0f);
            }

            uint info = ((uint)flags & InfoFlagsMask)
                | ((spring ? 1u : 0u) << InfoKindShift)
                | ((math.asuint(r.reserved.w) & InfoMarkMask) << InfoMarkShift)
                | (ToHalf(r.c0Lin.w) << InfoTorqueShift);
            return new GpuConstraintRecord
            {
                head = new uint4(r.ident.x, r.ident.y, info, ToHalf(r.c0Lin.x) | (ToHalf(r.c0Lin.y) << 16)),
                wordA = new uint4(math.asuint(r.anchorA.xyz), ToHalf(r.c0Lin.z) | (ToHalf(r.c0Ang.x) << 16)),
                wordB = new uint4(math.asuint(r.anchorB.xyz), ToHalf(r.c0Ang.y) | (ToHalf(r.c0Ang.z) << 16)),
                state0 = new float4(r.penaltyLin.x, r.penaltyLin.y, r.penaltyLin.z, r.penaltyAng.x),
                state1 = new float4(r.penaltyAng.y, r.penaltyAng.z, lambdaLin.x, lambdaLin.y),
                state2 = new float4(lambdaLin.z, lambdaAng.x, lambdaAng.y, lambdaAng.z),
            };
        }

        /// <summary>The joint's word in _JointExtra: x = linear fracture threshold (reserved.x), y = angular fracture threshold (c0Ang.w), z = plastic slot (ident.w) as bits.</summary>
        public static float4 Extra(in ConstraintRecord r) => new float4(r.reserved.x, r.c0Ang.w, math.asfloat(r.ident.w), 0f);

        /// <summary>The CPU form of a GPU record and its extra word. The unused words are zero, as are the multipliers of soft rows.</summary>
        public static ConstraintRecord Unpack(in GpuConstraintRecord g, float4 extra)
        {
            ConstraintFlags flags = g.Flags;
            bool spring = g.Kind == ConstraintKind.Spring;
            bool hardLinear = (flags & ConstraintFlags.HardLinear) != 0;
            bool hardAngular = (flags & ConstraintFlags.HardAngular) != 0;

            float3 lambdaLin = new float3(g.state1.z, g.state1.w, g.state2.x);
            float3 lambdaAng = new float3(g.state2.y, g.state2.z, g.state2.w);
            float wA = 0f, wB = 0f;
            if (spring)
            {
                wA = lambdaLin.x;
                wB = lambdaLin.y;
                lambdaLin = lambdaAng = float3.zero;
            }
            else
            {
                if (!hardLinear)
                {
                    wA = lambdaLin.x;
                    lambdaLin = float3.zero;
                }
                if (!hardAngular)
                {
                    wB = lambdaAng.x;
                    lambdaAng = float3.zero;
                }
            }

            return new ConstraintRecord
            {
                ident = new uint4(g.head.x, g.head.y, ConstraintFlagLayout.Pack(flags, g.Kind), math.asuint(extra.z)),
                anchorA = new float4(math.asfloat(g.wordA.xyz), wA),
                anchorB = new float4(math.asfloat(g.wordB.xyz), wB),
                c0Lin = new float4(math.f16tof32(g.head.w & 0xFFFFu), math.f16tof32(g.head.w >> 16), math.f16tof32(g.wordA.w & 0xFFFFu),
                    math.f16tof32(g.head.z >> InfoTorqueShift)),
                c0Ang = new float4(math.f16tof32(g.wordA.w >> 16), math.f16tof32(g.wordB.w & 0xFFFFu), math.f16tof32(g.wordB.w >> 16), extra.y),
                penaltyLin = new float4(g.state0.x, g.state0.y, g.state0.z, 0f),
                penaltyAng = new float4(g.state0.w, g.state1.x, g.state1.y, 0f),
                lambdaLin = new float4(lambdaLin, 0f),
                lambdaAng = new float4(lambdaAng, 0f),
                reserved = new float4(extra.x, 0f, 0f, math.asfloat((g.head.z >> InfoMarkShift) & InfoMarkMask)),
            };
        }
    }

    [StructLayout(LayoutKind.Sequential)]
    internal struct ConstraintRecord
    {
        /// <summary>x = body A slot (AVBD_INVALID for a joint pinned to the world point rA), y = body B slot, z = flags | kind &lt;&lt; 24, w = feature key (contact), slot in the plastic array (joint with <see cref="ConstraintFlags.Plastic"/>), else unused.</summary>
        public uint4 ident;

        /// <summary>
        /// xyz = anchor on body A in body space (a world-space point if A is the world). w = linear stiffness of a joint, stiffness of a spring.
        /// Owner of xyz: constraint creation; stage D too, for a joint with <see cref="ConstraintFlags.PlasticLinear"/>, whose anchor moves when it yields.
        /// </summary>
        public float4 anchorA;

        /// <summary>xyz = anchor on body B in body space. w = angular stiffness of a joint, rest length of a spring.</summary>
        public float4 anchorB;

        /// <summary>xyz = linear constraint value at the start of the step (C0). w = torque arm (joint).</summary>
        public float4 c0Lin;

        /// <summary>xyz = angular constraint value at the start of the step. w = angular fracture threshold (joint): in <see cref="ConstraintRecordCodec.Extra"/> on the GPU.</summary>
        public float4 c0Ang;

        /// <summary>Per-axis penalty of the linear rows. w unused.</summary>
        public float4 penaltyLin;

        /// <summary>Per-axis penalty of the angular rows. w unused.</summary>
        public float4 penaltyAng;

        /// <summary>Multiplier of the linear rows. w unused.</summary>
        public float4 lambdaLin;

        /// <summary>Multiplier of the angular rows. w unused.</summary>
        public float4 lambdaAng;

        /// <summary>x = linear fracture threshold of a joint (norm of the linear multiplier; read only with <see cref="ConstraintFlags.FracturableLinear"/>), else zero: in <see cref="ConstraintRecordCodec.Extra"/> on the GPU. yz zero. w = the mark of the fused dual update (GPU only; 0 on the CPU): in the info word on the GPU.</summary>
        public float4 reserved;
    }
}

namespace McKrill.Avbd
{
    /// <summary>
    /// Layout of the contacts, and the constants of box-box collision (the reference solver's COLLISION_MARGIN and STICK_THRESH). Mirrors AvbdContacts.hlsl.
    ///
    /// Manifolds live in a pool of slots. Slot s has a <see cref="ContactPairRecord"/> (the pair of bodies it belongs to, body A the higher slot, the
    /// contact count, the stick bits, the normal and the friction) and room for <see cref="MaxContactsPerPair"/> <see cref="ContactPointRecord"/>s
    /// starting at <c>s * MaxContactsPerPair</c> in the point array. The CPU oracle stores a contact as a <see cref="ConstraintRecord"/> at
    /// <c>contactBase + pair * MaxContactsPerPair + k</c> of its own array instead.
    /// A pair keeps its slot while it has contacts, which is how the warm start finds the previous contacts; the narrow phase takes a free
    /// slot for a new pair (from the pairs of the broadphase) and gives it back when the pair has no contacts.
    ///
    /// The dense pair index below is how the CPU oracle stores its manifolds (every pair of bodies has a fixed place) and the sort key of
    /// the contact lists: the lists order the contacts by pair, like the reference solver's first step.
    /// </summary>
    internal static class ContactLayout
    {
        /// <summary>Contacts per manifold (the reference solver's MAX_CONTACTS). The stick bits of a pair are bits 0 to 7 of its <c>ident.w</c>, so this cannot be more than <see cref="StickBits"/>.</summary>
        public const int MaxContactsPerPair = 8;

        /// <summary>The number of low bits of a pair's <c>ident.w</c> that hold its stick flags (<c>AVBD_CONTACT_STICK_MASK</c>). The bits above are the mark of the fused dual update.</summary>
        public const int StickBits = 8;

        /// <summary>Distance added to the normal row of every contact's initial constraint value.</summary>
        public const float CollisionMargin = 0.01f;

        /// <summary>A contact sticks if its tangential constraint value is below this after the dual update.</summary>
        public const float StickThreshold = 0.00001f;

        /// <summary>
        /// Mirrors AVBD_SPHERE_FEATURE: the feature key of every contact that involves a sphere (one point per pair). The key sits in the top byte; the
        /// box keys use 0 to 2 there (the axis type). A contact with this key keeps no anchors when it sticks, and the primal and dual stages take its
        /// lever arms at the rotation of the start of the step, because a rolling sphere's contact point moves over its surface.
        /// </summary>
        public const int SphereFeature = 3 << 24;

        /// <summary>Mirrors AVBD_NP_FREE_TOP: the free-slot count in the pool's control buffer.</summary>
        public const int PoolFreeTopWord = 0;

        /// <summary>Mirrors AVBD_NP_OVERFLOW: candidate pairs dropped because no slot was free.</summary>
        public const int PoolOverflowWord = 1;

        /// <summary>
        /// Mirrors AVBD_NP_HIGH_WATER: the highest slot ever taken + 1. Every used slot is below it, and it only grows, so it is the peak number
        /// of manifolds that were ever in use at once (a freed slot is the next to be taken, so the slots in use stay packed at the bottom).
        /// The kernels of stage N and the dual update of the contacts run over this many slots, not over the capacity.
        /// </summary>
        public const int PoolHighWaterWord = 2;

        /// <summary>Mirrors AVBD_NP_CONTROL_WORDS.</summary>
        public const int PoolControlWords = 3;

        // Entries of the indirect dispatch arguments of stage N, AvbdIndirect.ArgsStride bytes each. Mirror AVBD_NP_ARGS_*.
        public const int PoolArgsRetire = 0;
        public const int PoolArgsAllocateDynamic = 1;
        public const int PoolArgsAllocateStatic = 2;
        public const int PoolArgsNarrowphase = 3;
        public const int PoolArgsDual = 4;
        public const int PoolArgsCount = 5;

        /// <summary>Number of pairs of <paramref name="bodyCount"/> bodies.</summary>
        public static long PairCount(int bodyCount) => (long)bodyCount * (bodyCount - 1) / 2;

        /// <summary>Index of the pair of two different slots, in either order.</summary>
        public static long PairIndex(int slotA, int slotB)
        {
            long hi = slotA > slotB ? slotA : slotB;
            long lo = slotA > slotB ? slotB : slotA;
            return hi * (hi - 1) / 2 + lo;
        }

        /// <summary>Inverse of <see cref="PairIndex"/>: the higher slot is a, the lower is b.</summary>
        public static void BodiesOfPair(long pair, out int a, out int b)
        {
            long hi = (long)((1.0 + System.Math.Sqrt(1.0 + 8.0 * pair)) * 0.5);
            while (hi * (hi - 1) / 2 > pair)
                hi--;
            while ((hi + 1) * hi / 2 <= pair)
                hi++;
            a = (int)hi;
            b = (int)(pair - hi * (hi - 1) / 2);
        }
    }
}
