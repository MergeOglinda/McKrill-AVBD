using System.Runtime.InteropServices;
using Unity.Mathematics;

namespace McKrill.Avbd
{
    /// <summary>Strides of the plastic joint arrays in bytes. Tests assert that the record structs have exactly these sizes.</summary>
    internal static class PlasticRecordStrides
    {
        /// <summary>
        /// The whole <see cref="PlasticRecord"/>, the CPU form: four 16 B words. It is not a GPU array: the GPU holds it as two, <see cref="Hot"/> and
        /// <see cref="Cold"/>, which are the two halves.
        /// </summary>
        public const int Plastic = 64;

        /// <summary>
        /// <see cref="PlasticHotRecord"/>: rest and limits, one 32 B sector (rule P3), one per joint, at the joint's own index. They are what the primal and dual stages
        /// read of a joint in every iteration, and a read at the joint's index can be issued together with the joint's record, where a read at a slot that the
        /// record names (ident.w) can only start when the record has arrived.
        /// </summary>
        public const int Hot = 32;

        /// <summary><see cref="PlasticColdRecord"/>: restStart and reserved, one 32 B sector, one per plastic joint, at its plastic slot (ident.w). Read only when a joint yields.</summary>
        public const int Cold = 32;
    }

    /// <summary>
    /// The extra state of a plastic joint: the CPU form, which the oracles and the tests use, one per plastic joint, found at <c>ident.w</c> of the joint's record (its plastic
    /// slot). The GPU holds it in two arrays, which are its halves (<see cref="PlasticHotRecord"/>, <see cref="PlasticColdRecord"/>, see
    /// <see cref="PlasticRecordCodec"/>): the hot half in an array with an element for every joint, at the joint's index, the cold half by plastic slot. A joint without
    /// the flags keeps the 128 B <see cref="GpuConstraintRecord"/> and, if the buffers have no plastic array, its memory traffic. The arrays exist only if
    /// the constraint buffers were made with a plastic capacity (see <see cref="AvbdConstraintBuffers"/>), and the kernels that read them are
    /// separate compiled variants (AVBD_PLASTIC_JOINTS in AvbdDual.compute and AvbdPrimal.compute).
    ///
    /// The angular row of a joint compares the rotation of body B with <c>rotA * rest</c>. A new joint has the identity as rest, which is the
    /// reference solver's joint. When the angular multiplier of a plastic joint is above the yield threshold, the joint yields: the multiplier is
    /// cut back to the threshold and rest becomes the current relative rotation, so the bend stays. Owner of rest: stage D.
    ///
    /// The linear row of a plastic joint holds the anchor on body A (<see cref="ConstraintRecord.anchorA"/>) at the anchor on body B. A new joint has the
    /// anchors it was made with, which is the reference solver's joint. When the linear multiplier is above the linear yield threshold, the multiplier is cut
    /// back to the threshold and the anchor on body A moves to the current position of the anchor on body B, so the stretch stays. The anchor on body A is
    /// the state of the linear row (like rest for the angular row): it lives in the constraint record, which the primal stage reads anyway, so the primal
    /// stage needs no plastic code for it. <see cref="reserved"/> keeps the anchor it started as.
    /// </summary>
    [StructLayout(LayoutKind.Sequential)]
    internal struct PlasticRecord
    {
        // The first 32 B are what the primal and dual stages read of every plastic joint in every iteration: the rest rotation and the limits (the hot half,
        // PlasticHotRecord). The second 32 B are read only in the step in which a joint breaks or yields (the cold half, PlasticColdRecord).

        /// <summary>Rest rotation, a unit quaternion (x, y, z, w): body B is at rest when its rotation is <c>rotA * rest</c>. Identity at creation. Owner: stage D.</summary>
        public float4 rest;

        /// <summary>
        /// x = angular yield threshold (norm of the angular multiplier; read only with <see cref="ConstraintFlags.Plastic"/>), y = bend limit in radians (read only
        /// with <see cref="ConstraintFlags.BendBreak"/>), z = linear yield threshold (norm of the linear multiplier; read only with
        /// <see cref="ConstraintFlags.PlasticLinear"/>), w = stretch limit in meters (read only with <see cref="ConstraintFlags.StretchBreak"/>).
        /// </summary>
        public float4 limits;

        /// <summary>The rest rotation at creation, the origin the bend is measured from. Written once, at creation. Read only when a joint yields (to test the bend limit).</summary>
        public float4 restStart;

        /// <summary>xyz = the anchor on body A at creation (a world point if A is the world), the origin the stretch is measured from. Written once, at creation (with <see cref="ConstraintFlags.PlasticLinear"/>). w unused.</summary>
        public float4 reserved;
    }

    /// <summary>
    /// The hot half of a plastic joint's state, 32 B: <see cref="PlasticRecord.rest"/> and <see cref="PlasticRecord.limits"/>, in an array with an element for every joint
    /// (not only the plastic ones), at <b>the index of the joint</b>. A joint that is not plastic has the identity as rest and zero limits, which nothing reads (the flags decide). That
    /// is the point: the kernels request this record in the same breath as the joint's own record, because its address does not depend on it. Before, it was found at
    /// <c>ident.w</c>, so a read that needed the record, and then waited for the joint's flags. Owner of rest: stage D. Mirror of PlasticHotRecord in AvbdPlasticRecords.hlsl.
    /// </summary>
    [StructLayout(LayoutKind.Sequential)]
    internal struct PlasticHotRecord
    {
        /// <summary>Rest rotation, a unit quaternion (x, y, z, w). See <see cref="PlasticRecord.rest"/>.</summary>
        public float4 rest;

        /// <summary>x = angular yield, y = bend limit, z = linear yield, w = stretch limit. See <see cref="PlasticRecord.limits"/>.</summary>
        public float4 limits;
    }

    /// <summary>
    /// The cold half of a plastic joint's state, 32 B, one per plastic joint at its plastic slot (<c>ident.w</c>): <see cref="PlasticRecord.restStart"/> and
    /// <see cref="PlasticRecord.reserved"/>, read only when a joint yields. Mirror of PlasticColdRecord in AvbdPlasticRecords.hlsl.
    /// </summary>
    [StructLayout(LayoutKind.Sequential)]
    internal struct PlasticColdRecord
    {
        public float4 restStart;
        public float4 reserved;
    }

    /// <summary>Converts between the CPU form of a plastic joint's state (<see cref="PlasticRecord"/>) and the two GPU records that hold it.</summary>
    internal static class PlasticRecordCodec
    {
        public static PlasticHotRecord Hot(in PlasticRecord p) => new PlasticHotRecord { rest = p.rest, limits = p.limits };

        public static PlasticColdRecord Cold(in PlasticRecord p) => new PlasticColdRecord { restStart = p.restStart, reserved = p.reserved };

        public static PlasticRecord Join(in PlasticHotRecord hot, in PlasticColdRecord cold)
        {
            return new PlasticRecord { rest = hot.rest, limits = hot.limits, restStart = cold.restStart, reserved = cold.reserved };
        }

        /// <summary>The hot record of a joint that is not plastic: the identity as rest, no limits. Nothing reads it, but the GPU holds an element for every joint.</summary>
        public static PlasticHotRecord NotPlastic => new PlasticHotRecord { rest = new float4(0f, 0f, 0f, 1f), limits = float4.zero };
    }
}
