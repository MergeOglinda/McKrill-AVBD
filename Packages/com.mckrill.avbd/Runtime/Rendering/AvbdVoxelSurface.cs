using System;
using System.Collections.Generic;
using Unity.Mathematics;
using UnityEngine;

namespace McKrill.Avbd
{
    /// <summary>
    /// Draws voxel objects with continuous surfaces. A voxel object is a set of bodies on a lattice. Each corner of the lattice is computed once per frame from the
    /// voxels around it that are still joined, and each voxel is drawn as the cube (or surface chunk) deformed to its 8 corners. A voxel that moves or bends
    /// against its neighbors then makes a slope in the surface, not a step. When a joint breaks, the voxels it held together get their own corners and a crack opens.
    ///
    /// This is for drawing only. Collision shapes, contacts and ray casts stay the boxes (or spheres) of the bodies.
    ///
    /// Use: create it, call <see cref="Add"/> for every object, then in every frame call <see cref="Refresh"/> before the steps, <see cref="Update"/> before the
    /// bodies are drawn, and <see cref="Bind"/> for the materials of the package's box and chunk shaders. A body that is not part of an object is drawn
    /// rigidly, as without the surface.
    /// </summary>
    public sealed class AvbdVoxelSurface : IDisposable
    {
        /// <summary>The shader keyword of the box and chunk shaders that <see cref="Bind"/> enables.</summary>
        public const string Keyword = "AVBD_VOXEL_SURFACE";

        // Mirrors SurfaceVoxel in AvbdVoxelSurface.compute.
        struct VoxelRecord
        {
            public uint slot;
            public float cellSize;
            public uint reserved0, reserved1;
        }

        const uint NoVoxel = 0xFFFFFFFFu; // AVBD_SURFACE_NO_VOXEL

        static readonly int CornersId = Shader.PropertyToID("_SurfaceCorners");
        static readonly int MembersId = Shader.PropertyToID("_SurfaceMembers");
        static readonly int LinksId = Shader.PropertyToID("_SurfaceLinks");
        static readonly int VoxelsId = Shader.PropertyToID("_SurfaceVoxels");
        static readonly int LabelsId = Shader.PropertyToID("_SurfaceLabels");
        static readonly int CornerPositionsId = Shader.PropertyToID("_SurfaceCornerPositions");
        static readonly int CornerFramesId = Shader.PropertyToID("_SurfaceCornerFrames");
        static readonly int BodyStateId = Shader.PropertyToID("_BodyState");
        static readonly int BodyFlagsId = Shader.PropertyToID("_BodyFlags");
        static readonly int ConstraintsId = Shader.PropertyToID("_Constraints");

        static readonly int DrawVoxelOfSlotId = Shader.PropertyToID("_AvbdVoxelOfSlot");
        static readonly int DrawPositionsId = Shader.PropertyToID("_AvbdSurfaceCornerPositions");
        static readonly int DrawFramesId = Shader.PropertyToID("_AvbdSurfaceCornerFrames");

        readonly AvbdBodyBuffers bodies;
        readonly AvbdConstraintBuffers constraints;
        readonly Cs shader;
        readonly int labelsKernel, cornersKernel, framesKernel;

        // The topology, as the CPU keeps it.
        readonly List<BodyHandle> handles = new List<BodyHandle>();         // per voxel
        readonly List<VoxelRecord> voxels = new List<VoxelRecord>();        // per voxel
        readonly List<int3> cellOfVoxel = new List<int3>();                 // per voxel
        readonly Dictionary<int, int> voxelOfSlot = new Dictionary<int, int>();
        readonly List<List<uint>> cornerMembers = new List<List<uint>>();   // per corner: voxel << 3 | corner of the voxel
        readonly List<List<uint2>> cornerLinks = new List<List<uint2>>();   // per corner: joint, member a | member b << 8

        GraphicsBuffer cornersBuffer, membersBuffer, linksBuffer, voxelsBuffer, labelsBuffer, positionsBuffer, framesBuffer, voxelOfSlotBuffer;
        VoxelRecord[] voxelData;
        uint[] voxelOfSlotData;
        int seenSolvedSetVersion;
        bool built;
        bool disposed;

        /// <param name="bodies">The bodies of the scene.</param>
        /// <param name="constraints">The joints of the scene.</param>
        /// <param name="shaderSet">The compute shaders; null loads the package's shader set.</param>
        public AvbdVoxelSurface(AvbdBodyBuffers bodies, AvbdConstraintBuffers constraints, AvbdShaderSet shaderSet = null)
        {
            this.bodies = bodies ?? throw new ArgumentNullException(nameof(bodies));
            this.constraints = constraints ?? throw new ArgumentNullException(nameof(constraints));
            AvbdShaderSet shaders = shaderSet != null ? shaderSet : AvbdShaderSet.Load();
            if (shaders == null)
                throw new InvalidOperationException("The AvbdShaderSet asset was not found.");
            shader = shaders.VoxelSurface != null ? shaders.VoxelSurface : throw new InvalidOperationException("The AvbdShaderSet has no voxel surface shader.");
            labelsKernel = shader.FindKernel("SurfaceLabels");
            cornersKernel = shader.FindKernel("SurfaceCorners");
            framesKernel = shader.FindKernel("SurfaceFrames");
        }

        /// <summary>The voxels of all objects.</summary>
        public int VoxelCount => voxels.Count;

        /// <summary>The lattice corners of all objects. The cost of <see cref="Refresh"/> and <see cref="Update"/> grows with this number.</summary>
        public int CornerCount => cornerMembers.Count;

        /// <summary>
        /// Adds one voxel object. The voxels sit on a lattice: voxel i is in the cell <paramref name="cells"/>[i], and the axes of the lattice are the local axes of
        /// the bodies (every voxel has the same rotation when the object is made, and its center is at the center of its cell). Voxels whose cells touch at a
        /// corner share that corner as long as joints of <paramref name="joints"/> connect them there.
        /// </summary>
        /// <param name="voxelBodies">The body of each voxel. An invalid handle is left out.</param>
        /// <param name="cells">The cell of each voxel, one for each body. No two voxels can have the same cell.</param>
        /// <param name="cellSize">The edge of a cell, in meters. A drawn box can be smaller than the cell.</param>
        /// <param name="joints">Constraint indices of the joints that hold surfaces together. Joints that do not join two voxels of this object whose cells touch are
        /// ignored, so the list of the whole scene can be given. Leave out hinges and other joints that let two voxels turn: voxels that share a corner are drawn as one piece.</param>
        public void Add(IReadOnlyList<BodyHandle> voxelBodies, IReadOnlyList<int3> cells, float cellSize, IReadOnlyList<int> joints)
        {
            ThrowIfDisposed();
            if (voxelBodies == null) throw new ArgumentNullException(nameof(voxelBodies));
            if (cells == null) throw new ArgumentNullException(nameof(cells));
            if (joints == null) throw new ArgumentNullException(nameof(joints));
            if (cells.Count != voxelBodies.Count)
                throw new ArgumentException("There must be one cell for each body.", nameof(cells));
            if (!(cellSize > 0f) || !math.isfinite(cellSize))
                throw new ArgumentException("cellSize must be above 0 and finite.", nameof(cellSize));
            if (constraints.HasPendingChanges)
                throw new InvalidOperationException("Rebuild the constraint buffers first: the joints that were added since are not built yet.");

            // Everything is checked before anything is added.
            var cellSet = new HashSet<int3>();
            var slotSet = new HashSet<int>();
            for (int i = 0; i < voxelBodies.Count; i++)
            {
                BodyHandle body = voxelBodies[i];
                if (!body.IsValid)
                    continue;
                if (!bodies.IsAlive(body))
                    throw new ArgumentException("Voxel " + i + " has a stale body handle.", nameof(voxelBodies));
                if (voxelOfSlot.ContainsKey(body.Slot) || !slotSet.Add(body.Slot))
                    throw new ArgumentException("Voxel " + i + " uses a body that is a voxel already.", nameof(voxelBodies));
                if (!cellSet.Add(cells[i]))
                    throw new ArgumentException("Two voxels are in the cell " + cells[i] + ".", nameof(cells));
            }
            for (int i = 0; i < joints.Count; i++)
            {
                if ((uint)joints[i] >= (uint)constraints.RecordCount)
                    throw new ArgumentOutOfRangeException(nameof(joints), "Joint " + joints[i] + " is not a constraint of the buffers (" + constraints.RecordCount + " are built).");
            }

            int firstVoxel = voxels.Count;
            var cornerAt = new Dictionary<int3, int>();
            for (int i = 0; i < voxelBodies.Count; i++)
            {
                BodyHandle body = voxelBodies[i];
                if (!body.IsValid)
                    continue;
                int voxel = voxels.Count;
                handles.Add(body);
                voxels.Add(new VoxelRecord { slot = (uint)body.Slot, cellSize = cellSize });
                cellOfVoxel.Add(cells[i]);
                voxelOfSlot.Add(body.Slot, voxel);
                for (int c = 0; c < 8; c++)
                {
                    int3 point = cells[i] + new int3(c & 1, (c >> 1) & 1, (c >> 2) & 1);
                    if (!cornerAt.TryGetValue(point, out int corner))
                    {
                        corner = cornerMembers.Count;
                        cornerAt.Add(point, corner);
                        cornerMembers.Add(new List<uint>(8));
                        cornerLinks.Add(new List<uint2>());
                    }
                    cornerMembers[corner].Add((uint)(voxel << 3 | c));
                }
            }

            // A joint between two voxels whose cells touch is a link at each corner that the two cells have in common.
            for (int j = 0; j < joints.Count; j++)
            {
                ConstraintRecord record = constraints.CpuRecord(joints[j]);
                if (ConstraintFlagLayout.KindOf(record.ident.z) != ConstraintKind.Joint || record.ident.x == AvbdConst.Invalid || record.ident.y == AvbdConst.Invalid)
                    continue;
                if (!voxelOfSlot.TryGetValue((int)record.ident.x, out int a) || !voxelOfSlot.TryGetValue((int)record.ident.y, out int b))
                    continue;
                if (a < firstVoxel || b < firstVoxel || math.any(math.abs(cellOfVoxel[a] - cellOfVoxel[b]) > 1))
                    continue;
                for (int c = 0; c < 8; c++)
                {
                    int3 point = cellOfVoxel[a] + new int3(c & 1, (c >> 1) & 1, (c >> 2) & 1);
                    int3 fromB = point - cellOfVoxel[b];
                    if (math.any(fromB < 0) || math.any(fromB > 1))
                        continue;
                    int corner = cornerAt[point];
                    int memberA = cornerMembers[corner].IndexOf((uint)(a << 3 | c));
                    int memberB = cornerMembers[corner].IndexOf((uint)(b << 3 | (fromB.x | fromB.y << 1 | fromB.z << 2)));
                    cornerLinks[corner].Add(new uint2((uint)joints[j], (uint)(memberA | memberB << 8)));
                }
            }

            built = false;
        }

        /// <summary>
        /// Finds which voxels are still joined at each corner: call it once per frame, before the steps of the frame. A joint that broke is seen by the next call, so
        /// a crack opens one frame after the joint breaks. It waits (on the GPU) for the async work of the last step, so do not call it between <see cref="AvbdSolver.Step"/>
        /// and the drawing, and not from <see cref="AvbdSolver.RenderStateReady"/>.
        /// </summary>
        public void Refresh()
        {
            ThrowIfDisposed();
            if (voxels.Count == 0)
                return;
            bodies.WaitForAsyncWork(); // the end of the last step may still be writing the joints
            bodies.ApplyEdits();
            EnsureBuilt();
            DropRemovedBodies();

            BindTopology(labelsKernel);
            shader.SetBuffer(labelsKernel, LabelsId, labelsBuffer);
            shader.SetBuffer(labelsKernel, LinksId, linksBuffer);
            shader.SetBuffer(labelsKernel, BodyFlagsId, bodies.Flags);
            shader.SetBuffer(labelsKernel, ConstraintsId, constraints.Records);
            AvbdDispatch.Linear(shader, labelsKernel, cornerMembers.Count);
        }

        /// <summary>
        /// Computes the corners from the poses that are drawn (<see cref="AvbdBodyBuffers.RenderState"/>). Call it before the bodies are drawn, after the steps of the
        /// frame (or from <see cref="AvbdSolver.RenderStateReady"/>). Until it has run once, the voxels of the surface are not visible.
        /// </summary>
        public void Update()
        {
            ThrowIfDisposed();
            if (voxels.Count == 0)
                return;
            EnsureBuilt();
            DropRemovedBodies();

            BindTopology(cornersKernel);
            shader.SetBuffer(cornersKernel, LabelsId, labelsBuffer);
            shader.SetBuffer(cornersKernel, BodyStateId, bodies.RenderState);
            shader.SetBuffer(cornersKernel, CornerPositionsId, positionsBuffer);
            AvbdDispatch.Linear(shader, cornersKernel, cornerMembers.Count);

            BindTopology(framesKernel);
            shader.SetBuffer(framesKernel, LabelsId, labelsBuffer);
            shader.SetBuffer(framesKernel, CornerPositionsId, positionsBuffer);
            shader.SetBuffer(framesKernel, CornerFramesId, framesBuffer);
            AvbdDispatch.Linear(shader, framesKernel, cornerMembers.Count);
        }

        /// <summary>
        /// Makes a material of the package's box or chunk shader draw with the surface: binds the corner buffers and enables <see cref="Keyword"/>. Call it after the
        /// last <see cref="Add"/>. With no voxels it does what <see cref="Unbind"/> does.
        /// </summary>
        public void Bind(Material material)
        {
            ThrowIfDisposed();
            if (material == null) throw new ArgumentNullException(nameof(material));
            if (voxels.Count == 0)
            {
                Unbind(material);
                return;
            }
            EnsureBuilt();
            material.SetBuffer(DrawVoxelOfSlotId, voxelOfSlotBuffer);
            material.SetBuffer(DrawPositionsId, positionsBuffer);
            material.SetBuffer(DrawFramesId, framesBuffer);
            material.EnableKeyword(Keyword);
        }

        /// <summary>Makes the material draw every body rigidly again.</summary>
        public static void Unbind(Material material)
        {
            if (material == null) throw new ArgumentNullException(nameof(material));
            material.DisableKeyword(Keyword);
        }

        /// <summary>Releases the buffers.</summary>
        public void Dispose()
        {
            if (disposed)
                return;
            disposed = true;
            ReleaseBuffers();
        }

        void ThrowIfDisposed()
        {
            if (disposed)
                throw new ObjectDisposedException(nameof(AvbdVoxelSurface));
        }

        void BindTopology(int kernel)
        {
            shader.SetBuffer(kernel, CornersId, cornersBuffer);
            shader.SetBuffer(kernel, MembersId, membersBuffer);
            shader.SetBuffer(kernel, VoxelsId, voxelsBuffer);
        }

        // A voxel whose body was removed is not a voxel any more: its slot can be used by a new body, which must be drawn as what it is.
        void DropRemovedBodies()
        {
            if (seenSolvedSetVersion == bodies.SolvedSetVersion)
                return;
            seenSolvedSetVersion = bodies.SolvedSetVersion;
            bool changed = false;
            for (int v = 0; v < voxels.Count; v++)
            {
                VoxelRecord record = voxels[v];
                if (record.slot == AvbdConst.Invalid || bodies.IsAlive(handles[v]))
                    continue;
                voxelOfSlot.Remove((int)record.slot);
                voxelOfSlotData[record.slot] = NoVoxel;
                record.slot = AvbdConst.Invalid;
                voxels[v] = record;
                voxelData[v] = record;
                changed = true;
            }
            if (!changed)
                return;
            voxelsBuffer.SetData(voxelData);
            voxelOfSlotBuffer.SetData(voxelOfSlotData);
        }

        void EnsureBuilt()
        {
            if (built)
                return;
            ReleaseBuffers();

            int cornerCount = cornerMembers.Count;
            var corners = new uint4[cornerCount];
            var members = new List<uint>(voxels.Count * 8);
            var links = new List<uint2>();
            var labels = new uint[cornerCount];
            var part = new int[8];
            for (int k = 0; k < cornerCount; k++)
            {
                corners[k] = new uint4((uint)members.Count, (uint)cornerMembers[k].Count, (uint)links.Count, (uint)cornerLinks[k].Count);
                members.AddRange(cornerMembers[k]);
                links.AddRange(cornerLinks[k]);

                // The labels of an object with no broken joint, for the draws before the first Refresh (as SurfaceLabels makes them).
                for (int i = 0; i < 8; i++)
                    part[i] = i;
                foreach (uint2 link in cornerLinks[k])
                {
                    int a = part[link.y & 0xFF], b = part[link.y >> 8];
                    for (int i = 0; a != b && i < 8; i++)
                        if (part[i] == Math.Max(a, b))
                            part[i] = Math.Min(a, b);
                }
                for (int i = 0; i < 8; i++)
                    labels[k] |= (uint)part[i] << (3 * i);
            }

            cornersBuffer = NewBuffer(cornerCount, 16);
            cornersBuffer.SetData(corners);
            membersBuffer = NewBuffer(members.Count, 4);
            membersBuffer.SetData(members);
            linksBuffer = NewBuffer(Math.Max(1, links.Count), 8);
            if (links.Count > 0)
                linksBuffer.SetData(links);
            voxelData = voxels.ToArray();
            voxelsBuffer = NewBuffer(voxels.Count, 16);
            voxelsBuffer.SetData(voxelData);
            labelsBuffer = NewBuffer(cornerCount, 4);
            labelsBuffer.SetData(labels);
            positionsBuffer = NewBuffer(voxels.Count * 8, 16);
            positionsBuffer.SetData(new float4[voxels.Count * 8]);
            framesBuffer = NewBuffer(voxels.Count * 8 * 3, 16);
            framesBuffer.SetData(new float4[voxels.Count * 8 * 3]);

            voxelOfSlotData = new uint[bodies.Capacity];
            for (int i = 0; i < voxelOfSlotData.Length; i++)
                voxelOfSlotData[i] = NoVoxel;
            for (int v = 0; v < voxels.Count; v++)
                if (voxels[v].slot != AvbdConst.Invalid)
                    voxelOfSlotData[voxels[v].slot] = (uint)v;
            voxelOfSlotBuffer = NewBuffer(bodies.Capacity, 4);
            voxelOfSlotBuffer.SetData(voxelOfSlotData);

            seenSolvedSetVersion = bodies.SolvedSetVersion - 1; // look for removed bodies at the next use
            built = true;
        }

        static GraphicsBuffer NewBuffer(int count, int stride) => new GraphicsBuffer(GraphicsBuffer.Target.Structured, count, stride);

        void ReleaseBuffers()
        {
            cornersBuffer?.Release();
            membersBuffer?.Release();
            linksBuffer?.Release();
            voxelsBuffer?.Release();
            labelsBuffer?.Release();
            positionsBuffer?.Release();
            framesBuffer?.Release();
            voxelOfSlotBuffer?.Release();
            cornersBuffer = membersBuffer = linksBuffer = voxelsBuffer = labelsBuffer = positionsBuffer = framesBuffer = voxelOfSlotBuffer = null;
            built = false;
        }
    }
}
