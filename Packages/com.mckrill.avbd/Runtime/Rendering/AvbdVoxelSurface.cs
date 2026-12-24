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
    /// Joined voxels that are stretched apart draw the material narrower (<see cref="Narrowing"/>), and on the outer side of a sharp bend a gap opens between
    /// them (<see cref="GapScale"/>).
    ///
    /// Faces that nothing can see are not drawn while the surface is bound: a face of a box, or a cut face of a surface chunk, against a voxel that is joined to it.
    /// Boxes fill their whole cell then. They show again when the joint breaks or a gap opens.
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
            public uint filled;
            public uint reserved;
        }

        // Mirrors SurfaceFrame in AvbdVoxelSurface.compute: 9 half floats.
        struct FrameRecord
        {
            public uint4 a;
            public uint b;
        }

        // Mirror SurfaceBoxMeshVertex and SurfaceChunkMeshVertex in AvbdVoxelSurface.compute.
        struct BoxMeshVertex
        {
            public float3 position;
            public float3 normal;
        }

        struct ChunkMeshVertex
        {
            public float3 position;
            public float3 normal;
            public uint block;
        }

        const uint NoVoxel = 0xFFFFFFFFu; // AVBD_SURFACE_NO_VOXEL
        const int ChunkFaceShift = 29;    // see AvbdBlockChunks.shader

        /// <summary>The mask of <see cref="Add"/> for a voxel that is drawn as a box: all six faces of its cell are filled.</summary>
        public const byte AllFaces = 0x3F;

        static readonly int CornersId = Shader.PropertyToID("_SurfaceCorners");
        static readonly int MembersId = Shader.PropertyToID("_SurfaceMembers");
        static readonly int LinksId = Shader.PropertyToID("_SurfaceLinks");
        static readonly int VoxelsId = Shader.PropertyToID("_SurfaceVoxels");
        static readonly int LabelsId = Shader.PropertyToID("_SurfaceLabels");
        static readonly int CornerPositionsId = Shader.PropertyToID("_SurfaceCornerPositions");
        static readonly int CornerFramesId = Shader.PropertyToID("_SurfaceCornerFrames");
        static readonly int CornerCoveredId = Shader.PropertyToID("_SurfaceCornerCovered");
        static readonly int HiddenFacesId = Shader.PropertyToID("_SurfaceHiddenFaces");
        static readonly int CornerOpenId = Shader.PropertyToID("_SurfaceCornerOpen");
        static readonly int ShapeId = Shader.PropertyToID("_SurfaceShape");
        static readonly int BodyStateId = Shader.PropertyToID("_BodyState");
        static readonly int BodyFlagsId = Shader.PropertyToID("_BodyFlags");
        static readonly int ConstraintsId = Shader.PropertyToID("_Constraints");

        static readonly int DrawVoxelOfSlotId = Shader.PropertyToID("_AvbdVoxelOfSlot");
        static readonly int DrawPositionsId = Shader.PropertyToID("_AvbdSurfaceCornerPositions");
        static readonly int DrawFramesId = Shader.PropertyToID("_AvbdSurfaceCornerFrames");
        static readonly int DrawHiddenFacesId = Shader.PropertyToID("_AvbdSurfaceHiddenFaces");
        static readonly int DrawSmoothLightingId = Shader.PropertyToID("_AvbdSurfaceSmoothLighting");
        static readonly int DrawBoxVerticesId = Shader.PropertyToID("_AvbdSurfaceBoxVertices");
        static readonly int DrawChunkVerticesId = Shader.PropertyToID("_AvbdSurfaceChunkVertices");
        static readonly int BoxVertexCountId = Shader.PropertyToID("_AvbdSurfaceBoxVertexCount");
        static readonly int ChunkVertexCountId = Shader.PropertyToID("_AvbdSurfaceChunkVertexCount");
        static readonly int BoxMeshId = Shader.PropertyToID("_SurfaceBoxMesh");
        static readonly int ChunkMeshId = Shader.PropertyToID("_SurfaceChunkMesh");
        static readonly int ChunkBlocksId = Shader.PropertyToID("_SurfaceChunkBlocks");
        static readonly int BoxVerticesId = Shader.PropertyToID("_SurfaceBoxVertices");
        static readonly int ChunkVerticesId = Shader.PropertyToID("_SurfaceChunkVertices");

        readonly AvbdBodyBuffers bodies;
        readonly AvbdConstraintBuffers constraints;
        readonly Cs shader;
        readonly int labelsKernel, cornersKernel, framesKernel, coveredKernel, hiddenKernel, boxVerticesKernel, chunkVerticesKernel;

        // The meshes to deform (SetBoxMesh, SetChunkVertices) and the finished vertices (made with the other buffers, on demand).
        GraphicsBuffer boxMeshBuffer, chunkMeshBuffer, chunkBlocksBuffer; // chunkBlocksBuffer belongs to the caller
        int boxVertexCount, chunkVertexCount;
        GraphicsBuffer boxVerticesBuffer, chunkVerticesBuffer;

        // The topology, as the CPU keeps it.
        readonly List<BodyHandle> handles = new List<BodyHandle>();         // per voxel
        readonly List<VoxelRecord> voxels = new List<VoxelRecord>();        // per voxel
        readonly List<int3> cellOfVoxel = new List<int3>();                 // per voxel
        readonly Dictionary<int, int> voxelOfSlot = new Dictionary<int, int>();
        readonly List<List<uint>> cornerMembers = new List<List<uint>>();   // per corner: voxel << 3 | corner of the voxel
        readonly List<List<uint2>> cornerLinks = new List<List<uint2>>();   // per corner: joint, member a | member b << 8

        GraphicsBuffer cornersBuffer, membersBuffer, linksBuffer, voxelsBuffer, labelsBuffer, positionsBuffer, framesBuffer, voxelOfSlotBuffer;
        GraphicsBuffer coveredBuffer, hiddenBuffer, openBuffer;
        bool coveredCurrent; // coveredBuffer is of the last Refresh, so Update finds the hidden faces from it
        bool hiddenWritten;  // hiddenBuffer may hold faces to leave out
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
            coveredKernel = shader.FindKernel("SurfaceCoveredCorners");
            hiddenKernel = shader.FindKernel("SurfaceHiddenFaces");
            boxVerticesKernel = shader.FindKernel("SurfaceBoxVertices");
            chunkVerticesKernel = shader.FindKernel("SurfaceChunkVertices");
        }

        /// <summary>
        /// Whether the normals are blended across joined voxels (default true). Off: each voxel is shaded by the shape of its own cell, so the shading can change
        /// abruptly between deformed voxels; a vertex then reads half as much (8 buffer reads for its corners, not 16) and <see cref="Update"/> skips one dispatch.
        /// A change applies at the next <see cref="Update"/> and <see cref="Bind"/>.
        /// </summary>
        public bool SmoothLighting { get; set; } = true;

        /// <summary>
        /// Whether faces that nothing can see are left out (default true). Off: <see cref="Refresh"/> and <see cref="Update"/> each skip the dispatch that finds them
        /// (SurfaceCoveredCorners and SurfaceHiddenFaces), and every face is deformed and drawn. A change applies at the next <see cref="Refresh"/>.
        /// </summary>
        public bool HideCoveredFaces { get; set; } = true;

        /// <summary>
        /// The size of the gaps that open on the outer side of a bend, between voxels that are still joined. 1 (default): the sides of a gap are where the bodies
        /// put them. Above 1 exaggerates. 0: joined voxels always meet. A gap starts to open where the two voxels' points for a shared corner are 0.03 cells apart
        /// along the axis of their joined face, and is fully open at 0.15 cells; a large stretch without a bend opens gaps too. A change applies at the next
        /// <see cref="Update"/>.
        /// </summary>
        public float GapScale { get; set; } = 1f;

        /// <summary>
        /// How much the material narrows across the direction in which joined voxels are stretched apart, like a Poisson's ratio (default 0.5; 0 = off; voxels that
        /// are pressed together widen). Each voxel draws its corners nearer to its own center, so each side of an object moves in by about Narrowing * strain *
        /// cellSize / 2, however thick the object is. A change applies at the next <see cref="Update"/>.
        /// </summary>
        public float Narrowing { get; set; } = 0.5f;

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
        /// <param name="cellSize">The edge of a cell, in meters. A body can be smaller than the cell.</param>
        /// <param name="joints">Constraint indices of the joints that hold surfaces together. Joints that do not join two voxels of this object whose cells touch are
        /// ignored, so the list of the whole scene can be given. Leave out hinges and other joints that let two voxels turn: voxels that share a corner are drawn as one piece.</param>
        /// <param name="filledFaces">For each voxel, which faces of its cell are filled by what is drawn for it (bit 0 to 5: -x, +x, -y, +y, -z, +z). A face of a box is
        /// left out only if the neighbor's face towards it is filled. Null means <see cref="AllFaces"/> for every voxel, which is right for boxes; for a voxel that is
        /// drawn as a surface chunk give what <see cref="FindCutFaces"/> returns.</param>
        public void Add(IReadOnlyList<BodyHandle> voxelBodies, IReadOnlyList<int3> cells, float cellSize, IReadOnlyList<int> joints, IReadOnlyList<byte> filledFaces = null)
        {
            ThrowIfDisposed();
            if (voxelBodies == null) throw new ArgumentNullException(nameof(voxelBodies));
            if (cells == null) throw new ArgumentNullException(nameof(cells));
            if (joints == null) throw new ArgumentNullException(nameof(joints));
            if (cells.Count != voxelBodies.Count)
                throw new ArgumentException("There must be one cell for each body.", nameof(cells));
            if (filledFaces != null && filledFaces.Count != voxelBodies.Count)
                throw new ArgumentException("There must be one face mask for each body.", nameof(filledFaces));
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
                voxels.Add(new VoxelRecord { slot = (uint)body.Slot, cellSize = cellSize, filled = filledFaces != null ? filledFaces[i] : AllFaces });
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
        /// Gives the mesh that the box shader draws the voxels with: <see cref="Update"/> deforms it for every voxel. Without it the box shader draws every box
        /// rigidly. It must be a cube of edge 1 around the origin whose vertices are at the corners (Unity's cube primitive), drawn with a base vertex of 0.
        /// </summary>
        public void SetBoxMesh(Mesh mesh)
        {
            ThrowIfDisposed();
            if (mesh == null) throw new ArgumentNullException(nameof(mesh));
            Vector3[] positions = mesh.vertices;
            Vector3[] normals = mesh.normals;
            if (positions.Length == 0 || normals.Length != positions.Length)
                throw new ArgumentException("The mesh needs vertices with normals, and must be readable.", nameof(mesh));
            var vertices = new BoxMeshVertex[positions.Length];
            for (int i = 0; i < vertices.Length; i++)
                vertices[i] = new BoxMeshVertex { position = positions[i], normal = normals[i] };
            boxMeshBuffer?.Release();
            boxMeshBuffer = NewBuffer(vertices.Length, 24);
            boxMeshBuffer.SetData(vertices);
            boxVertexCount = vertices.Length;
            boxVerticesBuffer?.Release();
            boxVerticesBuffer = null;
        }

        /// <summary>
        /// Gives the vertices of the mesh that the block chunk shader draws, in the order of the mesh: <see cref="Update"/> deforms those of the blocks that are
        /// voxels. Without them the chunk shader draws every chunk rigidly.
        /// </summary>
        /// <param name="positions">The position of each vertex, relative to the center of its block.</param>
        /// <param name="normals">The normal of each vertex.</param>
        /// <param name="blocks">The TEXCOORD0 of each vertex (<see cref="ChunkBlock"/>).</param>
        /// <param name="blockInstances">The buffer the chunk material has as _Instances (32 bytes per block, the body slot first). It stays the caller's.</param>
        public void SetChunkVertices(IReadOnlyList<float3> positions, IReadOnlyList<float3> normals, IReadOnlyList<uint> blocks, GraphicsBuffer blockInstances)
        {
            ThrowIfDisposed();
            if (positions == null) throw new ArgumentNullException(nameof(positions));
            if (normals == null) throw new ArgumentNullException(nameof(normals));
            if (blocks == null) throw new ArgumentNullException(nameof(blocks));
            if (blockInstances == null) throw new ArgumentNullException(nameof(blockInstances));
            if (positions.Count == 0 || normals.Count != positions.Count || blocks.Count != positions.Count)
                throw new ArgumentException("There must be one position, normal and block number for each vertex, and at least one vertex.");
            var vertices = new ChunkMeshVertex[positions.Count];
            for (int i = 0; i < vertices.Length; i++)
                vertices[i] = new ChunkMeshVertex { position = positions[i], normal = normals[i], block = blocks[i] };
            chunkMeshBuffer?.Release();
            chunkMeshBuffer = NewBuffer(vertices.Length, 28);
            chunkMeshBuffer.SetData(vertices);
            chunkBlocksBuffer = blockInstances;
            chunkVertexCount = vertices.Length;
            chunkVerticesBuffer?.Release();
            chunkVerticesBuffer = null;
        }

        /// <summary>
        /// Finds the cut faces of one surface chunk: the triangles that lie on a face of the chunk's cell and point out of it. The draw shader can leave them out
        /// while the voxel across the face is joined; give their vertices <see cref="ChunkBlock"/> with the face.
        /// </summary>
        /// <param name="positions">The vertices of the chunk, relative to the center of its cell.</param>
        /// <param name="normals">The normal of each vertex.</param>
        /// <param name="triangles">Three indices into <paramref name="positions"/> for each triangle.</param>
        /// <param name="cellSize">The edge of the cell, in meters.</param>
        /// <param name="triangleFaces">One entry for each triangle: the face (0 to 5: -x, +x, -y, +y, -z, +z) of a cut face, else -1.</param>
        /// <returns>The faces of the cell that the cut faces fill completely: the mask of <see cref="Add"/> for this voxel.</returns>
        public static byte FindCutFaces(IReadOnlyList<float3> positions, IReadOnlyList<float3> normals, IReadOnlyList<int> triangles, float cellSize, int[] triangleFaces)
        {
            if (positions == null) throw new ArgumentNullException(nameof(positions));
            if (normals == null) throw new ArgumentNullException(nameof(normals));
            if (triangles == null) throw new ArgumentNullException(nameof(triangles));
            if (triangleFaces == null) throw new ArgumentNullException(nameof(triangleFaces));
            if (triangleFaces.Length < triangles.Count / 3)
                throw new ArgumentException("triangleFaces needs one entry for each triangle.", nameof(triangleFaces));

            float half = 0.5f * cellSize;
            float tolerance = 1e-4f * cellSize; // below the 3e-4 cells by which the voxelizer moves the mesh off the lattice, above the rounding of a file
            var area = new float[6];
            for (int t = 0; t < triangles.Count / 3; t++)
            {
                int i = triangles[3 * t], j = triangles[3 * t + 1], k = triangles[3 * t + 2];
                float3 a = positions[i], b = positions[j], c = positions[k];
                triangleFaces[t] = -1;
                // All of it in the cell's own square: a piece that reaches out of the cell can have faces on the same planes, which the neighbor does not cover.
                if (math.any(math.max(math.abs(a), math.max(math.abs(b), math.abs(c))) > half + tolerance))
                    continue;
                for (int face = 0; face < 6; face++)
                {
                    int axis = face >> 1;
                    float side = (face & 1) != 0 ? 1f : -1f;
                    if (math.abs(a[axis] - side * half) > tolerance || math.abs(b[axis] - side * half) > tolerance || math.abs(c[axis] - side * half) > tolerance)
                        continue;
                    if (side * normals[i][axis] < 0.999f || side * normals[j][axis] < 0.999f || side * normals[k][axis] < 0.999f)
                        continue;
                    triangleFaces[t] = face;
                    area[face] += 0.5f * math.length(math.cross(b - a, c - a));
                    break;
                }
            }

            int filled = 0;
            for (int face = 0; face < 6; face++)
                if (area[face] > 0.999f * cellSize * cellSize)
                    filled |= 1 << face;
            return (byte)filled;
        }

        /// <summary>The TEXCOORD0 of a vertex of the block chunk shader: the block number, and the face if the vertex belongs to a cut face.</summary>
        /// <param name="block">The number of the block, below 2^29.</param>
        /// <param name="face">The face of <see cref="FindCutFaces"/>, or -1.</param>
        public static uint ChunkBlock(uint block, int face) => face < 0 ? block : block | (uint)(face + 1) << ChunkFaceShift;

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

            // Which faces are covered at each corner, from the labels. Update leaves out the faces that are covered at all of their corners and have no gap.
            coveredCurrent = HideCoveredFaces;
            if (!coveredCurrent)
                return;
            BindTopology(coveredKernel);
            shader.SetBuffer(coveredKernel, LabelsId, labelsBuffer);
            shader.SetBuffer(coveredKernel, CornerCoveredId, coveredBuffer);
            AvbdDispatch.Linear(shader, coveredKernel, cornerMembers.Count);
        }

        /// <summary>
        /// Computes the corners from the poses that are drawn (<see cref="AvbdBodyBuffers.RenderState"/>) and deforms the vertices of the meshes to them: the main and
        /// the shadow passes draw those. Call it once per frame, before the bodies are drawn, after the steps of the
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
            shader.SetBuffer(cornersKernel, CornerOpenId, openBuffer);
            shader.SetVector(ShapeId, new Vector4(Mathf.Max(0f, GapScale), Mathf.Max(0f, Narrowing), 0f, 0f));
            AvbdDispatch.Linear(shader, cornersKernel, cornerMembers.Count);

            // The faces that nothing can see: they depend on the gaps, which the corners just found.
            if (coveredCurrent)
            {
                shader.SetBuffer(hiddenKernel, CornerCoveredId, coveredBuffer);
                shader.SetBuffer(hiddenKernel, CornerOpenId, openBuffer);
                shader.SetBuffer(hiddenKernel, HiddenFacesId, hiddenBuffer);
                AvbdDispatch.Linear(shader, hiddenKernel, voxels.Count);
                hiddenWritten = true;
            }
            else if (hiddenWritten)
            {
                hiddenBuffer.SetData(new uint[voxels.Count]); // show the faces that were left out
                hiddenWritten = false;
            }

            if (SmoothLighting)
            {
                BindTopology(framesKernel);
                shader.SetBuffer(framesKernel, LabelsId, labelsBuffer);
                shader.SetBuffer(framesKernel, CornerPositionsId, positionsBuffer);
                shader.SetBuffer(framesKernel, CornerFramesId, framesBuffer);
                shader.SetBuffer(framesKernel, CornerOpenId, openBuffer);
                AvbdDispatch.Linear(shader, framesKernel, cornerMembers.Count);
            }
            DeformVertices();
        }

        // The finished vertices, from the corners and frames.
        void DeformVertices()
        {
            EnsureVertexBuffers();
            shader.SetInt(DrawSmoothLightingId, SmoothLighting ? 1 : 0);
            shader.SetInt(BoxVertexCountId, boxVertexCount);
            if (boxVertexCount > 0)
            {
                BindDeform(boxVerticesKernel);
                shader.SetBuffer(boxVerticesKernel, BoxMeshId, boxMeshBuffer);
                shader.SetBuffer(boxVerticesKernel, BoxVerticesId, boxVerticesBuffer);
                AvbdDispatch.Linear(shader, boxVerticesKernel, voxels.Count);
            }
            if (chunkVertexCount > 0)
            {
                BindDeform(chunkVerticesKernel);
                shader.SetBuffer(chunkVerticesKernel, DrawVoxelOfSlotId, voxelOfSlotBuffer);
                shader.SetBuffer(chunkVerticesKernel, ChunkMeshId, chunkMeshBuffer);
                shader.SetBuffer(chunkVerticesKernel, ChunkBlocksId, chunkBlocksBuffer);
                shader.SetBuffer(chunkVerticesKernel, ChunkVerticesId, chunkVerticesBuffer);
                AvbdDispatch.Linear(shader, chunkVerticesKernel, chunkVertexCount);
            }
        }

        // What AvbdVoxelSurface.hlsl reads, for the two kernels that deform.
        void BindDeform(int kernel)
        {
            shader.SetBuffer(kernel, DrawPositionsId, positionsBuffer);
            shader.SetBuffer(kernel, DrawFramesId, framesBuffer);
            shader.SetBuffer(kernel, DrawHiddenFacesId, hiddenBuffer);
        }

        // Call after EnsureBuilt. A mesh that was not given gets one unused element, so that a material always has a buffer.
        void EnsureVertexBuffers()
        {
            if (boxVerticesBuffer == null)
            {
                int count = Math.Max(1, voxels.Count * boxVertexCount);
                boxVerticesBuffer = NewBuffer(count, 16);
                boxVerticesBuffer.SetData(new uint4[count]);
            }
            if (chunkVerticesBuffer == null)
            {
                int count = Math.Max(1, chunkVertexCount);
                chunkVerticesBuffer = NewBuffer(count, 16);
                chunkVerticesBuffer.SetData(new uint4[count]);
            }
        }

        /// <summary>
        /// Makes a material of the package's box or chunk shader draw with the surface: binds the finished vertices and enables <see cref="Keyword"/>. Call it after the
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
            EnsureVertexBuffers();
            material.SetBuffer(DrawVoxelOfSlotId, voxelOfSlotBuffer);
            material.SetBuffer(DrawHiddenFacesId, hiddenBuffer);
            material.SetBuffer(DrawBoxVerticesId, boxVerticesBuffer);
            material.SetBuffer(DrawChunkVerticesId, chunkVerticesBuffer);
            material.SetInteger(BoxVertexCountId, boxVertexCount);
            material.SetInteger(ChunkVertexCountId, chunkVertexCount);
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
            boxMeshBuffer?.Release();
            chunkMeshBuffer?.Release();
            boxMeshBuffer = chunkMeshBuffer = chunkBlocksBuffer = null;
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
            framesBuffer = NewBuffer(voxels.Count * 8, 20);
            framesBuffer.SetData(new FrameRecord[voxels.Count * 8]);

            openBuffer = NewBuffer(voxels.Count * 8, 8);
            openBuffer.SetData(new float2[voxels.Count * 8]);

            // Nothing is hidden until the first Refresh.
            coveredCurrent = false;
            coveredBuffer = NewBuffer(voxels.Count * 8, 4);
            coveredBuffer.SetData(new uint[voxels.Count * 8]);
            hiddenBuffer = NewBuffer(voxels.Count, 4);
            hiddenBuffer.SetData(new uint[voxels.Count]);
            hiddenWritten = false;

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
            coveredBuffer?.Release();
            hiddenBuffer?.Release();
            openBuffer?.Release();
            boxVerticesBuffer?.Release();
            chunkVerticesBuffer?.Release();
            boxVerticesBuffer = chunkVerticesBuffer = null;
            cornersBuffer = membersBuffer = linksBuffer = voxelsBuffer = labelsBuffer = positionsBuffer = framesBuffer = voxelOfSlotBuffer = null;
            coveredBuffer = hiddenBuffer = openBuffer = null;
            built = false;
        }
    }
}
