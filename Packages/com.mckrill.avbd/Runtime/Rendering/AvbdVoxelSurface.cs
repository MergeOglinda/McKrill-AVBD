using System;
using System.Collections.Generic;
using Unity.Mathematics;
using UnityEngine;

namespace McKrill.Avbd
{
    public sealed class AvbdVoxelSurface : IDisposable
    {
        public const string Keyword = "AVBD_VOXEL_SURFACE";

        struct VoxelRecord
        {
            public uint slot;
            public float cellSize;
            public uint filled;
            public uint reserved;
        }

        struct FrameRecord
        {
            public uint4 a;
            public uint b;
        }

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

        const uint NoVoxel = 0xFFFFFFFFu;
        const int ChunkFaceShift = 29;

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
        static readonly int NarrowingId = Shader.PropertyToID("_SurfaceNarrowing");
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

        GraphicsBuffer boxMeshBuffer, chunkMeshBuffer, chunkBlocksBuffer;
        int boxVertexCount, chunkVertexCount;
        GraphicsBuffer boxVerticesBuffer, chunkVerticesBuffer;

        readonly List<BodyHandle> handles = new List<BodyHandle>();
        readonly List<VoxelRecord> voxels = new List<VoxelRecord>();
        readonly List<int3> cellOfVoxel = new List<int3>();
        readonly Dictionary<int, int> voxelOfSlot = new Dictionary<int, int>();
        readonly List<List<uint>> cornerMembers = new List<List<uint>>();
        readonly List<List<uint2>> cornerLinks = new List<List<uint2>>();

        GraphicsBuffer cornersBuffer, membersBuffer, linksBuffer, voxelsBuffer, labelsBuffer, positionsBuffer, framesBuffer, voxelOfSlotBuffer;
        GraphicsBuffer coveredBuffer, hiddenBuffer;
        bool hiddenWritten;
        VoxelRecord[] voxelData;
        uint[] voxelOfSlotData;
        int seenSolvedSetVersion;
        bool built;
        bool disposed;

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

        public bool SmoothLighting { get; set; } = false;

        public bool HideCoveredFaces { get; set; } = true;

        public float Narrowing { get; set; } = 1f;

        public int VoxelCount => voxels.Count;

        public int CornerCount => cornerMembers.Count;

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

        public static byte FindCutFaces(IReadOnlyList<float3> positions, IReadOnlyList<float3> normals, IReadOnlyList<int> triangles, float cellSize, int[] triangleFaces)
        {
            if (positions == null) throw new ArgumentNullException(nameof(positions));
            if (normals == null) throw new ArgumentNullException(nameof(normals));
            if (triangles == null) throw new ArgumentNullException(nameof(triangles));
            if (triangleFaces == null) throw new ArgumentNullException(nameof(triangleFaces));
            if (triangleFaces.Length < triangles.Count / 3)
                throw new ArgumentException("triangleFaces needs one entry for each triangle.", nameof(triangleFaces));

            float half = 0.5f * cellSize;
            float tolerance = 1e-4f * cellSize;
            var area = new float[6];
            for (int t = 0; t < triangles.Count / 3; t++)
            {
                int i = triangles[3 * t], j = triangles[3 * t + 1], k = triangles[3 * t + 2];
                float3 a = positions[i], b = positions[j], c = positions[k];
                triangleFaces[t] = -1;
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

        public static uint ChunkBlock(uint block, int face) => face < 0 ? block : block | (uint)(face + 1) << ChunkFaceShift;

        public void Refresh()
        {
            ThrowIfDisposed();
            if (voxels.Count == 0)
                return;
            bodies.WaitForAsyncWork();
            bodies.ApplyEdits();
            EnsureBuilt();
            DropRemovedBodies();

            BindTopology(labelsKernel);
            shader.SetBuffer(labelsKernel, LabelsId, labelsBuffer);
            shader.SetBuffer(labelsKernel, LinksId, linksBuffer);
            shader.SetBuffer(labelsKernel, BodyFlagsId, bodies.Flags);
            shader.SetBuffer(labelsKernel, ConstraintsId, constraints.Records);
            AvbdDispatch.Linear(shader, labelsKernel, cornerMembers.Count);

            if (!HideCoveredFaces)
            {
                if (hiddenWritten)
                    hiddenBuffer.SetData(new uint[voxels.Count]);
                hiddenWritten = false;
                return;
            }

            hiddenWritten = true;
            BindTopology(coveredKernel);
            shader.SetBuffer(coveredKernel, LabelsId, labelsBuffer);
            shader.SetBuffer(coveredKernel, CornerCoveredId, coveredBuffer);
            AvbdDispatch.Linear(shader, coveredKernel, cornerMembers.Count);

            shader.SetBuffer(hiddenKernel, CornerCoveredId, coveredBuffer);
            shader.SetBuffer(hiddenKernel, HiddenFacesId, hiddenBuffer);
            AvbdDispatch.Linear(shader, hiddenKernel, voxels.Count);
        }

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
            shader.SetVector(NarrowingId, new Vector4(Mathf.Max(0f, Narrowing), 0f, 0f, 0f));
            AvbdDispatch.Linear(shader, cornersKernel, cornerMembers.Count);

            if (SmoothLighting)
            {
                BindTopology(framesKernel);
                shader.SetBuffer(framesKernel, LabelsId, labelsBuffer);
                shader.SetBuffer(framesKernel, CornerPositionsId, positionsBuffer);
                shader.SetBuffer(framesKernel, CornerFramesId, framesBuffer);
                AvbdDispatch.Linear(shader, framesKernel, cornerMembers.Count);
            }
            DeformVertices();
        }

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

        void BindDeform(int kernel)
        {
            shader.SetBuffer(kernel, DrawPositionsId, positionsBuffer);
            shader.SetBuffer(kernel, DrawFramesId, framesBuffer);
            shader.SetBuffer(kernel, DrawHiddenFacesId, hiddenBuffer);
        }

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

        public static void Unbind(Material material)
        {
            if (material == null) throw new ArgumentNullException(nameof(material));
            material.DisableKeyword(Keyword);
        }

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

            seenSolvedSetVersion = bodies.SolvedSetVersion - 1;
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
            boxVerticesBuffer?.Release();
            chunkVerticesBuffer?.Release();
            boxVerticesBuffer = chunkVerticesBuffer = null;
            cornersBuffer = membersBuffer = linksBuffer = voxelsBuffer = labelsBuffer = positionsBuffer = framesBuffer = voxelOfSlotBuffer = null;
            coveredBuffer = hiddenBuffer = null;
            built = false;
        }
    }
}
