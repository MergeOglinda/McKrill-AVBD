using UnityEngine;

namespace McKrill.Avbd
{
    public sealed class AvbdShaderSet : ScriptableObject
    {
        public const string ResourcePath = "McKrill.Avbd/AvbdShaderSet";

        [SerializeField] ComputeShader smoke;
        [SerializeField] ComputeShader bodyEdits;
        [SerializeField] ComputeShader predict;
        [SerializeField] ComputeShader primal;
        [SerializeField] ComputeShader dual;
        [SerializeField] ComputeShader velocity;
        [SerializeField] ComputeShader narrowphase;
        [SerializeField] ComputeShader heightfieldNarrowphase;
        [SerializeField] ComputeShader coloring;
        [SerializeField] ComputeShader broadphase;
        [SerializeField] ComputeShader lists;
        [SerializeField] ComputeShader raycast;
        [SerializeField] ComputeShader groupLabel;
        [SerializeField] ComputeShader groupMove;
        [SerializeField] ComputeShader groupRotate;
        [SerializeField] ComputeShader voxelSurface;
        [SerializeField] ComputeShader sleep;
        [SerializeField] ComputeShader islands;
        [SerializeField] Shader instancedBoxes;
        [SerializeField] Shader blockChunks;

        public ComputeShader Smoke => smoke;

        public ComputeShader BodyEdits => bodyEdits;

        public ComputeShader Predict => predict;

        public ComputeShader Primal => primal;

        public ComputeShader Dual => dual;

        public ComputeShader Velocity => velocity;

        public ComputeShader Narrowphase => narrowphase;

        public ComputeShader HeightfieldNarrowphase => heightfieldNarrowphase;

        public ComputeShader Coloring => coloring;

        public ComputeShader Broadphase => broadphase;

        public ComputeShader Lists => lists;

        public ComputeShader Raycast => raycast;

        public ComputeShader GroupLabel => groupLabel;

        public ComputeShader GroupMove => groupMove;

        public ComputeShader GroupRotate => groupRotate;

        public ComputeShader VoxelSurface => voxelSurface;


        public ComputeShader Sleep => sleep;

        public ComputeShader Islands => islands;

        public Shader InstancedBoxes => instancedBoxes;

        public Shader BlockChunks => blockChunks;

        public static AvbdShaderSet Load()
        {
            return Resources.Load<AvbdShaderSet>(ResourcePath);
        }
    }
}
