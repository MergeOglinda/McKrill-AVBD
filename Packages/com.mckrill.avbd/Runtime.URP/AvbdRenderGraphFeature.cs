using System.Collections.Generic;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.Rendering.RenderGraphModule;
using UnityEngine.Rendering.Universal;

namespace McKrill.Avbd.URP
{
    [DisallowMultipleRendererFeature("AVBD Step")]
    public sealed class AvbdRenderGraphFeature : ScriptableRendererFeature
    {
        sealed class FrameState
        {
            public readonly List<AvbdSolver> solvers = new List<AvbdSolver>();
            public readonly List<BufferHandle> renderStates = new List<BufferHandle>();
            public BufferHandle token;
            public bool active;
        }

        sealed class PassData
        {
            public AvbdSolver solver;
        }

        sealed class CopyPass : ScriptableRenderPass
        {
            readonly AvbdRenderGraphFeature owner;

            public CopyPass(AvbdRenderGraphFeature owner)
            {
                this.owner = owner;
                profilingSampler = new ProfilingSampler("AVBD copy poses");
                renderPassEvent = RenderPassEvent.BeforeRendering;
            }

            public override void RecordRenderGraph(RenderGraph renderGraph, ContextContainer frameData)
            {
                FrameState frame = owner.frame;
                frame.active = false;
                frame.solvers.Clear();
                frame.renderStates.Clear();

                UniversalCameraData camera = frameData.Get<UniversalCameraData>();
                if (camera.cameraType != CameraType.Game && camera.cameraType != CameraType.SceneView)
                    return;
                AvbdRenderGraphStep.TakeAll(frame.solvers);
                if (frame.solvers.Count == 0)
                    return;

                frame.active = true;
                frame.token = renderGraph.ImportBuffer(owner.EnsureToken());

                for (int i = 0; i < frame.solvers.Count; i++)
                {
                    AvbdSolver solver = frame.solvers[i];
                    BufferHandle renderState = renderGraph.ImportBuffer(solver.RenderStateBuffer);
                    frame.renderStates.Add(renderState);
                    using (IComputeRenderGraphBuilder builder = renderGraph.AddComputePass("AVBD copy poses", out PassData data, profilingSampler))
                    {
                        data.solver = solver;
                        builder.UseBuffer(renderState, AccessFlags.Write);
                        builder.AllowPassCulling(false);
                        builder.SetRenderFunc(static (PassData d, ComputeGraphContext context) =>
                            d.solver.RecordRenderStateCopy(new ComputeRecorder(context.cmd)));
                    }
                }
            }
        }

        sealed class StepPass : ScriptableRenderPass
        {
            readonly AvbdRenderGraphFeature owner;

            public StepPass(AvbdRenderGraphFeature owner)
            {
                this.owner = owner;
                profilingSampler = new ProfilingSampler("AVBD step (async compute)");
                renderPassEvent = RenderPassEvent.BeforeRendering;
            }

            public override void RecordRenderGraph(RenderGraph renderGraph, ContextContainer frameData)
            {
                FrameState frame = owner.frame;
                if (!frame.active)
                    return;

                for (int i = 0; i < frame.solvers.Count; i++)
                {
                    using (IComputeRenderGraphBuilder builder = renderGraph.AddComputePass("AVBD step (async compute)", out PassData data, profilingSampler))
                    {
                        data.solver = frame.solvers[i];
                        builder.EnableAsyncCompute(true);
                        builder.UseBuffer(frame.renderStates[i], AccessFlags.Read);
                        builder.UseBuffer(frame.token, AccessFlags.Write);
                        builder.AllowPassCulling(false);
                        builder.SetRenderFunc(static (PassData d, ComputeGraphContext context) =>
                            d.solver.RecordStepInRenderGraph(new ComputeRecorder(context.cmd)));
                    }
                }
            }
        }

        sealed class JoinPass : ScriptableRenderPass
        {
            readonly AvbdRenderGraphFeature owner;

            public JoinPass(AvbdRenderGraphFeature owner)
            {
                this.owner = owner;
                profilingSampler = new ProfilingSampler("AVBD join");
                renderPassEvent = RenderPassEvent.AfterRendering;
            }

            public override void RecordRenderGraph(RenderGraph renderGraph, ContextContainer frameData)
            {
                FrameState frame = owner.frame;
                if (!frame.active)
                    return;
                using (IComputeRenderGraphBuilder builder = renderGraph.AddComputePass("AVBD join", out PassData data, profilingSampler))
                {
                    builder.UseBuffer(frame.token, AccessFlags.Read);
                    builder.AllowPassCulling(false);
                    builder.SetRenderFunc(static (PassData d, ComputeGraphContext context) => { });
                }
                frame.active = false;
            }
        }

        readonly FrameState frame = new FrameState();
        CopyPass copyPass;
        StepPass stepPass;
        JoinPass joinPass;
        GraphicsBuffer token;
        bool counted;

        public override void Create()
        {
            copyPass = new CopyPass(this);
            stepPass = new StepPass(this);
            joinPass = new JoinPass(this);
            if (!counted)
            {
                counted = true;
                AvbdRenderGraphStep.FeatureCount++;
            }
        }

        public override void AddRenderPasses(ScriptableRenderer renderer, ref RenderingData renderingData)
        {
            renderer.EnqueuePass(copyPass);
            renderer.EnqueuePass(stepPass);
            renderer.EnqueuePass(joinPass);
        }

        protected override void Dispose(bool disposing)
        {
            if (counted)
            {
                counted = false;
                AvbdRenderGraphStep.FeatureCount--;
            }
            token?.Release();
            token = null;
        }

        GraphicsBuffer EnsureToken()
        {
            token ??= new GraphicsBuffer(GraphicsBuffer.Target.Structured, 1, sizeof(uint));
            return token;
        }
    }

    internal sealed class ComputeRecorder : AvbdRecorder
    {
        readonly ComputeCommandBuffer cmd;

        public ComputeRecorder(ComputeCommandBuffer cmd) => this.cmd = cmd;

        public override void SetBuffer(ComputeShader shader, int kernel, int id, GraphicsBuffer buffer) => cmd.SetComputeBufferParam(shader, kernel, id, buffer);

        public override void SetTexture(ComputeShader shader, int kernel, int id, Texture texture) => shader.SetTexture(kernel, id, texture);
        public override void SetInt(ComputeShader shader, int id, int value) => cmd.SetComputeIntParam(shader, id, value);
        public override void SetVector(ComputeShader shader, int id, Vector4 value) => cmd.SetComputeVectorParam(shader, id, value);
        public override void SetInts(ComputeShader shader, int id, int x, int y, int z, int w) => cmd.SetComputeIntParams(shader, id, x, y, z, w);
        public override void Dispatch(ComputeShader shader, int kernel, int groupsX, int groupsY, int groupsZ) => cmd.DispatchCompute(shader, kernel, groupsX, groupsY, groupsZ);
        public override void DispatchIndirect(ComputeShader shader, int kernel, GraphicsBuffer arguments, uint offset) => cmd.DispatchCompute(shader, kernel, arguments, offset);
        public override void EnableKeyword(ComputeShader shader, LocalKeyword keyword) => cmd.EnableKeyword(shader, keyword);
        public override void DisableKeyword(ComputeShader shader, LocalKeyword keyword) => cmd.DisableKeyword(shader, keyword);
    }
}
