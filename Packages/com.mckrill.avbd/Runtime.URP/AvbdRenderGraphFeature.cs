using System.Collections.Generic;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.Rendering.RenderGraphModule;
using UnityEngine.Rendering.Universal;

namespace McKrill.Avbd.URP
{
    /// <summary>
    /// Runs the physics step of a solver with <see cref="AvbdSolver.OverlapStepWithRendering"/> inside the URP render graph, right in front of the shadow pass, so that the copy of
    /// the poses that the frame draws (<see cref="AvbdBodyBuffers.RenderState"/>) and the shadow pass follow each other on the graphics queue, and the step itself runs
    /// on the async compute queue beside them. Add it to the renderer asset's list of renderer features (Add Renderer Feature, AVBD Step); it does nothing for solvers that do not use
    /// the option. Without it, or in a frame where no camera renders, the solver runs the step from <see cref="AvbdSolver.Step"/> as it does without a render graph.
    ///
    /// Three passes per rendered frame, for the solvers whose step is queued:
    ///   1. Copy (graphics queue, before the shadow passes): the poses of the end of the step before go into RenderState.
    ///   2. Step (async compute queue): every dispatch of the step. It reads RenderState in the graph's view, so the graph makes it wait for the copy, and writes a token buffer.
    ///   3. Join (graphics queue, after rendering): reads the token, so the graph makes the graphics queue wait for the step here, in the frame, and no fence has to be kept across frames.
    /// The shadow and main passes read only RenderState, which the step does not write, and nothing orders them against the step, so they run beside it.
    /// </summary>
    [DisallowMultipleRendererFeature("AVBD Step")]
    public sealed class AvbdRenderGraphFeature : ScriptableRendererFeature
    {
        // What the three passes share for one camera's frame.
        sealed class FrameState
        {
            public readonly List<AvbdSolver> solvers = new List<AvbdSolver>();
            public readonly List<BufferHandle> renderStates = new List<BufferHandle>(); // one per solver, imported once so that the passes share the handle (the graph tracks the handle)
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
                renderPassEvent = RenderPassEvent.BeforeRendering; // the first event: before every pass of URP, so before the shadow passes
            }

            public override void RecordRenderGraph(RenderGraph renderGraph, ContextContainer frameData)
            {
                FrameState frame = owner.frame;
                frame.active = false;
                frame.solvers.Clear();
                frame.renderStates.Clear();

                UniversalCameraData camera = frameData.Get<UniversalCameraData>();
                if (camera.cameraType != CameraType.Game && camera.cameraType != CameraType.SceneView)
                    return; // preview and reflection cameras leave the step for a camera that draws the bodies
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
                renderPassEvent = RenderPassEvent.BeforeRendering; // after the copy pass: passes of the same event keep the order in which they were added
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
                        builder.UseBuffer(frame.renderStates[i], AccessFlags.Read);     // waits for the copy of the poses
                        builder.UseBuffer(frame.token, AccessFlags.Write);    // what the join pass waits for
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
            // The order of adding is the order of the passes within one event.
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

        // One word that the step pass "writes" and the join pass "reads": the render graph's way of knowing that the second must wait for the first.
        GraphicsBuffer EnsureToken()
        {
            token ??= new GraphicsBuffer(GraphicsBuffer.Target.Structured, 1, sizeof(uint));
            return token;
        }
    }

    /// <summary>Records the stages' commands into the command buffer of a render graph compute pass.</summary>
    internal sealed class ComputeRecorder : AvbdRecorder
    {
        readonly ComputeCommandBuffer cmd;

        public ComputeRecorder(ComputeCommandBuffer cmd) => this.cmd = cmd;

        public override void SetBuffer(ComputeShader shader, int kernel, int id, GraphicsBuffer buffer) => cmd.SetComputeBufferParam(shader, kernel, id, buffer);

        // A render graph command buffer takes a texture only as a TextureHandle, which a texture from outside the graph is not. The binding goes on the shader itself instead: the
        // command buffer does not set it, so the dispatch uses the one the shader holds. The only texture is the terrain's, which does not change while a step is recorded.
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
