using System.Collections.Generic;
using UnityEngine;
using UnityEngine.Rendering;

namespace McKrill.Avbd
{
    /// <summary>
    /// Where the compute calls of the step go. Null (the default) means the GPU's graphics queue, right away, like a plain ComputeShader. While
    /// <see cref="AvbdSolver"/> records a step for the async compute queue (<see cref="AvbdSolver.OverlapStepWithRendering"/>) it holds that step's command
    /// buffer, and every <see cref="Cs"/> call becomes a command in it. Main thread only, like the solver.
    /// </summary>
    internal static class AvbdRecording
    {
        /// <summary>Where the step is being recorded to, or null.</summary>
        public static AvbdRecorder Current;
    }

    /// <summary>
    /// The commands of a recorded step, as the stages issue them. <see cref="CommandBufferRecorder"/> puts them into a <see cref="CommandBuffer"/> (the solver's own async
    /// command buffer); the URP render graph feature (Runtime.URP) puts them into the command buffer of a render graph compute pass, which has a different type.
    /// </summary>
    internal abstract class AvbdRecorder
    {
        public abstract void SetBuffer(ComputeShader shader, int kernel, int id, GraphicsBuffer buffer);
        public abstract void SetInt(ComputeShader shader, int id, int value);
        public abstract void SetVector(ComputeShader shader, int id, Vector4 value);
        public abstract void Dispatch(ComputeShader shader, int kernel, int groupsX, int groupsY, int groupsZ);
        public abstract void DispatchIndirect(ComputeShader shader, int kernel, GraphicsBuffer arguments, uint offset);
        public abstract void EnableKeyword(ComputeShader shader, LocalKeyword keyword);
        public abstract void DisableKeyword(ComputeShader shader, LocalKeyword keyword);

        /// <summary>True if the commands can include an upload of CPU data into a buffer (<see cref="SetBufferData"/>).</summary>
        public virtual bool CanUpload => false;

        public virtual void SetBufferData(GraphicsBuffer buffer, System.Array data, int sourceStart, int bufferStart, int count) =>
            throw new System.NotSupportedException("This recorder cannot upload data.");
    }

    /// <summary>Records into a plain <see cref="CommandBuffer"/>.</summary>
    internal sealed class CommandBufferRecorder : AvbdRecorder
    {
        public CommandBuffer Cmd;

        public override void SetBuffer(ComputeShader shader, int kernel, int id, GraphicsBuffer buffer) => Cmd.SetComputeBufferParam(shader, kernel, id, buffer);
        public override void SetInt(ComputeShader shader, int id, int value) => Cmd.SetComputeIntParam(shader, id, value);
        public override void SetVector(ComputeShader shader, int id, Vector4 value) => Cmd.SetComputeVectorParam(shader, id, value);
        public override void Dispatch(ComputeShader shader, int kernel, int groupsX, int groupsY, int groupsZ) => Cmd.DispatchCompute(shader, kernel, groupsX, groupsY, groupsZ);
        public override void DispatchIndirect(ComputeShader shader, int kernel, GraphicsBuffer arguments, uint offset) => Cmd.DispatchCompute(shader, kernel, arguments, offset);
        public override void EnableKeyword(ComputeShader shader, LocalKeyword keyword) => Cmd.EnableKeyword(shader, keyword);
        public override void DisableKeyword(ComputeShader shader, LocalKeyword keyword) => Cmd.DisableKeyword(shader, keyword);

        public override bool CanUpload => true;
        public override void SetBufferData(GraphicsBuffer buffer, System.Array data, int sourceStart, int bufferStart, int count) => Cmd.SetBufferData(buffer, data, sourceStart, bufferStart, count);
    }

    /// <summary>
    /// A CPU-to-GPU upload that goes into the commands of the step while one is being recorded, and is made at once otherwise. A recorded upload runs where the commands run (the
    /// compute queue), ahead of the dispatches recorded after it, so the graphics queue is not asked to copy anything that the rendering would then be queued in front of or behind.
    /// While recording, the range is copied into an array of its own first: the caller reuses its arrays, and the commands run later.
    /// </summary>
    internal static class AvbdUpload
    {
        public static void Set<T>(GraphicsBuffer buffer, T[] data, int sourceStart, int bufferStart, int count) where T : struct
        {
            if (count <= 0)
                return;
            AvbdRecorder recorder = AvbdRecording.Current;
            if (recorder != null && recorder.CanUpload)
            {
                var copy = new T[count];
                System.Array.Copy(data, sourceStart, copy, 0, count);
                recorder.SetBufferData(buffer, copy, 0, bufferStart, count);
            }
            else
                buffer.SetData(data, sourceStart, bufferStart, count);
        }
    }

    /// <summary>
    /// A compute shader as the solver's stages use it: the same calls as <see cref="ComputeShader"/> (SetBuffer, SetInt, SetVector, Dispatch,
    /// DispatchIndirect, the keywords), which run at once, or are recorded into <see cref="AvbdRecording.Current"/> if there is one. The choice is made at every
    /// call, not when the struct is made, so a stage keeps one in a field and works in both modes. A ComputeShader converts to it implicitly; the other
    /// way is deliberately not provided, because a call that went through the plain shader would run at once even in the middle of a recorded step
    /// (use <see cref="Asset"/> for what only needs the asset, like FindKernel, which is also here).
    /// </summary>
    internal readonly struct Cs
    {
        /// <summary>The compute shader asset.</summary>
        public readonly ComputeShader Asset;

        public Cs(ComputeShader shader) => Asset = shader;

        public static implicit operator Cs(ComputeShader shader) => new Cs(shader);

        public int FindKernel(string name) => Asset.FindKernel(name);

        public void SetBuffer(int kernel, int id, GraphicsBuffer buffer)
        {
            AvbdRecorder cmd = AvbdRecording.Current;
            if (cmd != null)
                cmd.SetBuffer(Asset, kernel, id, buffer);
            else
                Asset.SetBuffer(kernel, id, buffer);
        }

        public void SetInt(int id, int value)
        {
            AvbdRecorder cmd = AvbdRecording.Current;
            if (cmd != null)
                cmd.SetInt(Asset, id, value);
            else
                Asset.SetInt(id, value);
        }

        public void SetVector(int id, Vector4 value)
        {
            AvbdRecorder cmd = AvbdRecording.Current;
            if (cmd != null)
                cmd.SetVector(Asset, id, value);
            else
                Asset.SetVector(id, value);
        }

        public void Dispatch(int kernel, int groupsX, int groupsY, int groupsZ)
        {
            AvbdRecorder cmd = AvbdRecording.Current;
            if (cmd != null)
                cmd.Dispatch(Asset, kernel, groupsX, groupsY, groupsZ);
            else
                Asset.Dispatch(kernel, groupsX, groupsY, groupsZ);
        }

        public void DispatchIndirect(int kernel, GraphicsBuffer arguments, uint offset)
        {
            AvbdRecorder cmd = AvbdRecording.Current;
            if (cmd != null)
                cmd.DispatchIndirect(Asset, kernel, arguments, offset);
            else
                Asset.DispatchIndirect(kernel, arguments, offset);
        }

        // The keywords of the compute shaders are local ones. A command buffer takes a LocalKeyword, which is made from the name once per shader.
        static readonly Dictionary<(ComputeShader, string), LocalKeyword> Keywords = new Dictionary<(ComputeShader, string), LocalKeyword>();

        static LocalKeyword KeywordOf(ComputeShader shader, string name)
        {
            if (!Keywords.TryGetValue((shader, name), out LocalKeyword keyword))
            {
                keyword = new LocalKeyword(shader, name);
                Keywords[(shader, name)] = keyword;
            }
            return keyword;
        }

        public void EnableKeyword(string name)
        {
            AvbdRecorder cmd = AvbdRecording.Current;
            if (cmd != null)
                cmd.EnableKeyword(Asset, KeywordOf(Asset, name));
            else
                Asset.EnableKeyword(name);
        }

        public void DisableKeyword(string name)
        {
            AvbdRecorder cmd = AvbdRecording.Current;
            if (cmd != null)
                cmd.DisableKeyword(Asset, KeywordOf(Asset, name));
            else
                Asset.DisableKeyword(name);
        }
    }
}
