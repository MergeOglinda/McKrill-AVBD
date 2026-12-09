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
        /// <summary>The command buffer the step is being recorded into, or null.</summary>
        public static CommandBuffer Current;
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
            CommandBuffer cmd = AvbdRecording.Current;
            if (cmd != null)
                cmd.SetComputeBufferParam(Asset, kernel, id, buffer);
            else
                Asset.SetBuffer(kernel, id, buffer);
        }

        public void SetInt(int id, int value)
        {
            CommandBuffer cmd = AvbdRecording.Current;
            if (cmd != null)
                cmd.SetComputeIntParam(Asset, id, value);
            else
                Asset.SetInt(id, value);
        }

        public void SetVector(int id, Vector4 value)
        {
            CommandBuffer cmd = AvbdRecording.Current;
            if (cmd != null)
                cmd.SetComputeVectorParam(Asset, id, value);
            else
                Asset.SetVector(id, value);
        }

        public void Dispatch(int kernel, int groupsX, int groupsY, int groupsZ)
        {
            CommandBuffer cmd = AvbdRecording.Current;
            if (cmd != null)
                cmd.DispatchCompute(Asset, kernel, groupsX, groupsY, groupsZ);
            else
                Asset.Dispatch(kernel, groupsX, groupsY, groupsZ);
        }

        public void DispatchIndirect(int kernel, GraphicsBuffer arguments, uint offset)
        {
            CommandBuffer cmd = AvbdRecording.Current;
            if (cmd != null)
                cmd.DispatchCompute(Asset, kernel, arguments, offset);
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
            CommandBuffer cmd = AvbdRecording.Current;
            if (cmd != null)
                cmd.EnableKeyword(Asset, KeywordOf(Asset, name));
            else
                Asset.EnableKeyword(name);
        }

        public void DisableKeyword(string name)
        {
            CommandBuffer cmd = AvbdRecording.Current;
            if (cmd != null)
                cmd.DisableKeyword(Asset, KeywordOf(Asset, name));
            else
                Asset.DisableKeyword(name);
        }
    }
}
