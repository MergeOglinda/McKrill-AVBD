using System;
using System.IO;
using NUnit.Framework;
using Unity.Mathematics;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.Rendering.Universal;
using Object = UnityEngine.Object;

namespace McKrill.Avbd.Tests.Performance
{
    /// <summary>Whether a rendered performance test draws with the shadows of the main light.</summary>
    public enum ShadowMode
    {
        ShadowsOn,
        ShadowsOff,
    }

    /// <summary>The fixed camera of a rendered test, and the shadow distance that covers the scene from there.</summary>
    internal readonly struct RenderView
    {
        public readonly Vector3 position;
        public readonly Quaternion rotation;
        public readonly float shadowDistance;

        RenderView(Vector3 position, Quaternion rotation, float shadowDistance)
        {
            this.position = position;
            this.rotation = rotation;
            this.shadowDistance = shadowDistance;
        }

        public static RenderView LookingAt(Vector3 position, Vector3 target, float shadowDistance)
            => new RenderView(position, Quaternion.LookRotation(target - position), shadowDistance);

        public static RenderView Pitched(Vector3 position, float pitchDegrees, float shadowDistance)
            => new RenderView(position, Quaternion.Euler(pitchDegrees, 0f, 0f), shadowDistance);
    }

    /// <summary>
    /// Draws the bodies of a test scene the way the demos do (one instanced draw for the boxes and one for the spheres, straight from the body state
    /// buffer, with the package's box shader) with a camera of its own into a 1920 x 1080 texture, and waits for the GPU to finish the picture.
    ///
    /// The camera is disabled: it renders only when <see cref="Render"/> is called, so nothing of the editor's own frame is inside a sample, and it works
    /// in batch mode. Everything else of the pipeline is that of the project's active URP asset (anti-aliasing, HDR, render scale, depth and opaque
    /// copies, shadow resolution and cascades), except the shadow distance, which is set to the one of the view and restored at the end. A frame draws
    /// at most once: <see cref="Render"/> queues the draws, which last until the end of the frame.
    /// </summary>
    internal sealed class PerformanceRenderer : IDisposable
    {
        public const int Width = 1920;
        public const int Height = 1080;

        // What the shader reads for each body (32 B, mirrors AvbdInstance in AvbdInstancedBoxes.shader).
        struct InstanceData
        {
            public uint slot;
            public float sizeX, sizeY, sizeZ;
            public float4 color;
        }

        const int InstanceStride = 32;

        readonly AvbdBodyBuffers bodies;
        readonly bool shadows;
        readonly UniversalRenderPipelineAsset pipeline;
        readonly float oldShadowDistance;
        readonly Light oldSun;
        readonly bool oldRunInBackground;
#if UNITY_EDITOR
        readonly bool oldAsyncCompilation;
#endif
        GameObject cameraObject, lightObject;
        Camera camera;
        Light light;
        RenderTexture target;
        Texture2D pixel;
        Material boxMaterial, sphereMaterial;
        Mesh cubeMesh, sphereMesh;
        GraphicsBuffer boxBuffer, sphereBuffer;
        int boxCount, sphereCount;

        public PerformanceRenderer(AvbdBodyBuffers bodies, RenderView view, ShadowMode shadowMode)
        {
            this.bodies = bodies;
            shadows = shadowMode == ShadowMode.ShadowsOn;

            pipeline = GraphicsSettings.currentRenderPipeline as UniversalRenderPipelineAsset;
            if (pipeline == null)
                Assert.Ignore("The rendered performance tests need the Universal Render Pipeline.");
            if (shadows && !pipeline.supportsMainLightShadows)
                Assert.Ignore("The active URP asset has no main light shadows.");
            Shader shader = AvbdShaderSet.Load()?.InstancedBoxes;
            if (shader == null || !shader.isSupported)
                Assert.Ignore("The instanced box shader is missing or not supported on this device.");

            oldShadowDistance = pipeline.shadowDistance;
            oldSun = RenderSettings.sun;
            oldRunInBackground = Application.runInBackground;
            Application.runInBackground = true; // the frames go on while the editor window has no focus
#if UNITY_EDITOR
            // Without this the editor compiles a shader variant in the background and leaves the draw out of the first frames.
            oldAsyncCompilation = UnityEditor.ShaderUtil.allowAsyncCompilation;
            UnityEditor.ShaderUtil.allowAsyncCompilation = false;
#endif
            try
            {
                pipeline.shadowDistance = view.shadowDistance;

                target = new RenderTexture(Width, Height, 24, RenderTextureFormat.ARGB32) { hideFlags = HideFlags.HideAndDontSave };
                target.Create();
                pixel = new Texture2D(1, 1, TextureFormat.RGBA32, false) { hideFlags = HideFlags.HideAndDontSave };

                cameraObject = new GameObject("AVBD performance camera");
                camera = cameraObject.AddComponent<Camera>();
                camera.enabled = false;
                camera.transform.SetPositionAndRotation(view.position, view.rotation);
                camera.fieldOfView = 60f;
                camera.nearClipPlane = 0.1f;
                camera.farClipPlane = 1000f;
                camera.clearFlags = CameraClearFlags.SolidColor;
                camera.backgroundColor = new Color(0.55f, 0.70f, 0.85f);
                camera.targetTexture = target;
                camera.GetUniversalAdditionalCameraData().renderShadows = shadows;

                lightObject = new GameObject("AVBD performance light");
                light = lightObject.AddComponent<Light>();
                light.type = LightType.Directional;
                light.transform.rotation = Quaternion.Euler(50f, -30f, 0f);
                light.intensity = 1f;
                light.shadows = shadows ? LightShadows.Soft : LightShadows.None;
                RenderSettings.sun = light;

                cubeMesh = PrimitiveMesh(PrimitiveType.Cube);
                sphereMesh = PrimitiveMesh(PrimitiveType.Sphere); // diameter 1, so the size of a sphere body (its diameter) scales it
                boxBuffer = new GraphicsBuffer(GraphicsBuffer.Target.Structured, bodies.Capacity, InstanceStride);
                sphereBuffer = new GraphicsBuffer(GraphicsBuffer.Target.Structured, bodies.Capacity, InstanceStride);
                boxMaterial = CreateMaterial(shader, boxBuffer);
                sphereMaterial = CreateMaterial(shader, sphereBuffer);

                ReadBodies();
            }
            catch
            {
                Dispose();
                throw;
            }
        }

        static Mesh PrimitiveMesh(PrimitiveType type)
        {
            GameObject source = GameObject.CreatePrimitive(type);
            Mesh mesh = source.GetComponent<MeshFilter>().sharedMesh; // a built-in mesh: it outlives the object
            Object.DestroyImmediate(source);
            return mesh;
        }

        Material CreateMaterial(Shader shader, GraphicsBuffer instances)
        {
            var material = new Material(shader) { hideFlags = HideFlags.HideAndDontSave };
            material.SetBuffer("_Poses", bodies.State);
            material.SetBuffer("_Instances", instances);
            material.SetVector("_LightDirection", -light.transform.forward);
            material.SetColor("_LightColor", light.color * light.intensity);
            material.SetColor("_AmbientColor", new Color(0.35f, 0.37f, 0.40f));
            return material;
        }

        /// <summary>
        /// Makes the list of what to draw from the bodies that exist now. Call it after spawning bodies. It reads buffers back, so keep it out of a sample.
        /// </summary>
        public void ReadBodies()
        {
            bodies.ApplyEdits();
            int count = bodies.HighWaterMark;
            var flags = new uint[count];
            var shapes = new float4[count];
            var masses = new float4[count];
            bodies.Flags.GetData(flags, 0, 0, count);
            bodies.Shape.GetData(shapes, 0, 0, count);
            bodies.Mass.GetData(masses, 0, 0, count);

            var boxes = new InstanceData[count];
            var spheres = new InstanceData[count];
            boxCount = 0;
            sphereCount = 0;
            for (int slot = 0; slot < count; slot++)
            {
                if ((BodyFlagLayout.FlagsOf(flags[slot]) & BodyFlags.Free) != 0)
                    continue;

                // Static bodies (no mass) gray, the others in a few hues. The shader outputs the color as it is, so a linear project needs the linear value.
                Color color = masses[slot].w == 0f ? new Color(0.45f, 0.47f, 0.50f) : Color.HSVToRGB(0.02f + 0.17f * (slot % 3), 0.55f, 0.85f);
                if (QualitySettings.activeColorSpace == ColorSpace.Linear)
                    color = color.linear;

                var instance = new InstanceData
                {
                    slot = (uint)slot,
                    sizeX = shapes[slot].x,
                    sizeY = shapes[slot].y,
                    sizeZ = shapes[slot].z,
                    color = new float4(color.r, color.g, color.b, 1f),
                };
                if (BodyFlagLayout.KindOf(flags[slot]) == ShapeKind.Sphere)
                    spheres[sphereCount++] = instance;
                else
                    boxes[boxCount++] = instance;
            }

            Assert.AreEqual(bodies.AliveCount, boxCount + sphereCount, "every body must be drawn");
            boxBuffer.SetData(boxes, 0, 0, boxCount);
            sphereBuffer.SetData(spheres, 0, 0, sphereCount);
        }

        /// <summary>Queues the draws of the bodies and renders the camera. Returns when the CPU has submitted the work, not when the GPU has done it.</summary>
        public void Render()
        {
            Draw(boxMaterial, cubeMesh, boxCount);
            Draw(sphereMaterial, sphereMesh, sphereCount);
            camera.Render();
        }

        void Draw(Material material, Mesh mesh, int instances)
        {
            if (instances == 0)
                return;
            var renderParams = new RenderParams(material)
            {
                camera = camera,
                // The bodies move on the GPU, so the CPU does not know where they are: bounds that contain everything keep them from being culled.
                worldBounds = new Bounds(Vector3.zero, new Vector3(100000f, 100000f, 100000f)),
                shadowCastingMode = shadows ? ShadowCastingMode.On : ShadowCastingMode.Off,
                receiveShadows = shadows,
            };
            Graphics.RenderMeshPrimitives(renderParams, mesh, 0, instances);
        }

        /// <summary>Returns when the GPU has finished the picture: a synchronous read of one pixel of it.</summary>
        public void WaitForGpu()
        {
            RenderTexture previous = RenderTexture.active;
            RenderTexture.active = target;
            pixel.ReadPixels(new Rect(0, 0, 1, 1), 0, 0, false);
            RenderTexture.active = previous;
        }

        /// <summary>
        /// Fails the test if the bodies do not show in the picture, or, with shadows on, if no shadow does: a draw that silently does nothing would
        /// give a good time. Saves the picture as a PNG and logs its path. Renders up to three times in one frame, so yield before the next sample.
        /// </summary>
        public void CheckPicture(string name)
        {
            camera.Render(); // nothing is queued yet: the background
            Color32[] empty = ReadPicture(null);

            Render();
            string path = Path.Combine(Application.temporaryCachePath, "avbd_" + name + ".png");
            Color32[] drawn = ReadPicture(path);
            TestContext.Out.WriteLine("Rendered " + Width + " x " + Height + ", " + boxCount + " boxes and " + sphereCount + " spheres; shadows "
                + (shadows ? "on, distance " + pipeline.shadowDistance + ", " + pipeline.shadowCascadeCount + " cascades, map " + pipeline.mainLightShadowmapResolution : "off")
                + "; MSAA " + pipeline.msaaSampleCount + ", render scale " + pipeline.renderScale + ", URP asset " + pipeline.name + ". Picture: " + path);

            int covered = 0;
            for (int i = 0; i < drawn.Length; i++)
                if (Mathf.Abs(drawn[i].r - empty[i].r) + Mathf.Abs(drawn[i].g - empty[i].g) + Mathf.Abs(drawn[i].b - empty[i].b) > 16)
                    covered++;
            Assert.Greater(covered, drawn.Length / 200, "the bodies must show in the picture");

            if (!shadows)
                return;
            light.shadows = LightShadows.None;
            camera.Render(); // the draws are still queued
            Color32[] unshadowed = ReadPicture(null);
            light.shadows = LightShadows.Soft;
            int darker = 0;
            for (int i = 0; i < drawn.Length; i++)
                if (unshadowed[i].r + unshadowed[i].g + unshadowed[i].b - (drawn[i].r + drawn[i].g + drawn[i].b) > 24)
                    darker++;
            Assert.Greater(darker, 100, "shadows must show in the picture");
        }

        Color32[] ReadPicture(string savePath)
        {
            var picture = new Texture2D(Width, Height, TextureFormat.RGBA32, false);
            RenderTexture previous = RenderTexture.active;
            RenderTexture.active = target;
            picture.ReadPixels(new Rect(0, 0, Width, Height), 0, 0, false);
            RenderTexture.active = previous;
            Color32[] pixels = picture.GetPixels32();
            if (savePath != null)
                File.WriteAllBytes(savePath, picture.EncodeToPNG());
            Object.DestroyImmediate(picture);
            return pixels;
        }

        public void Dispose()
        {
            boxBuffer?.Dispose();
            sphereBuffer?.Dispose();
            boxBuffer = null;
            sphereBuffer = null;
            if (boxMaterial != null) Object.DestroyImmediate(boxMaterial);
            if (sphereMaterial != null) Object.DestroyImmediate(sphereMaterial);
            if (camera != null) camera.targetTexture = null;
            if (cameraObject != null) Object.DestroyImmediate(cameraObject);
            if (lightObject != null) Object.DestroyImmediate(lightObject);
            if (target != null) Object.DestroyImmediate(target);
            if (pixel != null) Object.DestroyImmediate(pixel);

            pipeline.shadowDistance = oldShadowDistance;
            RenderSettings.sun = oldSun;
            Application.runInBackground = oldRunInBackground;
#if UNITY_EDITOR
            UnityEditor.ShaderUtil.allowAsyncCompilation = oldAsyncCompilation;
#endif
        }
    }
}
