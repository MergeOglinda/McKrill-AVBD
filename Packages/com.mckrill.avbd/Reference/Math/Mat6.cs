using Unity.Mathematics;

namespace McKrill.Avbd.Reference
{
    public struct Mat6
    {
        public float3x3 ll;
        public float3x3 la;
        public float3x3 al;
        public float3x3 aa;

        public static Mat6 Zero => default;

        public static Mat6 Identity => new Mat6 { ll = float3x3.identity, aa = float3x3.identity };

        public float Get(int r, int c)
        {
            if (r < 3) return c < 3 ? ll[c][r] : la[c - 3][r];
            return c < 3 ? al[c][r - 3] : aa[c - 3][r - 3];
        }

        public void Set(int r, int c, float v)
        {
            if (r < 3)
            {
                if (c < 3) SetEntry(ref ll, r, c, v);
                else SetEntry(ref la, r, c - 3, v);
            }
            else
            {
                if (c < 3) SetEntry(ref al, r - 3, c, v);
                else SetEntry(ref aa, r - 3, c - 3, v);
            }
        }

        static void SetEntry(ref float3x3 m, int r, int c, float v)
        {
            float3 col = m[c];
            col[r] = v;
            m[c] = col;
        }

        public void AddLinear(float3x3 b) => ll += b;

        public void AddAngular(float3x3 b) => aa += b;

        public void AddCoupling(float3x3 b)
        {
            la += b;
            al += math.transpose(b);
        }

        public void AddScaledIdentity(float lin, float ang)
        {
            ll += lin * float3x3.identity;
            aa += ang * float3x3.identity;
        }

        public void AddOuter(Vec6 j, float k)
        {
            ll += k * AvbdQuat.Outer(j.lin, j.lin);
            aa += k * AvbdQuat.Outer(j.ang, j.ang);
            AddCoupling(k * AvbdQuat.Outer(j.lin, j.ang));
        }

        public void Add(Mat6 o)
        {
            ll += o.ll;
            la += o.la;
            al += o.al;
            aa += o.aa;
        }

        public Vec6 Mul(Vec6 v)
        {
            return new Vec6(
                math.mul(ll, v.lin) + math.mul(la, v.ang),
                math.mul(al, v.lin) + math.mul(aa, v.ang));
        }

        public bool IsSymmetric(float tolerance)
        {
            for (int r = 0; r < 6; r++)
                for (int c = r + 1; c < 6; c++)
                    if (math.abs(Get(r, c) - Get(c, r)) > tolerance) return false;
            return true;
        }

        public bool TrySolveLDLT(Vec6 b, out Vec6 x, float minPivot = 1e-20f)
        {
            Mat6 a = this;
            Vec6 v = default;

            for (int j = 0; j < 6; j++)
            {
                for (int k = 0; k < j; k++) v[k] = a.Get(j, k) * a.Get(k, k);

                float dj = a.Get(j, j);
                for (int k = 0; k < j; k++) dj -= a.Get(j, k) * v[k];

                if (!(dj > minPivot))
                {
                    x = default;
                    return false;
                }
                a.Set(j, j, dj);

                float inv = 1f / dj;
                for (int i = j + 1; i < 6; i++)
                {
                    float s = a.Get(i, j);
                    for (int k = 0; k < j; k++) s -= a.Get(i, k) * v[k];
                    a.Set(i, j, s * inv);
                }
            }

            Vec6 y = b;

            for (int i = 0; i < 6; i++)
            {
                float s = y[i];
                for (int k = 0; k < i; k++) s -= a.Get(i, k) * y[k];
                y[i] = s;
            }

            for (int i = 0; i < 6; i++) y[i] /= a.Get(i, i);

            for (int i = 5; i >= 0; i--)
            {
                float s = y[i];
                for (int k = i + 1; k < 6; k++) s -= a.Get(k, i) * y[k];
                y[i] = s;
            }

            x = y;
            return true;
        }
    }
}
