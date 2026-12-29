using System;

namespace McKrill.Avbd
{
    internal struct ColoringSample
    {
        public bool fresh;
        public int rounds;
        public int cap;
        public uint released;
        public uint leftover;
        public uint forced;
        public uint colors;
        public uint lastRound;
    }

    internal sealed class ColoringTuner
    {
        public const int Headroom = 3;

        public const int MinRounds = 2;
        public const int MaxRounds = 64;

        public const int Window = 8;

        public const int InitialRounds = 8;
        public const int InitialFreshRounds = 16;

        readonly int[] rounds = { InitialRounds, InitialFreshRounds };
        readonly int[][] recent = { new int[Window], new int[Window] };
        readonly int[] next = new int[2];
        readonly int[] filled = new int[2];

        int cap = AvbdGraphColoring.MaxColors;

        public int CapOverride { get; set; }
        public int RoundsOverride { get; set; }

        public int Cap => CapOverride > 0 ? CapOverride : cap;

        public int RoundsFor(bool fresh) => RoundsOverride > 0 ? RoundsOverride : rounds[fresh ? 1 : 0];

        public void Reset(int colors)
        {
            cap = Math.Max(1, Math.Min(AvbdGraphColoring.MaxColors, colors + Headroom));
        }

        public void Restart()
        {
            cap = AvbdGraphColoring.MaxColors;
        }

        public void Observe(in ColoringSample s)
        {
            int k = s.fresh ? 1 : 0;

            if (s.leftover > 0u)
            {
                rounds[k] = Math.Min(MaxRounds, Math.Max(rounds[k], s.rounds) * 2);
                filled[k] = 0;
            }
            else
            {
                recent[k][next[k]] = Math.Max(1, (int)s.lastRound);
                next[k] = (next[k] + 1) % Window;
                filled[k] = Math.Min(Window, filled[k] + 1);
                if (filled[k] == Window)
                {
                    int most = 0;
                    for (int i = 0; i < Window; i++)
                        most = Math.Max(most, recent[k][i]);
                    rounds[k] = Math.Max(MinRounds, Math.Min(MaxRounds, most + 2));
                }
            }

            int need = (int)Math.Min(s.colors + (uint)Headroom, (uint)AvbdGraphColoring.MaxColors);
            if (s.forced > 0u)
                need = Math.Min(AvbdGraphColoring.MaxColors, Math.Max(need, s.cap + 4));

            if (need > cap)
                cap = need;
            else if (s.fresh && s.forced == 0u)
                cap = Math.Max(1, need);
        }
    }
}
