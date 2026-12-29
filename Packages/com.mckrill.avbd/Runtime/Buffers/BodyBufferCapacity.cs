using System;

namespace McKrill.Avbd
{
    public static class BodyBufferCapacity
    {
        public const int BytesPerBody = BodyRecordStrides.Total;

        public const int MaxBodies = int.MaxValue / BodyRecordStrides.Largest;

        public static long BodyArrayBytes(int capacity) => (long)capacity * BytesPerBody;

        public static bool TryValidate(int capacity, out string error)
        {
            if (capacity < 1)
            {
                error = "Capacity must be at least 1, got " + capacity + ".";
                return false;
            }
            if (capacity > MaxBodies)
            {
                error = "Capacity " + capacity + " exceeds the maximum of " + MaxBodies + " bodies.";
                return false;
            }
            error = null;
            return true;
        }

        public static void Validate(int capacity)
        {
            if (!TryValidate(capacity, out string error))
                throw new ArgumentOutOfRangeException(nameof(capacity), error);
        }
    }
}
