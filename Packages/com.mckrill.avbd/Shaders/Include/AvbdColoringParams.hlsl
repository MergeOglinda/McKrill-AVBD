#ifndef MCKRILL_AVBD_COLORING_PARAMS_INCLUDED
#define MCKRILL_AVBD_COLORING_PARAMS_INCLUDED

// Constants of stage C (graph coloring). Mirrored by Runtime/Constraints/AvbdGraphColoring.cs; a test checks the two against each other.

// Most colors a graph may use. A body that would need more is given the last color and the overflow word is set.
#define AVBD_COLOR_MAX 64

// Value of the graph color (_BodyColor) of a solved body that has no color yet. A body that is not solved keeps AVBD_INVALID.
#define AVBD_COLOR_PENDING 0xFFFFFFFEu

// Layout of the work buffer, in 32-bit words: control words, then the body count of every color, then the next free entry of every color
// (the bucket cursors), then the start of every color in the bucket array, the statistics, and last the first thread group of every color in the persistent
// sweep's numbering of groups (written by ColorPlan, read by the persistent sweep).
#define AVBD_COLOR_CONTROL_WORDS 4   // 0 = bodies still without a color after the last round, 1 = bodies that needed more than AVBD_COLOR_MAX colors,
                                     // 2 = number of colors (the highest color + 1), 3 unused
#define AVBD_COLOR_COUNT_WORD 2
#define AVBD_COLOR_COUNTS_OFFSET 4
#define AVBD_COLOR_CURSORS_OFFSET 68
#define AVBD_COLOR_STARTS_OFFSET 132
// Statistics of the persistent coloring (the host reads them back asynchronously to tune the number of rounds and of colors):
#define AVBD_COLOR_STAT_RELEASED   196 // bodies that lost their color because a higher-priority neighbor had the same one
#define AVBD_COLOR_STAT_LAST_ROUND 197 // the last round (counted from 1) in which a body took a color
#define AVBD_COLOR_STAT_FINISHED   198 // bodies still waiting after the rounds the host dispatched (before the extra rounds)
#define AVBD_COLOR_GROUPS_OFFSET 200 // AVBD_COLOR_MAX + 1 words: the thread groups of the colors before color c (the sum of AvbdPrimalGroups over them), so word c is the
                                     // first group of color c and word AVBD_COLOR_MAX is the number of groups of the whole sweep
#define AVBD_COLOR_WORK_WORDS 265

// ColorBucket: slots per thread, and slots per thread group (a chunk; the bodies of a color keep slot order inside a chunk).
#define AVBD_BUCKET_SPAN 4u
#define AVBD_BUCKET_CHUNK (AVBD_GROUP_SIZE * AVBD_BUCKET_SPAN)

// Threads that look at the neighbors of one body in a coloring round (a power of two that divides AVBD_GROUP_SIZE).
#define AVBD_COLOR_LANES 8u

// Threads that solve one body in the primal sweep (they stamp its constraints in parallel and add up the partial systems in groupshared
// memory). The number depends on the size of the color (after three-avbd's lanesFor): a small color is as slow as the longest serial chain of
// loads of its busiest body, so it gets the most lanes, and a big color fills the GPU anyway and would only pay for the reduction and for
// groups of few bodies. AVBD_PRIMAL_LANES_MAX (64) lanes up to AVBD_PRIMAL_LANES_FROM_8 - 1 bodies, 32 lanes from there, 16 lanes from
// AVBD_PRIMAL_LANES_FROM_4 bodies, 8 lanes from AVBD_PRIMAL_LANES_FROM_2 bodies (the names are those of an earlier rule). Never 1. Always a power of two that
// divides AVBD_GROUP_SIZE, so the lanes of a body are in one group. (With waves, the lanes of a body must also fit in the wave: see AVBD_PRIMAL_WAVE_REDUCE.)
// ColorPlan sizes the dispatch with this function and the Primal kernel reads the same number from the size of its color.
#define AVBD_PRIMAL_LANES_MAX    64u
#define AVBD_PRIMAL_LANES_FROM_8 340u
#define AVBD_PRIMAL_LANES_FROM_4 900u
#define AVBD_PRIMAL_LANES_FROM_2 8192u

uint AvbdPrimalLanes(uint bodies)
{
    if (bodies >= AVBD_PRIMAL_LANES_FROM_2)
        return 8u;
    if (bodies >= AVBD_PRIMAL_LANES_FROM_4)
        return 16u;
    if (bodies >= AVBD_PRIMAL_LANES_FROM_8)
        return 32u;
    return AVBD_PRIMAL_LANES_MAX;
}

// Indirect dispatch arguments of the primal sweep: three words (groups x, y, z) per color, written by ColorPlan. The sweep has
// AvbdPrimalLanes(n) threads per body, so a color of n bodies is n * AvbdPrimalLanes(n) items. A color of more than AVBD_COLOR_ROW_GROUPS thread
// groups is laid out in rows of that many groups (x = the row width, y = the number of rows), so the thread with SV_DispatchThreadID (x, y)
// handles item y * AVBD_COLOR_ROW_GROUPS * AVBD_GROUP_SIZE + x, which is lane (item % lanes) of entry (item / lanes), with lanes = AvbdPrimalLanes(the size of the color)
// of its color; the last row may overshoot.
#define AVBD_COLOR_ARGS_STRIDE 12    // bytes per color
#define AVBD_COLOR_ROW_GROUPS 65535u

// The persistent sweep (PrimalPersistent in AvbdPrimal.compute): one dispatch for all the colors of a sweep. The thread groups of the whole sweep are numbered
// color after color (the groups of color 0 first, in the order that the per-color dispatch would give them), and a group takes the next number from a counter
// (a ticket) when it is free, so the numbers are handed out in the order of the colors, and a group of color c waits for the groups of the color before it to be
// done. A group holds a ticket only while it runs, and a group waits only for lower numbers, which are held by groups that run: the lowest number that is not done
// can always go on, however few groups the device keeps resident. The number of thread groups of a color of n bodies:
uint AvbdPrimalGroups(uint count)
{
    return (count * AvbdPrimalLanes(count) + AVBD_GROUP_SIZE - 1u) / AVBD_GROUP_SIZE;
}
// ColorPlan writes the arguments of the persistent dispatch after the ones of the colors (entry AVBD_COLOR_MAX): the number of groups of the sweep, at most
// AVBD_PRIMAL_PERSISTENT_MAX_GROUPS. Fewer groups than tickets is right (a group that is done takes the next ticket); more only adds groups that find the
// counter past the end and leave. The cap keeps the launch cost small and the dispatch inside one dimension.
#define AVBD_PRIMAL_PERSISTENT_MAX_GROUPS 4096u

// The synchronization words of the persistent sweep (_PrimalSync, reset by PrimalReset before every sweep): the ticket counter, then one counter per color of
// the thread groups of that color that are done. Each is a cache line (32 words) of its own, so the groups that wait on one do not slow the others down.
#define AVBD_PRIMAL_SYNC_STRIDE 32u
#define AVBD_PRIMAL_SYNC_TICKET 0u
#define AVBD_PRIMAL_SYNC_DONE(c) ((1u + (c)) * AVBD_PRIMAL_SYNC_STRIDE)
#define AVBD_PRIMAL_SYNC_WORDS ((AVBD_COLOR_MAX + 1u) * AVBD_PRIMAL_SYNC_STRIDE)
// A thread group that waits for the color before it gives up after this many polls and goes on (a wrong sweep, counted in _Status[1]) and not hang the GPU,
// which would end in a device reset. A wait is a few hundred polls at most (the tail of one color); this is far above that and below the driver's timeout.
#define AVBD_PRIMAL_SPIN_LIMIT 262144u

// Priority order of the coloring.
#define AVBD_COLOR_ORDER_SLOT   0 // a higher slot colors first: the same coloring as the reference solver's sequential greedy
#define AVBD_COLOR_ORDER_HASHED 1 // by a hash of the slot: far fewer rounds on long chains, a different (equally valid) coloring

#endif // MCKRILL_AVBD_COLORING_PARAMS_INCLUDED
