#ifndef MCKRILL_AVBD_COLORING_PARAMS_INCLUDED
#define MCKRILL_AVBD_COLORING_PARAMS_INCLUDED

// Constants of stage C (graph coloring). Mirrored by Runtime/Constraints/AvbdGraphColoring.cs; a test checks the two against each other.

// Most colors a graph may use. A body that would need more is given the last color and the overflow word is set.
#define AVBD_COLOR_MAX 64

// Value of the graph color (_BodyColor) of a solved body that has no color yet. A body that is not solved keeps AVBD_INVALID.
#define AVBD_COLOR_PENDING 0xFFFFFFFEu

// Layout of the work buffer, in 32-bit words: control words, then the body count of every color, then the next free entry of every color
// (the bucket cursors), then the start of every color in the bucket array, the statistics, and last the length of the longest constraint list
// of every color (written by ColorBucket with an atomic max, read by ColorArgs and by the primal sweep to get the lanes of a body).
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
#define AVBD_COLOR_LISTMAX_OFFSET 200 // AVBD_COLOR_MAX words: the most list entries of one body of the color
#define AVBD_COLOR_WORK_WORDS 264

// ColorBucket: slots per thread, and slots per thread group (a chunk; the bodies of a color keep slot order inside a chunk).
#define AVBD_BUCKET_SPAN 4u
#define AVBD_BUCKET_CHUNK (AVBD_GROUP_SIZE * AVBD_BUCKET_SPAN)

// Threads that look at the neighbors of one body in a coloring round (a power of two that divides AVBD_GROUP_SIZE).
#define AVBD_COLOR_LANES 8u

// Threads that solve one body in the primal sweep (they stamp its constraints in parallel and add up the partial systems with wave shuffles, or in
// groupshared memory). The number comes from the longest constraint list in the color, not from the number of bodies: a lane stamps the entries
// lane, lane + lanes, ... of a body's list, so the color is as slow as its busiest body, and lanes beyond the length of the longest list only pay
// for the reduction. 15 bodies with 14 entries each need 16 lanes, not 32, and a color of 100000 bodies with 2 entries each needs 2. The smallest
// power of two that covers the longest list, at least AVBD_PRIMAL_LANES_MIN (never 1) and at most AVBD_PRIMAL_LANES_MAX; a longer list is walked
// in strides. A power of two that divides both wave sizes (32 and 64) and AVBD_GROUP_SIZE, so the lanes of a body are in one wave and one group.
// ColorBucket records the longest list of each color (AVBD_COLOR_LISTMAX_OFFSET), ColorArgs sizes the dispatch with this function and the
// Primal kernel reads the same number from the same word. (A list that grew after the coloring only makes a lane stamp more entries: the result
// does not depend on the lanes.)
#define AVBD_PRIMAL_LANES_MIN 2u
#define AVBD_PRIMAL_LANES_MAX 32u

uint AvbdPrimalLanes(uint longestList)
{
    uint n = min(longestList, AVBD_PRIMAL_LANES_MAX);
    if (n <= AVBD_PRIMAL_LANES_MIN)
        return AVBD_PRIMAL_LANES_MIN;
    return 1u << (firstbithigh(n - 1u) + 1u);
}

// Indirect dispatch arguments of the primal sweep: three words (groups x, y, z) per color, written by ColorArgs. The sweep has
// AvbdPrimalLanes(m) threads per body, m being the longest list of the color, so a color of n bodies is n * AvbdPrimalLanes(m) items. A color of more than AVBD_COLOR_ROW_GROUPS thread
// groups is laid out in rows of that many groups (x = the row width, y = the number of rows), so the thread with SV_DispatchThreadID (x, y)
// handles item y * AVBD_COLOR_ROW_GROUPS * AVBD_GROUP_SIZE + x, which is lane (item % lanes) of entry (item / lanes), with lanes = AvbdPrimalLanes(the longest list of the color)
// of its color; the last row may overshoot.
#define AVBD_COLOR_ARGS_STRIDE 12    // bytes per color
#define AVBD_COLOR_ROW_GROUPS 65535u

// Priority order of the coloring.
#define AVBD_COLOR_ORDER_SLOT   0 // a higher slot colors first: the same coloring as the reference solver's sequential greedy
#define AVBD_COLOR_ORDER_HASHED 1 // by a hash of the slot: far fewer rounds on long chains, a different (equally valid) coloring

#endif // MCKRILL_AVBD_COLORING_PARAMS_INCLUDED
