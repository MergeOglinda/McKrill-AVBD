#ifndef MCKRILL_AVBD_SOLVER_PARAMS_INCLUDED
#define MCKRILL_AVBD_SOLVER_PARAMS_INCLUDED

// Global solver constants. Set by Runtime/Solver/SolverUniforms.cs, which must pack them the same way.
// Plain uniforms: Unity gathers them into one constant buffer per kernel.

float4 _SolverParams0; // x = dt, y = alpha, z = betaLin, w = betaAng
float4 _SolverParams1; // x = gamma, y = penaltyMin, z = penaltyMax
float4 _Gravity;       // xyz = gravity acceleration
float4 _SleepParams;   // x = 1 if sleeping is on (else 0), y = sleepDistance (m), z = sleepForce (m/s), w = sleepMinSteps
float4 _SphereDamping; // x = sphereContactLinearDamping, y = sphereContactAngularDamping (both 1/s, 0 = off)

#define AVBD_DT          (_SolverParams0.x)
#define AVBD_ALPHA       (_SolverParams0.y)
#define AVBD_BETA_LIN    (_SolverParams0.z)
#define AVBD_BETA_ANG    (_SolverParams0.w)
#define AVBD_GAMMA       (_SolverParams1.x)
#define AVBD_PENALTY_MIN (_SolverParams1.y)
#define AVBD_PENALTY_MAX (_SolverParams1.z)
#define AVBD_SPHERE_CONTACT_LINEAR_DAMPING  (_SphereDamping.x)
#define AVBD_SPHERE_CONTACT_ANGULAR_DAMPING (_SphereDamping.y)
#define AVBD_GRAVITY     (_Gravity.xyz)
#define AVBD_SLEEP_ENABLED   (_SleepParams.x != 0.0)
#define AVBD_SLEEP_DISTANCE  (_SleepParams.y)
#define AVBD_SLEEP_FORCE     (_SleepParams.z)
#define AVBD_SLEEP_MIN_STEPS ((uint)_SleepParams.w)

#endif // MCKRILL_AVBD_SOLVER_PARAMS_INCLUDED
