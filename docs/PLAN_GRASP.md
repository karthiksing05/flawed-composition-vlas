# PLAN_GRASP — DISCONTINUED 2026-12-02 (project stopped; see docs/STATUS_UNFINISHED.md). Original draft below, never run.

Written 2026-12-02 after the XB audit and the exploratory deep analyses (docs/notes/xb_deep_mesa.md, xb_deep_rcrt.md).

## Why grasp
- Off LIBERO, the dominant failure of every read model is class G: the instructed object never leaves the table (MESA .15-.50, BiMESA .11-.28, RoboCasa365 .11-.32, RoboTwin 2.0 .16-.61).
- G is a property of the cell: cell identity explains .54-.75 of per-cell success variance on MESA, BiMESA and RoboCasa365, and the models rank cells alike.
- G is an attempted grasp that misses, not inaction: RoboTwin grippers close in ~100% of G; RoboCasa pi0/pi05 close on nothing; MESA arms reach the wrong object in ~.3 of G but not selectively.
- The LIBERO repair (servo where-module) targets transport and placement, which is not where these benchmarks fail.

## Step 0 — ceiling test, training-free (criterion, like the planner criterion of Finding A)
Grasp handoff: a scripted grasp primitive with the privileged pose of the instructed object (approach above, descend, close, lift 5 cm) runs first; then the frozen VLA continues from the grasped state.
- Cells: the 20 lowest-success MESA cells (by the 3-model mean, already logged) + 10 median cells; pi0 and pi05; same init states as XB.
- Measure: success with handoff vs without (paired by init state); G share.
- Reading: if success rises by >= .15 on the hard cells, the grasp is the bottleneck and a grasp module is worth building; if not, the failure sits after the grasp (place, articulation).
- Cost: ~30 cells x 50 eps x 2 models = 3,000 episodes, ~25-40 GPU-h at the measured MESA rates.

## Step 1 — the adaptation (only if Step 0 passes)
A grasp channel on the action expert, the grasp analogue of the where-module:
- input: an object token (instructed object's 3-D pose relative to the gripper; privileged first, then from a perception estimate);
- G*: a small head distilled from the scripted grasp primitive (as H* was distilled from the servo), owning approach and closure until a lift is detected, then handing control back to the action expert.
- Arms (pi0, pi05): base fine-tune with the token (a0), G* head (g*), learned free-form head (gf), token removed at test (removal control).
- Registered before training: g* - a0 on hard-cell success, lower bound > 0, 3 seeds; trained-task cost within .05.
- Cost: ~6k steps per arm on mesa-70 (~8 GPU-h each) x 4 arms x 2 models x 3 seeds ~ 190 GPU-h + eval ~40 GPU-h.  Needs its own budget approval.

## Open decisions for the user
1. Approve Step 0 (about 40 GPU-h)?
2. Privileged object pose is acceptable for the ceiling test (as in Finding B); the paper states it.
3. Whether Step 1 belongs in this paper or the next.
