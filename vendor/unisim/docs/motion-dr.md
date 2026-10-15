# Motion parameter randomization

This checkout extends the existing `ResetRandomizationPayload` and
`IntervalRandomizationPlan` adapter implementations. It does not introduce a
second event framework or tune solver parameters. Task owners choose ranges;
adapters translate and validate those requests. Validation results for the
current experiment are recorded in the enclosing `TASK-motion-deploy-dr.md`.

The intended fields are body mass without inertia recomputation, body COM,
sliding friction and world-frame free-root linear velocity increments. A
velocity increment must not reset position, joint velocity, controls, time or
randomized properties. Unselected environments retain their state.

## Restricted friction mappings

- Genesis uses its native per-geometry friction ratios. Because those ratios
  also scale torsional and rolling friction, equivalent sliding-only writes
  require inactive torsional/rolling contact terms. Unsupported requests fail;
  exposing the capability does not authorize arbitrary coefficient edits.
- Isaac adapters support a common sliding coefficient for every collision
  shape belonging to one body. Their native shape ranges and body identities
  are validated on the cold path. A request assigning different coefficients
  to logical geometries within that body is rejected rather than assuming
  importer shape order. Visual-only geometry is not a collision selector.
- Native torsional/rolling coefficients or restitution are preserved. In
  PhysX, static and dynamic coefficients are set to the requested sliding
  coefficient. These are shape parameters, not a claim that different engines
  have identical contact mixing or dynamics.

## Isaac Gym physics and tensor devices

`isaacgym_use_gpu_pipeline=None` retains the historical device-dependent
choice. `isaacgym_use_gpu_physx=None` also preserves the historical choice.
Setting `isaacgym_use_gpu_physx=False` explicitly selects CPU PhysX, independently
of the CUDA device used for graphics or by the caller. Its tensor pipeline must
be CPU: an unset pipeline selects CPU, and an explicit GPU pipeline is rejected.

Runtime COM changes are supported only with CPU PhysX and CPU tensors. Preview 4
documents COM modification as unsupported with GPU tensors. Native two-body
checks also show that GPU PhysX with CPU tensors gives incorrect joint geometry
after a runtime COM update, despite successful property readback. Reordering
root/DOF setters, using the legacy body setter and resetting again did not fix
the first-step anchor displacement. That combination therefore does not expose
the COM capability. These restrictions do not change the default execution
path for tasks without COM randomization. CPU PhysX throughput requires a
capacity check before a large run.

### Isaac Gym material cache precision

Preview 4 keys shared PhysX materials using six decimal places. Distinct
continuous friction requests can therefore resolve to the same existing native
material. A two-environment native check needs only two writes to reproduce it:
float32 requests `0.3000006` and `0.3000014` both key as `0.300001`; the second
write returns success but reads back the first coefficient, differing by
`8.046627e-7`. This is a cache collision, not exhaustion of the PhysX material
limit. The adapter retains strict native readback and reports the actual value,
requested value, shape, environment and write count on mismatch.

The adapter does not quantize requests or claim exact support for arbitrary
continuous samples. The enclosing G1 task explicitly selects 9001 equally
spaced friction values over `[0.3, 1.2]` in its shared sampling configuration.
All four sources use the same distribution, independently resampled on reset.
This `0.0001` grid is a discrete approximation to continuous uniform sampling;
it preserves the range and avoids the SDK's ambiguous material keys. Existing
owners retain their original sampling behavior.

## Isaac Sim COM isolation

COM updates use a public rigid-body view whose paths are matched to the
articulation links during initialization. Only bodies with changed translations
are written. The articulation-wide setter rewrites all principal-axis
quaternions; PhysX normalizes even unchanged values, which altered an unrelated
G1 knee inertia matrix by one float32 rounding unit in the native check. Sparse
rigid-body writes avoid that change. Inertia and inertial-orientation readback
remain exact-equality checks; the fix does not increase their tolerances.

## Validation boundary

Tests cover property readback, repeated-reset baselines, unsupported requests
and environment isolation. Native tests are explicitly opted into and use the
installed SDKs. Passing fake-runtime unit tests alone is not a declaration of
physical support. No hardware controller, hardware validation or training
performance guarantee is supplied by these adapter changes.

The experiment's native evidence is retained under the enclosing checkout's
`logs/motion-deploy-dr-20261015/`: `sim-dr-2env-sparse-com/result.json` covers native reset
parameters, isolation, nonaccumulation and actual velocity increments;
`isaacsim-owner-native-sparse-com.json` covers the actual two-environment G1
owner with 154 actor inputs, 286 critic inputs, 22 foot collision geometries and
three finite steps. The rejected Gym GPU PhysX behavior and its CPU reference
are recorded in `gym-com-native-gpu-reference/` and
`gym-com-native-cpu-reference/`. The full Gym CPU PhysX fixture passed in
`gym-dr-2env-cpu-physx/result.json`, and the actual G1 owner passed the same
reset/three-step checks in `isaacgym-owner-native-cpu-physx.json`. These small
checks are not a capacity or training-convergence result.

`gym-friction-native-key-collision/result.json` records the two-write cache
failure. `gym-reset-stress-before.json` records the same failure in the actual
G1 owner after 612 actor-shape writes, including all 22 affected foot shapes.
`gym-friction-native-grid-control/result.json` verifies two adjacent grid values
remain distinct in native materials. `gym-reset-stress-grid.json` passes 200
full resets of 256 G1 environments (51,200 actor updates, 8967 observed levels),
with native friction readback and the original tolerances after every reset.
