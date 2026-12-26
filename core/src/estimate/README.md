# The estimator

This folder turns a ride's raw sensor streams into what the bike was doing:
suspension travel and velocity, steer, lean, pitch, heading, slide angle,
braking and cornering acceleration, flex and forces. `input.rs` puts the
sensors on one timeline; `physics/` is the solver.

## Running it

It needs a calibrated bike with both pods, the bike's travel, and for a
4-bar rear its linkage from the photo tool (`ml/tools/linkage.html`):

```
idl-rs bike set gt-force --linkage gt-force-linkage.json --shock-mm 230 --front-travel-mm 170
idl-rs session estimate-physics <session id>
```

The first run fits the geometry a calibration cannot give (steering-axis
point, fork bending length, the linkage photo's scale) from four windows of
that session and saves it in the calibration (`physics`); later runs reuse
it (`--refit` to fit again). Every stretch of riding (GPS faster than 3 m/s;
everything on a ride without GPS) is then solved in 12 s windows overlapping by 2 s, and the `Physics ...`
channels are written to `sessions/<id>/derived/<hash>.parquet`. Workbooks
read them without the prefix, as `[Roll (deg)]`, or through `attitude(...)`,
`body_accel(...)`, `wheel_travel(...)` and `wheel_velocity(...)`; on a ride
with no solve those fail and say to run one.

## How it works

It fits a model of the bike to a whole window at once: given the frame pod's
measurement and guessed latents (front and rear travel, steer, fork bending,
rear and frame-pod flex), the model predicts what the fork and rear pods
should read, and a Gauss-Newton solve picks the latents that make the
prediction match. Travel is seen through the pods' lever arms (a pod's
position moves with travel, and the frame's rotation turns that into
acceleration), so it does not drift and stays inside its end stops. Fast
motion (hits, bending, flex) is good; slow front travel (sag) is the weak
part until the pods' accelerometers are calibrated against each other.

The same solve carries the frame's attitude and velocity: IMU0's gyro and
accelerometer tie each sample to the next, and GPS velocity and altitude
hold them to the world. Heading starts from the GPS course and is never
pulled onto it after that, only held by the accelerations the two must
share, so a slide stays visible.

The pods run on their own clocks, so every channel is resampled onto IMU0's
timeline by its recorded time first. **That timeline starts at IMU0's first
sample, not at zero**: line outputs up with other channels by time, not by
index. GPS fixes arrive late; `fit_gps_latency` measures how late on each
ride by lining the GPS course changes up with the gyro's turning, and assumes
0.2 s when a ride turns too little to tell.

`ml/README.md` has the method's origin (PyTorch), its results and how far to
trust them.

## The outputs

| Workbook | What it is |
|---|---|
| `wheel_travel("front"\|"rear")` | Suspension travel, mm. |
| `wheel_velocity("front"\|"rear")` | Its rate, mm/s, positive compressing. |
| `attitude("roll")`, `attitude("pitch")` | Degrees about the bike's own axes, positive leaning right and nose up. |
| `attitude("heading")`, `attitude("course")` | Where the frame points and where the rear wheel travels, degrees clockwise from north. |
| `attitude("slip")` | Heading minus course, degrees, positive = nose right of travel. The difference of two angles, so a few degrees is noise. |
| `attitude("steer")` | Bar angle about the steering axis, degrees, positive = bars left. |
| `attitude("steer_needed")`, `attitude("understeer")` | The bar angle a bike that does not slide needs, and the measured angle less that. Need the wheelbase. Compare corners and setups with each other, never with zero. |
| `attitude("heading_sigma")`, `"slip_sigma"`, `"steer_sigma"` | The solve's own 1-sigma uncertainty, degrees. A floor: it leaves out errors that last longer than a sample. |
| `body_accel("long"\|"lat")` | Acceleration without gravity in the bike's axes, g, positive speeding up and to the right. One degree of attitude error leaks 0.017 g. |

Attitude, course and acceleration need GPS; course, slip, steer needed and
understeer are blank below 3 m/s. The fork bend, flex, force and airborne
channels are read by name.

## Bike calibration

### What it is

A calibration says where the IMUs sit on a particular bike and which way that
bike points. Without one there is no solve.

A calibration holds, all in IMU0's own axes:

- **up**: which way is up in IMU0 with the bike still and level;
- each pod's **rotation and lever arm** relative to IMU0 (fork pod and
  swingarm pod);
- the **steering axis**;
- **forward**: from the steering axis (it leans back in the bike's centre
  plane), or, without one, from the line to the fork pod;
- optionally the **steering zero** and a **forward trim**, both set from a ride;
- optionally the **wheelbase**, typed in.

Suspension travel and the linkage are the bike's own fields (`bike set`), and
the first solve adds the geometry it fitted (`physics`).

It is stored in the bike's file (`bikes/<bike_id>.json` in the library), with
the sessions and windows it was fitted from. A ride uses the newest
calibration captured at or before it, or, if there is none, the oldest one
captured after it (a calibration recorded at the end of a day still describes
that day's bike). `idl-rs bike show <bike_id>` lists them.

### How to make one

Record a calibration session with the logger on the bike, then name the
windows in it. Nothing is segmented automatically: you give the times
(milliseconds from the first sample every IMU has).

1. **Still and level**: the bike upright on level ground, nobody touching it.
   A few seconds is enough. This gives up and the gyro offsets. A hand on the
   bars is enough movement to fail it.
2. **Rigid**: turn the bike about by hand as one body (tip it, pitch it, yaw
   it), with the bars held still and the suspension not moving. This gives the
   swingarm pod's rotation and lever arm, and the fork pod's too.
3. **Fork** (optional): a part of the rigid window where the bars certainly
   did not turn. The fork pod is fitted over it; by default it uses the whole
   rigid window.
4. **Steer**: the frame held still while the bars are swung lock to lock a few
   times. This gives the steering axis, and from it forward.

Then fit and save:

```
idl-rs bike calibrate gt-force --still <session> --still-from-ms 1000 --still-to-ms 6000 \
    --rigid-from-ms <ms> --rigid-to-ms <ms> \
    --fork-from-ms <ms> --fork-to-ms <ms> \
    --steer-from-ms <ms> --steer-to-ms <ms>
```

The still window and the hand-protocol windows can come from different
recordings: `--protocol <session>` names the second one. `--dry-run` shows
what would be saved; `--note` keeps a remark with it; `--delete <id>` removes
one.

Two more steps finish it, each changing the newest calibration rather than
fitting a new one:

- **`--forward-from <ride>`**: reads a normal ride's solve, made with this
  calibration, and turns the calibration's forward and steering zero so that
  the ride's straight-line riding reads zero slide and zero steer. Use a ride with plenty of straight
  riding above 15 km/h; with less than 30 s of it the command refuses. Solve
  the ride again afterwards: a second run should report a turn near zero. The hand protocol
  cannot know whether you held the bars dead straight in the rigid window or
  exactly where the bike's centre plane is; a ride does.
- **`--wheelbase-mm <mm>`**: the wheelbase with the suspension topped out,
  measured with a tape. The understeer outputs need it; no recording measures
  it.


## Known gaps

- **Attitude and velocity are checked on synthetic rides only.** On real
  rides, check roll in steady turns against `atan(v * turn rate / g)`, roll
  and pitch at a stop against gravity, and heading minus course on straights.
- **An uncalibrated bike, or one without both pods (a hardtail), cannot be
  solved**, and a ride without GPS gets travel, steer and flex but no
  attitude or acceleration. `math/tests_ahrs.rs` holds
  workbook expressions for lean and pitch from IMU0 and GPS alone.
- **The understeer zero point is not calibrated.** The formula leaves out
  trail, tyre width, and the wheelbase shortening as the fork compresses.
- **The LSM6DSV320X high-g channel can be off by up to 1.5 g** (datasheet
  Table 3, `LA_TyOff`), and nothing corrects it.

## Checks

First end-to-end check (2026-11-18, Beacon `173461a2`, Lower Broken Bomber,
`--from-ms 5780000 --to-ms 5845000`): with the PyTorch fit's geometry the Rust
run gives front travel 1% / median / 99% 0 / 39 / 103 mm and rear 0 / 51 / 133
mm, against PyTorch's 0 / 42 / 105 and 1 / 51 / 135; airborne medians 0 mm.
Its own fit inside that stretch moves the bending length to 0.72 m and front
median travel to 67 mm: with the bending arm shortening with travel, the
fitted bending length and slow front travel trade almost freely. Measuring
the crown-to-fork-pod length at top-out (and fixing `bend_len_m` to it)
removes that trade. The IMUs are low-passed at 0.4 x the grid rate before
the fit, as the reference's cache does; without it the pods' 60-230 Hz
vibration pulled the fit to a 1.23 linkage scale and front travel to -35 mm.

Golden tests hold the forward model, its Jacobian and a real window's solve
equal to the PyTorch reference (`ml/experiments/export_golden.py`,
`export_window.py` write the fixtures); regenerate them after a model change
there.

## Where things are

| File | What |
|---|---|
| `input.rs` | A session's IMU and GPS channels on one timeline, and the GPS lateness. |
| `physics/bike.rs` | The pose functions: steer, travel, bending, 4-bar or generic rear, frame-pod flex. |
| `physics/readings.rs` | What each pod reads, and its exact per-sample Jacobian (hyper-dual numbers). |
| `physics/nav.rs`, `physics/so3spline.rs` | The attitude and velocity rows, and the attitude spline. |
| `physics/forces.rs`, `physics/ground.rs`, `physics/force_setup.rs` | The force model. |
| `physics/objective.rs` | The residuals: pods, end stops, flex and bending priors, airtime anchor. |
| `physics/solve.rs`, `physics/uncertainty.rs` | Banded Gauss-Newton over one window or several sharing globals, and the standard deviations it implies. |
| `physics/pipeline.rs` | A session into windows: native-rate clip masks, airborne detection, still biases. |
| `physics/run.rs` | The bike fit, the whole-ride solve, the output channels. |
| `physics/riding.rs` | Lean, slip, steer needed and the rest from the solved state. |
| `physics/setup.rs`, `physics/fourbar.rs` | The bike from a calibration, its linkage and its physics fit. |
| `../calibration/bike.rs` | The bike calibration. |
| `../commands/calibration_ops.rs` | Fitting a calibration from the recordings. |
