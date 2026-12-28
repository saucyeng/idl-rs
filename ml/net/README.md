# net: travel from a small neural network (experimental)

Front and rear travel, with an uncertainty for each, from the three IMUs in one
pass of a 1.6 M-parameter convolutional network. It is meant for a phone or
laptop NPU, where the physics solver is too slow. Nothing in the engine or the
app uses it yet.

It is trained only on simulated rides, whose travel is known because we chose
it. The physics solver is not ground truth on real rides, so its output is never
trained on.

## How it works

```
3 IMUs ──► features.py ──────────────► model.py ──────► travel ± sigma
           bike geometry, mechanics    learnt fusion    200 Hz
```

- **`features.py` does the mechanics.** It takes out the steering and seatstay
  angle, subtracts what a pod bolted rigidly to the frame would read, and leaves
  `travel'' + travel * lever`. The double integral of that is fast travel;
  dividing by `lever` is slow travel. A first version without the angles and that
  division stalled at 22 mm of front error, no better than guessing the average.
- **`model.py` fuses the clues.** A 1-D U-Net over 10.24 s windows, using only
  operators NPUs run natively, at one fixed shape.
- **`rides.py` makes the training rides**: a real frame motion, invented
  suspension motion, `idlml`'s forward model, then sensor and calibration errors.
  Bending and flex follow load, as springs do. Without that, flex reads as extra
  front travel.

## Commands (from `ml/`, with `IDL_LIBRARY` set)

```
python -m net.train --out runs/net/load.pt            # an hour on 4 CPU cores
python -m net.train --out runs/net/blind.pt --load 0  # control: travel unrelated to what the frame feels
python -m net.evaluate solve                          # the physics solver on the test rides (slow, cached)
python -m net.evaluate solve-air                      # ... and round every jump of the real ride
python -m net.evaluate score runs/net/load.pt runs/net/blind.pt
python -m net.export runs/net/load.pt                 # ONNX, fp32 and int8 (needs onnx, onnxscript, onnxruntime)
python experiments/net_flex_trace.py runs/net/load.pt # what misleads the front
```

`evaluate.py` lists the test rides and what each one can and cannot show.

## How far to trust it

**Not usable for front sag or slow front travel on real rides yet.** Measured
2026-12-28 on the GT Force, Beacon `173461a2`; RMS error in mm, front / rear, six
41 s rides of each kind on frame motion held out of training:

| test ride | solver | `load` | `blind` |
|---|---|---|---|
| simulated, geometry exact | 10.3 / 1.6 | 12.5 / 1.8 | 9.1 / 1.8 |
| simulated, calibration errors | 27.9 / 8.7 | 9.1 / 2.5 | 9.2 / 2.8 |
| `synth.py`, never trained on | 3.7 / 0.5 | 9.6 / 2.9 | 9.7 / 3.0 |
| replayed Beacon, geometry exact | 4.5 / 2.0 | 14.0 / 6.8 | 12.5 / 5.2 |
| replayed Beacon, calibration errors | 14.2 / 4.5 | 14.1 / 6.7 | 12.8 / 5.2 |
| **real Beacon, median of 25 jumps (truth ~0)** | 5.8 / 14.0 | 19.3 / 10.3 | **40.6 / 17.4** |

- **The front reads high in real jumps, for two reasons as far as we can tell.**
  `blind` was never told that wheels hang at full extension in free fall. On the
  same jumps simulated with exact geometry it already reads 23 mm (`load` 13):
  when the evidence is thin it leans toward average travel. The rest, about 18 mm
  (`load` 6), is what a fork pod 1 to 2.5 cm off along the steer axis would add
  (`experiments/net_air_offset.py`), and the calibration's own spread is 1 to
  3 cm. That is a fit, not a proof: a tape measurement would settle it. The solver
  ran without its airtime anchor, but its bike fit was made on this ride with the
  anchor on.
- **The solver is the better instrument when the bike's geometry is right.** The
  network draws level or ahead when calibration is off by what two real
  calibrations disagree by, because it trained on such errors; the row above it
  is home ground, and one ride of 61 mm carries the solver's 27.9 (its median
  ride is 14, the network's 8).
- **Fast motion holds up better.** With calibration errors on the replay, wheel
  speed error is 123 / 52 mm/s against the solver's 399 / 111.
- **Its uncertainty is too confident** on riding unlike its training: 26-58 % of
  replayed samples fall within 1 sigma, where 68 % should.
- **One bike, one ride's frame motion.** The replayed rides overlap: they are one
  50 s descent.
- **It needs context.** Shown 20 s instead of 41 s, rear error rose from 4 to
  17 mm.
- The fork's accelerometer reads 2 % above the frame's at rest. Scaling that
  away does not lower the reading in the air (40.6 to 47.6 mm for `blind`).

Speed: 7.7 ms per 10 s window on one CPU thread; the whole 100-minute ride in
27 s including features. fp16 changes the answer by 0.03 mm, int8 by about 7 mm,
so use fp16. Not yet timed on an NPU.

## Next

Measure the fork pod's place along the fork, then score the jumps again. In
training, vary that place by centimetres (it is 4 mm now) so the uncertainty
owns up to it. Then more rides' frame motion, and other bikes' geometry.
