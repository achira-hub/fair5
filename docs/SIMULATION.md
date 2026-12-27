# Testing without the real robots

Three layers, from fast to realistic. The same control loop runs in all of them, unchanged.

| Layer | What is real | What it is for | Command |
|---|---|---|---|
| Mocks | Only our code | Every safety rule, quickly | `uv run pytest` |
| 3D physics (MuJoCo) | Shapes, masses, contacts of both arms | Motion, collisions, pick and place | `uv run pytest tests/test_sim.py` |
| Makers' controllers | UR's and FAIRINO's own controller software, their SDKs, the network | Drivers, timing, faults | `sim/controllers.sh test` |

![Pick and place in the 3D simulation](simulation.png)

Left: the FR5 (white) copies the UR3 (grey), which a simulated hand moves. Right: the overhead and wrist cameras. The [video](simulation.mp4) shows the whole run.

## 3D physics

Fetch the robot models once. They are downloaded from the makers, because FAIRINO's repository has no licence that allows passing them on.

```bash
sim/fetch.sh
```

```bash
uv sync --all-extras
```

```bash
uv run python -m vla_fr5.sim.pick simulation.mp4
```

- The models were checked against the controllers' own kinematics: the FR5 agrees within 0.2 mm in 50 poses, the UR3 within 0.1 mm in 4 poses.
- The simulated FR5 answers commands as FAIRINO's controller does: same delay, same refusals, same error codes.
- The simulated hand moves like a human reach and trembles slightly.

## Makers' controllers

You need Docker. URSim is downloaded by itself, always the same version. FAIRINO's SimMachine must be downloaded by hand: take the Docker version for your firmware from [FAIRINO's download page](https://fairino-doc-en.readthedocs.io/latest/download.html), then:

```bash
sim/controllers.sh load ~/Downloads/SimMachine.zip 3.8.3
```

```bash
sim/fetch.sh 3.7.8
```

```bash
sim/controllers.sh up 3.8.3
```

```bash
sim/controllers.sh test
```

```bash
sim/controllers.sh down
```

> **Warning.** SimMachine answers at `192.168.58.2`, the factory address of a **real** FR5. The script therefore uses a sealed Docker network, and the tests refuse to run anywhere else. Never connect a simulation client from your normal network to that address: it could reach the real arm.

A fresh UR3 controller sends no data until somebody confirms the safety configuration on its pendant. For the simulated one, `up` clicks through those screens. On the real one, you do it.

## What the controllers showed

Measured on 2026-12-22 with URControl 3.15.8 (CB3, UR3) and FAIRINO SimMachine 3.8.3 and 3.7.8.

### Complete chain: UR3, our loop, FR5

| | 3.8.3 | 3.7.8 |
|---|---|---|
| Loop rate | 124.97 Hz | 124.97 Hz |
| Late cycles | 0 | 0 |
| Commands waiting in the FR5 | at most 1 | at most 1 |
| Our calculation time per cycle, 99th percentile | 0.8 ms of 8 ms | 0.9 ms of 8 ms |
| Delay from command to FR5 | 42 ms | 40 ms |
| Delay from hand to FR5 | 146 ms | 142 ms |
| Error once the delay is removed | 0.016° | 0.015° |

In one run, while this Mac was also busy with other work, one cycle was late. The program tolerates that: it stops at more than five within a second.

Leave the computer alone while these tests run: they measure time. With all 12 cores of this Mac kept busy, a recording stopped after 5 steps with "This computer could not keep up with the control rate." That stop is right, and the test fails. Run the other tests before or after, not beside them. On 27 December 2026 the same stop came once in a complete run although no other test was running. The test then passed six times out of six.

The delay from the hand has three parts: about 40 ms in the FR5, about 32 ms in the smoothing filter, and about `hand speed / (2 × motion.max_accel_deg_s2)` in the acceleration limit. The last part is usually the largest. Raising `max_accel_deg_s2` shortens it.

### FR5

| Behaviour | Consequence |
|---|---|
| Nothing in the robot blocks a stray command. `ServoJ` moves the arm without `ServoMoveStart`, and directly after `StopMotion` | All protection must be in this program and in the pendant's safety settings |
| Speed is not checked: 300 deg/s was accepted. A jump of up to 5° is carried out at once, at about 310 deg/s. From 6° it is refused (error 14, fault 1/23) | Our speed limit is the only one for small jumps. A final check runs just before sending |
| When commands stop, it completes the last one and stands still within about 24 ms | A crash of this program stops the arm, abruptly but at low speed |
| Commands sent too fast wait in a queue of up to 255 (2 s). It carries on after the sender has died, and `ServoMoveEnd` then fails. Only `StopMotion` clears it | Refuse to start if any is waiting, and stop when more than 5 are. After a fault, `StopMotion` comes first |
| **A command from before a pulled cable arrives when the cable is back**, because the operating system of the sender keeps it, even after the program has ended. J1 moved by 3.0° at once, outside servo mode | The driver throws such commands away together with the connection. The arm then moved by 0.0° in 12 s |
| It obeys `ServoJ` in manual mode as well, and with any tool selected | Both are shown, but not refused |
| While it stands still, it reports `program_state` 1, `robot_state` 1 and `motion_done` 1. In servo mode, the first two are 2 | An FR5 that moves, or works for another program, is refused at the start |
| Its status has a counter that rises every 8 ms | A packet that is repeated does not count as fresh |
| `cmdT` must equal the real sending period. With 12 ms and `cmdT` 0.008 the speed peaked at 109 instead of 18 deg/s | The driver passes the loop's own period |
| **One command that is 9 ms late makes the arm brake hard.** It moved at 15 deg/s, and one command came 9 ms late, 24 times for each of two ways to go on. Beginning again from a standstill: it slowed down to 0 to 0.5 deg/s, and the largest change between two packets was 12 deg/s in the middle of all tries (7.5 to 15). Going on with the old speed: it slowed down to 1.5 to 7.5 deg/s, with a change of 10.5 (7.5 to 13.5) | The jerk comes from the FR5 itself and is about the same either way. The program takes the careful one: it begins again from a standstill, with its normal acceleration. More than 50 ms late is a fault. What the real FR5 does must be seen in phase 4 |
| The status port serves one program at a time, and drops one that reads nothing for about 2 s | A thread reads it all the time. A second program gets a clear message |
| `ServoJ` has 7 values in 3.7.8 and 8 in 3.8.3. Status packets differ too | The driver refuses an SDK for other firmware |
| **There are two generations of FR5.** The 3.7.8 simulator is hardware V5.0, whose wrist offset d4 is 130 mm. V6.0 has 102 mm | Copying joint angles is not affected. The workspace check is, so the program finds out by asking the controller |

### UR3

| Behaviour | Consequence |
|---|---|
| Without a watchdog, a killed program leaves it in freedrive for ever | The watchdog is set before freedrive starts |
| When the watchdog runs out, it leaves freedrive after about 0.14 s and goes into a **protective stop** | After a crash, unlock it on the pendant |
| It reports whether hand-guiding is on (`robot_status_bits`), and which weight it expects | The program looks at this all the time. "The program on the UR3 runs" is not enough |
| Until the safety configuration is confirmed, connecting fails with a misleading message about a time-out | The driver explains the real cause |

### The commands that only read

`check`, `calibrate` and a dry run of `teleop` also ran against both controllers. The FR5 stayed where it was during `check` and the dry run. In `calibrate`, a simulated operator had aimed 1 to 4 degrees wrong by eye, and two joints were reversed on purpose. Every sign and offset came out right. After Ctrl+C in the dry run, the UR3 left freedrive without a protective stop.

### Independent check of the communication

Done on 2026-12-23. The bytes on the network were decoded by hand from the makers' published tables, without their SDKs and without this program's own code. Both arms stood in two poses in which every joint has a different angle.

| Program's reading compared with | Result |
|---|---|
| UR3: RTDE (port 30004) and the realtime port (30003) | Same angles, joint order and modes |
| FR5: XML-RPC (port 20003) and status port 20004, firmware 3.7.8 and 3.8.3 | Same angles, joint order and flags |
| FR5: port 8083, firmware 3.7.8 only. The 3.8.3 simulator closes this port | Same angles and drag mode |

A command for +2 degrees on one FR5 joint moved only that joint, by 2.00 degrees, for all six joints. Switched-off power, closed brakes, a disabled FR5, drag mode and a fault were all seen correctly. The emergency stop, collision and safety-stop signals could not be triggered in the simulators, so test them on the real arms.

15 seconds of the complete chain were also saved with the program's dataset fields and read back by the training program without errors.

### Recording with both controllers

Done on 2026-12-23. The `record` workflow ran against both controllers with stand-in cameras, gripper and pedal. A simulated hand moved the UR3, the FR5 followed, and the pedal was released after 8.5 seconds.

| | 3.8.3 | 3.7.8 |
|---|---|---|
| Steps recorded | 255 | 255 |
| Late steps, dropped pictures | 0 | 0 |
| The FR5's state follows the action by | 44 ms | 42 ms |
| Age of the UR3 reading in a step, median and largest | 6 and 18 ms | 5 and 18 ms |
| Age of the FR5 reading in a step, median and largest | 9 and 17 ms | 9 and 18 ms |
| Age of the second camera's picture, largest | 34 ms | 34 ms |

The test computer has no LeRobot, so the 3.8.3 episode was saved as a dataset on the Mac afterwards. The training program found it usable.

### Replaying with the FR5's controller

The recorded episode was then repeated by the simulated FR5 at half speed, through the same control loop.

| | 3.8.3 | 3.7.8 |
|---|---|---|
| Largest difference from the recording, any joint | 0.3° | 0.4° |
| Pedal released on the way | Stopped, and went on from there with the next press | Same |
| Started while the FR5 stood at the end of the episode instead of its start | Refused, and the FR5 did not move | Same |

### A model instead of the UR3

Done on 2026-12-23 with `vla-fr5 run`. A stand-in for the model looked at the measured pose of the simulated FR5, answered 0.13 s late, and predicted what a recording of one movement would have done next. All six joints moved, J1 by 20 degrees. This test computer has no LeRobot, so the real server and connection were tested separately, see [INFERENCE.md](INFERENCE.md#4-what-the-tests-showed).

| | 3.8.3 | 3.7.8 |
|---|---|---|
| Time for 18 degrees of J1, should be 2.29 s | 2.24 s | 2.23 s |
| The same with `--slower 3`, should be 6.87 s | 6.43 s | 6.43 s |
| Targets that step back where two predictions meet | None | None |
| FR5 trails the targets by | 0.18 s | 0.18 s |
| Pedal released during a trial | Stopped. Pressing again started nothing | Same |
| Dry run | The pretended FR5 moved, the simulated one did not | Same |

The UR3 was switched on beside it and was not touched.

### The first motion, one joint at a time

Done on 2026-12-23, with `vla-fr5 teleop` and the settings of [FIRST_MOTION.md](FIRST_MOTION.md): each joint by itself follows the UR3, then all six at 5 and at 10 degrees per second. The lock on real motion was lifted inside these tests only.

| | 3.8.3 | 3.7.8 |
|---|---|---|
| UR3 in hand-guiding and still, joints 2 degrees apart | Joint 6 closed its difference, the others did not move | Same |
| All UR3 joints move, one joint follows, for each joint | Only that joint moved. The others moved by 0.00° | Same |
| All six joints at 5 and at 10 deg/s | All followed | Same |
| Fastest command | Never above the limit | Same |
| The FR5 follows its command after | 36 to 38 ms | 34 to 40 ms |
| Late cycles | 0 | 0 |

### The motion tests of the page

Done on 2026-12-23, with firmware 3.8.3 and 3.7.8. "One joint by itself", "Repeatability" and "Stopping distance" ran against FAIRINO's controller, with a pedal that a program pressed and released. The arm did what each test had asked and stood still afterwards. After "One joint by itself" it was back where it had begun.

"Every way to stop, while it moves" ran with both controllers, but only its first two ways: releasing the pedal, and the end of the program. Nobody can press the emergency stop of a simulator. A UR3 or FR5 that falls silent was tested separately, see below. The other tests of the page ran with the practice arms only.

### Faults that were tried on the complete chain

UR3 data stops; FR5 status, commands, or both stop; FR5 disabled on its pendant; damaged packets; control process killed, with the FR5 moving and with the UR3 in freedrive; wrong SDK; FR5 absent or already in use; the network cable of this computer pulled out and plugged in again. Each stopped the arm for the expected reason.

In 3D physics: cable pulled out, protective stop, pedal released, a computer that stalls, a yank on the UR3, and the hand driving the FR5 into the table. With `workspace.min_tool_height_mm` set, the last one no longer reaches the table.

## What this cannot show

- **How the real motors behave.** SimMachine runs the real controller program, but its arm follows perfectly. Vibration, load, friction and real collision detection appear only on the real FR5.
- **How freedrive feels.** Masses come from the makers, friction and motor inertia are estimates.
- **Timing on your Linux PC and network.** URSim also ran at about 83% of real speed here, because this Mac has to translate it.
- **Your firmware.** Only 3.7.8 and 3.8.3 were tested. Firmware 3.9.5 and later reports status in another format, and the driver refuses it for now.
- The 3D model is an FR5 V6.0. On a V5.0 the hand is 28 mm further to the side.

This is why the real FR5 still starts at low speed and one joint at a time, in Phase 4.
