# Reference

Every command, setting and safety rule. New to the project? Start with the [front page](../README.md), then the [step-by-step guide](GUIDE.md).

> **Safety.** This software does not replace the hardware emergency stop or the robots' own safety settings. Set the FR5's own joint limits, speed limits and collision detection on its controller first. Whenever the FR5 can move, a second person holds its emergency stop and watches only the FR5. Everybody stays out of its reach.

- [What works now](#what-works-now)
- [Commands](#commands)
- [Recording](#recording)
- [Run a trained model](#run-a-trained-model)
- [USB cameras](#usb-cameras)
- [Settings](#settings), and [your own gripper, camera, pedal, arm or model](#your-own-gripper-camera-pedal-arm-or-model)
- [How it keeps the FR5 safe](#how-it-keeps-the-fr5-safe), and [what the software cannot protect against](#what-the-software-cannot-protect-against)
- [How it is built](#how-it-is-built)

## What works now

| Phase | Content | State |
|---|---|---|
| 1 | SDK research | Done, see [docs/PHASE1_SDK_RESEARCH.md](PHASE1_SDK_RESEARCH.md) |
| 2 | Interfaces, mocks, config, mapping, safety, tests | Done, also tested on both makers' controllers and in 3D, see [docs/SIMULATION.md](SIMULATION.md) |
| 3 | Reading the UR3 and the FR5, `check`, `calibrate` | Done and approved. Steps for the real robots are in [docs/FIRST_CONNECTION.md](FIRST_CONNECTION.md) |
| 4 | FR5 motion | **Locked in the program** until Phase 4 is approved. The one-joint mode is built and tested on both simulated controllers. Steps for the real robot are in [docs/FIRST_MOTION.md](FIRST_MOTION.md) |
| 5 | Cameras and `record` | Done and approved. Tested with stand-ins, video files and both simulated controllers, not yet with real cameras or robots. The driver for your gripper is still missing, because its model is not known |
| 6 | `validate` and `replay` | Done and approved. Tested the same way. `replay` on the real FR5 is locked together with phase 4 |
| Page in the browser | `web`: settings, tests of all hardware and of safety, recording, looking at recordings, repeating them, trained models | Done and approved. Tested with the practice arms, and its most important motion tests on FAIRINO's simulated controller, not yet with real hardware. Everything that moves the real FR5 is locked together with phase 4. All software of the robot computer was reviewed for safety, see [docs/REVIEW.md](REVIEW.md), [the second](REVIEW_2.md), [the third](REVIEW_3.md), [the fourth](REVIEW_4.md), [the fifth](REVIEW_5.md) and [the sixth review](REVIEW_6.md) |
| Trained models | `run` and `check-model` | Done and approved. Tested with small untrained versions of pi0.5 and GR00T and on the simulated FR5 controllers, not yet with a trained model or an A100. On the real FR5 it is locked together with phase 4. See [docs/INFERENCE.md](INFERENCE.md) |

On the real robots, phase 3 comes next. Fine-tuning pi0.5 and GR00T is a separate part with its own phases, see [training/README.md](../training/README.md).

## Commands

| Command | What it does | Can the FR5 move? |
|---|---|---|
| `vla-fr5 status` | Shows what is set, what is only a stand-in, and what comes next. Touches no device | No |
| `vla-fr5 web` | **The page for everything below**, and for the tests of a new setup | Only with `--enable-motion` |
| `vla-fr5 config` | Checks and prints the settings in use | No |
| `vla-fr5 check` | Tests every connection, measures data rates, shows both arms side by side | No |
| `vla-fr5 calibrate` | Compares both arms in two poses and saves sign and offset. It only reads: you make the UR3 loose yourself, with the freedrive button on its pendant | No |
| `vla-fr5 teleop` | Follows without recording. `--joints 6` lets only joint 6 follow. With motion, it ends with a report of how well the FR5 followed | Only with `--enable-motion` |
| `vla-fr5 record FOLDER` | Follows, and records episodes in a dataset | Only with `--enable-motion`, which it needs |
| `vla-fr5 validate FOLDER` | Finds bad episodes, and plots state against action | No |
| `vla-fr5 replay FOLDER N` | Repeats episode N on the FR5, at half speed | Only with `--enable-motion` and a typed confirmation |
| `vla-fr5 check-model FOLDER` | Shows recorded moments to a trained model, and measures errors and delay | No |
| `vla-fr5 run FOLDER` | A trained model moves the FR5, trial by trial, and the success rate is kept in this folder | Only with `--enable-motion` and a typed confirmation |
| `vla-fr5 results FOLDER ...` | Compares the trials of models | No |

With `--enable-motion`, each command first checks that the tests on the page were passed, and then asks you to type a word. See [below](#how-it-keeps-the-fr5-safe).

All except `validate` and `results` accept `--config FILE`, `--set NAME=VALUE` and `--mock`. Without `--config`, your own `config/local.yaml` is used if it exists, but never with `--mock`.

`calibrate` writes `config/calibration.yaml`, which every other command then uses. A `mapping` section in your own file is refused from then on, so that an old line cannot undo the calibration unnoticed.

## Recording

```bash
uv run vla-fr5 record --mock datasets/practice
```

If the folder is new, the dataset is created. If it exists, the new episodes are added to it.

1. The screen shows the next instruction. Put the objects in new places and line up the arms.
2. Press **Space**, then press hold-to-run. Recording starts when the FR5 starts to follow.
3. Do the task. Release hold-to-run or press **Space** to end the episode.
4. Give your verdict: **y** saves it, **n** marks a failure, **d** discards it and repeats the same instruction.
5. **q** quits, and so does Ctrl+C. Both arms stop first. Then the program waits until the last episode is saved. Everything saved before stays saved.

The instructions come from `tasks` in your settings. They appear in random order, and each gets equally many episodes. Saving runs in the background and takes about half as long as the episode did.

**Failures** are not saved. With `--keep-failures` they go to a dataset of their own, `FOLDER_failures`.

**These episodes are never saved**, and the screen says why: a fault stopped the FR5, the UR3 or this computer failed, a step is missing, a camera was silent, frozen or too slow, or the episode is shorter than 1.5 s.

**A crash or power cut costs at most the episode you are working on.** LeRobot by itself keeps its files open for the whole session, and then all episodes of that day would be unreadable. So `record` finishes the files after every episode, and undoes a half-finished save at the next start.

**The first camera in your settings sets the pace.** Each of its pictures triggers one step, together with the newest picture of the other cameras and the newest joint angles. So use a camera that really delivers 30 pictures a second, also in the light of your lab.

**Your own files are safe.** If you keep other files in the folder of a dataset, `record` never deletes or changes them. A folder without a single episode that holds something else is refused.

**A recording cannot be continued with another setup**, because a model would then learn from a mixture. This is refused: another generation of the FR5, another gripper, gripper type or gripper input, a tool that is more than 5 mm longer or shorter, another camera driver, camera option or picture rate, or other speed limits. Another plug is no other device. Use the old settings, or a new folder.

Each dataset also holds `meta/vla_fr5_sessions.jsonl`, with the settings, calibration, robots and software versions of every session, and `meta/vla_fr5_episodes.jsonl`, with the result of every episode.

### Check the episodes

Do this after every session, while the setup still stands:

```bash
uv run vla-fr5 validate datasets/practice
```

It prints a report and saves it in `datasets/practice_report`, with one plot per episode. The dataset itself is not changed.

An **ERROR** means: leave this episode out. The report ends with the `--exclude` option for the training program. A **WARNING** means: have a look.

| It checks | Error | Warning |
|---|---|---|
| Steps | Two or more missing in a row, a wrong pace | 1 in 100 steps over 10 ms early or late |
| Cameras | Silent for longer than allowed, picture missing or black | More than 2% dropped, or the picture stays the same while the FR5 moves |
| Limits, as set while recording | Joint range or speed exceeded, FR5 too far from its command | |
| State and action | The six joint angles are only a copy of the command, or the FR5 follows within less than 15 ms | The FR5 follows after more than 200 ms, or stays more than 0.5 degrees away on average |
| Gripper | Not between 0 and 1, or its sensor does not follow the command | Switches twice within 0.3 s |
| Start | | Nothing moves in the first second. A model that has seen this may never begin |
| Tasks | | One has less than half as many episodes as another |

"Steps without a new one" for the second camera is normal. Nothing keeps two USB cameras in step, so its picture is sometimes one step older.

`--episodes 3 7` looks only at these. `--no-plots` is faster.

### Repeat an episode on the FR5

This shows whether the recorded actions really reproduce the motion.

```bash
uv run vla-fr5 replay --mock datasets/practice 0
```

The recording takes the place of the UR3, which is not needed. The pedal, start checks, limits and fault rules are the same as in teleoperation. Release the pedal and the FR5 stops. Press again and it goes on from there.

- Without `--enable-motion`, a real FR5 is only read. With it, you must type `replay` and the episode number.
- The FR5 must stand within 3 degrees of the start of the episode. Move it there with its own pendant.
- `--speed` is 0.5 if you leave it out. 1 is the original speed, and the highest.
- The FR5 repeats angles and sees nothing. Put the objects where they were, or clear the table.
- An episode that breaks your present limits, or that was recorded with stand-ins, is refused before anything is connected. So is any setting in which not all six joints follow.
- An episode of another generation of the FR5 is refused. V5.0 and V6.0 have links of different length.
- The gripper acts when the arm has got to the place where it did so in the recording.
- If the recording does not say which generation of the FR5 made it, the program tells you. This happens after a dataset was edited with LeRobot's own tools.

## Run a trained model

The model runs on a GPU computer, and the FR5 stays connected to this one. The model takes the place of the UR3, which is not needed. The pedal, limits and fault rules stay the same.

**Practise first.** This needs no model, GPU or robot:

```bash
uv run vla-fr5 run --mock results/practice
```

**Then follow steps 6 to 8 of the [guide](GUIDE.md#step-6-connect-the-model-to-the-robot):** connect, check, dry run, trials. With `--enable-motion`, this is locked until phase 4 is approved.

With `--recording DATASET`, the screen shows where the recorded episodes begin and which joint to turn, and the words of your tasks are checked. Use a new results folder for each model.

The instructions come from `tasks`. They must be the ones from the recordings, word for word. Each gets equally many trials, in random order. The success rate is shown with its 95% range: 8 of 10 can mean anything from 49% to 94%, so compare two models only after many trials. A winner is named only if equal models would differ that much in at most 0.35% of all cases. This is strict on purpose: whoever looks after every trial would otherwise find a winner that is none. With this limit, that happens in at most 5% of all comparisons, up to 100 trials with each model, in whatever order they are done. This was calculated for one task. In an unfair comparison, no winner is named.

A trial that you do not count is still kept, and its number is shown. `results` compares two models task by task, so a model gains nothing if an easy task was tried more often. It warns if the speed or any other setting of the motion, the safety limits, the tool, the gripper, the cameras or the model was not the same, and if a line of the results cannot be read.

The model must run at the speed of the recordings. **If the cameras are slower or faster than that by more than 10% over 3 s, the trial ends. If the whole trial was more than 5% off, it does not count.** The cause is usually a camera in weak light.

**What stops it**, besides the causes [below](#how-it-keeps-the-fr5-safe):

| Cause | What happens |
|---|---|
| The model wants to go more than 8 degrees away from the FR5 | Slows down. You can start a new trial |
| The first picture after the press is old or missing | The FR5 does not start. Release the pedal and try again |
| A prediction is late | The FR5 waits where it is, for at most 1 s. Then it is a fault |
| The model, its computer or the connection fails | Slows down and stays stopped |
| A camera gives no new picture | The trial ends |

**Keep these as in the recording:** cameras, their positions and names, `dataset.fps`, and `motion.max_speed_deg_s`. With a lower speed limit the FR5 falls behind the model and stops. To go slower, use `--slower`.

If the delay is too long, set `model.options` in your settings:

```yaml
model:
  options: {jpeg_quality: 90}   # smaller pictures, for a network below 1 Gbit/s
```

`{mode: rtc}` turns on real-time chunking, which bridges delays more smoothly. The server must then be started with `--rtc`.

## USB cameras

```yaml
cameras:
  overhead:
    driver: usb
    width: 640
    height: 480
    fps: 30
    options: {device: /dev/v4l/by-id/usb-YOUR_CAMERA-video-index0}
```

On Linux, `ls /dev/v4l/by-id` lists them. A number such as `0` works too, but two cameras can swap numbers after a restart. Two cameras of the same kind can share one name there. Then use their names in `/dev/v4l/by-path`, which stand for the USB socket, and never swap their plugs. If a camera may not be opened, give `sudo usermod -aG video $USER` once, and log out and in again. Turn off automatic exposure and focus if your camera allows it, because many cameras slow down in weak light. If `vla-fr5 check` still finds too few pictures on Linux, try `buffers: 3` or `4` in the options.

## Settings

[config/default.yaml](../config/default.yaml) lists every setting with an explanation. Put your own values in a second file that holds only what you change, for example `config/local.yaml` (git ignores it):

```yaml
leader: {ip: 192.168.1.10}
follower:
  ip: 192.168.58.2
  options: {sdk_path: third_party/fairino_sdk_3.8.3/linux}
tasks:
  - Put the red cube in the blue bowl.
  - Fold the towel.
```

```bash
uv run vla-fr5 config
```

A single value can also be set on the command line, for example `--set leader.ip=192.168.1.10`. Unknown names and unsafe values are refused. Some values, such as the 60 deg/s speed limit, have a maximum in the code ([config.py](../src/vla_fr5/config.py)) that no file can exceed.

FAIRINO's SDK is not on PyPI. This downloads the one for your firmware version, and prints the `sdk_path` to use:

```bash
sim/fetch.sh 3.8.3
```

If your file has a `cameras` section, it replaces the default cameras completely. A camera cannot have the name `leader`, `follower`, `command` or `gripper`, because the recordings use these for something else.

### Your own gripper, camera, pedal, arm or model

Write a class with the matching interface from [interfaces.py](../src/vla_fr5/interfaces.py):

```python
# my_gripper.py
from vla_fr5.interfaces import Gripper


class MyGripper(Gripper):
    def __init__(self, port: str): ...
    def connect(self): ...
    def command(self, opening: float): ...  # 0 = closed, 1 = open
    def opening(self) -> float | None: ...  # None if there is no position sensor
    def close(self): ...
```

Then name it in your settings:

```yaml
gripper:
  driver: my_gripper:MyGripper
  type: continuous          # open_close: only 0 or 1 is sent. continuous: also values in between.
  options: {port: /dev/ttyUSB0}
```

Put the file into the project folder, and write `PYTHONPATH=.` in front of every command, for example `PYTHONPATH=. uv run vla-fr5 web`. Without it, the program does not find your file.

**A pedal for hold-to-run is the most important driver, because it stops the FR5.** The rules that it must keep are in the description of `Button` in [interfaces.py](../src/vla_fr5/interfaces.py), with an example.

**Use only a pedal with a cable.** When a pedal by radio dies while it is pressed, the computer keeps "pressed" for ever, and no program can notice that.

These rules are easy to get wrong:

- It must say when the pedal itself last answered, not when the program asked. Otherwise a pedal that was unplugged while pressed counts as pressed for ever.
- It must answer within 0.1 s. Later counts as released. Choose one that needs less than 0.05 s, or the FR5 stops again and again for no reason.
- Every answer must be the newest one, and never older than the one before. An answer that says "pressed" with an older time does not count.
- **It must not let the contact bounce.** Every release counts, however short it was: the FR5 stops, and needs a new press. So say "released" at once, but "pressed" only after the contact was closed for 20 to 50 ms without a break.
- `pressed` must be `True` or `False`. A text or a number from the device ends the session with an error, because the text `"0"` would count as pressed.
- Its times must come from `time.monotonic()`. A time from another clock ends the session with an error.

The tests **Pedal** and **Pedal unplugged** on the page measure both. On Linux, a serial pedal or gripper needs `sudo usermod -aG dialout $USER` once.

`command` of a gripper may wait until the gripper has closed. It runs in a thread of its own.

The operator's input for the gripper can be a button or an analogue trigger, pedal or slider. For a button, write a `Button` and set `inputs.gripper.behaviour` to `toggle` or `momentary`. For an analogue input, write an `Axis` and set it to `proportional`. **When a person steers, the gripper follows this input at any time, also while the pedal is released and the FR5 stands still.** Keep fingers away from it.

```python
class MyTrigger(Axis):
    def connect(self): ...
    def position(self) -> float: ...  # 0 = closed, 1 = open
    def close(self): ...
```

A driver for another arm also needs `version()`, which returns its model and the version of its software. Without it, the program cannot see whether the arm is the one that was tested, and refuses all motion.

Any input works with any gripper. An open/close gripper with an analogue input switches at 0.4 and 0.6, so it does not flicker. The dataset always stores the gripper as a number from 0 to 1.

## How it keeps the FR5 safe

**It is a dry run unless you add `--enable-motion`.** In a dry run, the FR5 is read but no motion call reaches it.

**Real and made-up devices can be mixed, and each real one keeps its own rules.** With a stand-in for the FR5 beside a real UR3, the program says which devices are only made up. The UR3 still becomes loose only after its connection, weight and calibration were tested. A real gripper needs `--enable-motion` for `record`, also without a real FR5, and you are asked to take your fingers out first.

**The real FR5 moves only when all of this is true**, whichever command or page starts it:

- Phase 4 is approved. The control process itself refuses before that. Every driver that is not one of the program's own stand-ins counts as a real FR5.
- The UR3 and the pedal are real, and the calibration is saved.
- The length of the tool, or that nothing is mounted, and the lowest allowed height of its tip are set.
- Every earlier test on the page was passed with the settings in use now, for the joints that will move, and at this speed. A joint moves at 5 degrees per second at most the first time in each test, and then at most twice as fast as what it has passed.
- Every way to stop was tried while joint 6 moved, at the speed that will be used now. Before that, no other joint moves by itself more than twice as fast. What counts is how fast the joint really was when it was stopped.
- Each joint has followed the UR3 by itself before all of them do.
- None of these tests was stopped while an arm was moving, and none began before you exchanged something. Otherwise it has to be done again.
- The pedal, the unplugged pedal and both emergency stops were tested today. For a recording or a trial, the cameras too.
- The robots, their firmware and this computer are still the ones that were tested. The control process asks them again after it has connected, before the UR3 becomes loose. A repeated recording, a model and some tests move the FR5 without the UR3, so then only the FR5 is asked. The program cannot tell two robots of the same model and firmware apart.
- Other users of this computer cannot change your settings, the calibration, the list of passed tests or the FAIRINO SDK. Otherwise the message gives you the command that repairs it.
- A trained model passed the test of its answers and a dry run. This counts only for this one model, and the address of the model is `private`. At any other address, nobody can check who answers. This holds for every driver that is built on LeRobot's connection, whatever its name is, and is checked before the program connects.
- You have confirmed the checklist. The tests are looked at again after that, in case it was open for long.

**It follows only while hold-to-run is held.** A press counts only after the pedal was seen released, so a stuck pedal starts nothing. Each press repeats these checks. If one fails, the FR5 stays still and the message names the joints concerned:

- Data from both arms is fresh, and neither arm reports a fault.
- No command is waiting inside the FR5.
- The FR5 is already enabled, stands still, and runs no program. The software never does this for you.
- Both the FR5 and the mapped UR3 pose are within the joint limits. Angles are never wrapped.
- No joint differs by more than 3 degrees. The software never moves the FR5 to line it up.

**Every command is limited** in speed, acceleration and joint range, and then checked again by separate code just before sending. The tool point also never moves faster than 250 mm/s, however the joints work together. Before each command, the whole way of braking after it is checked too, so the arm can always stop inside its limits. The settings are refused if the FR5 would need more than 0.4 s to stop.

**It stops by itself:**

| Cause | What happens |
|---|---|
| Pedal released, Ctrl+C or Ctrl+Z, stop button, terminal or program closed | Slows down, holds, leaves servo mode |
| UR3 more than 15 degrees ahead of the FR5 | Same. Line the arms up and press again |
| The program around the control loop has not looked at it for 1 s. For example, its terminal was paused, or the computer is too busy | Same. Release the pedal and press again |
| Tool reaches the workspace edge or its lowest height | Same |
| The end of a trial, for whatever reason | Same, also if the pedal is still held. The next trial needs a new press |
| The tab of the browser in which you last pressed something is closed, frozen, or loses the program. Other open tabs do not count | Same, after about 2 seconds |
| The program behind the page hangs | Same, after about 2 seconds |
| A test on the page hangs after **Stop the test** | Same, after 3 seconds |
| UR3 data older than 50 ms, UR3 stopped or no longer in hand-guiding, missed deadlines, pedal unplugged | Same, and stays stopped |
| Pedal silent for 0.1 s | Same. It counts as released. If it answers again, it must be seen released and then pressed before anything moves |
| This computer stood still for more than 50 ms, or was asleep. Switch off its automatic sleep | Leaves servo mode without any new position, and stays stopped |
| FR5 fault, collision, lost data, SDK error, more than 5 degrees off its command, its tool measured more than 5 mm outside the workspace, commands piling up | Sends stop at once, leaves servo mode, and stays stopped |

"Stays stopped" means that you must restart the program after fixing the cause. **The UR3 is still loose then. Hold it until the program has ended and you feel that it is stiff.** If the program cannot confirm that, it says so.

**A position is never sent twice.** If the answer of the FR5 to one position is lost, the program stops the FR5 in place of asking again, because the first one may have arrived. A stop may be sent again.

### What the software cannot protect against

**Nothing in this program is a certified safety function.** It runs on an ordinary computer. A fence or enough distance, an enabling switch that is wired directly to the FR5's controller, tested emergency stops and measured stopping distances cannot be replaced by it. See [First motion](FIRST_MOTION.md#what-must-be-ready).

- **The FR5 does not protect itself from wrong commands.** On FAIRINO's simulated controller, commands were carried out at 300 deg/s and even outside servo mode. Set its own speed and joint limits on the pendant.
- **The red button on the page is not an emergency stop.** It needs the browser and the computer. In danger, press the emergency stop.
- **Another program that sends commands to the FR5.** The program cannot see it. Never connect a second one.
- A computer crash, a power cut, or a control process that the system kills. On the simulated controllers the FR5 then stood still within about 24 ms, and the UR3 left freedrive with a protective stop, which you unlock on its pendant. The real arms are tested in Phases 3 and 4.
- Collisions of the elbow, forearm or gripper body. The workspace check looks only at the tool point.
- A wrong `mapping.sign` or `offset_deg`. The alignment check catches most mistakes, but not a wrong sign on a joint near zero. The test **Calibration** finds these, if you put the arms into truly equal poses.
- A different arm. The link lengths in [kinematics.py](../src/vla_fr5/kinematics.py) are for the standard FR5, hardware V5.0 and V6.0. With the workspace check on, the program refuses any other.

## How it is built

```
main process                              control process, 125 Hz
  commands, gripper                         read UR3, FR5 and pedal
  one thread per camera                     map, smooth, limit, check, send
  recorder or model, 30 steps a second      freedrive and its watchdog
  background thread that saves
          <----- latest snapshot, shared memory, no locks -----
          ------ next target, only with a model -------------->
```

| File | Role |
|---|---|
| [controller.py](../src/vla_fr5/controller.py) | All safety decisions. No input or output, so every rule is tested exactly |
| [loop.py](../src/vla_fr5/loop.py), [process.py](../src/vla_fr5/process.py) | The 125 Hz loop and its own process |
| [mapping.py](../src/vla_fr5/mapping.py), [trajectory.py](../src/vla_fr5/trajectory.py), [kinematics.py](../src/vla_fr5/kinematics.py) | The mathematics |
| [interfaces.py](../src/vla_fr5/interfaces.py), [mocks.py](../src/vla_fr5/mocks.py), [drivers.py](../src/vla_fr5/drivers.py) | Hardware interfaces, stand-ins, and loading by name |
| [ur3.py](../src/vla_fr5/ur3.py), [fr5.py](../src/vla_fr5/fr5.py) | The real robots, through `ur_rtde` and FAIRINO's SDK |
| [check.py](../src/vla_fr5/check.py), [calibrate.py](../src/vla_fr5/calibrate.py), [cli.py](../src/vla_fr5/cli.py) | The commands |
| [episodes.py](../src/vla_fr5/episodes.py), [validate.py](../src/vla_fr5/validate.py), [replay.py](../src/vla_fr5/replay.py) | Reading episodes back, checking them, and repeating them |
| [run_model.py](../src/vla_fr5/run_model.py), [trials.py](../src/vla_fr5/trials.py) | The `run` command, and the rules of a trial |
| [start_pose.py](../src/vla_fr5/start_pose.py), [results.py](../src/vla_fr5/results.py) | Where recordings begin, and the comparison of models |
| [remote_model.py](../src/vla_fr5/remote_model.py), [targets.py](../src/vla_fr5/targets.py), [check_model.py](../src/vla_fr5/check_model.py) | The connection to the model, its targets for the control process, and `check-model` |
| [gate.py](../src/vla_fr5/gate.py) | The door to all real motion. Everything that must be true before the FR5 moves |
| [bench/](../src/vla_fr5/bench/) | The tests of the hardware, of safety, of the data and of models. They know nothing about the page |
| [web/](../src/vla_fr5/web/) | The page and its server. It answers only to this computer. Each test runs in a process of its own |
| [practice.py](../src/vla_fr5/practice.py), [status.py](../src/vla_fr5/status.py), [network.py](../src/vla_fr5/network.py) | The arms with sliders, the `status` command, and advice when a robot does not answer |
| [sim/](../src/vla_fr5/sim/) | Both arms in 3D physics |
| [recorder.py](../src/vla_fr5/recorder.py) | The recording workflow. No devices and no clock, so every rule is tested exactly |
| [motion_log.py](../src/vla_fr5/motion_log.py) | The motion report at the end of `teleop` |
| [record.py](../src/vla_fr5/record.py), [camera.py](../src/vla_fr5/camera.py) | The `record` command with keyboard and screen, and the cameras |
| [store.py](../src/vla_fr5/store.py), [dataset_fields.py](../src/vla_fr5/dataset_fields.py) | The dataset on the disk, and the fields of one step |
