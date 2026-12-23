# Phase 1: SDK research

Date: 2026-12-22. Written before any program code. No robot has been contacted.

**Approved on 2026-12-22**, with these answers:

- The follower is a standard FR5 (922 mm reach, built November 2023), so the link table used here applies. The leader is a UR3 built in January 2018, so it is a CB3.
- J3 is limited to ±160°, and the 15° leader-gap rule is accepted.
- Robot IP addresses, the gripper and the task list are all settings, not fixed values.

Still needed: the FR5 firmware version (before Phase 3), and the hold-to-run input, gripper and camera models. Section 7 has the full list.

**Tested later the same day** against the makers' own controller software, see [SIMULATION.md](SIMULATION.md). Findings that turned out differently are corrected below and marked *corrected*. Section 6 now has answers.

Labels used below:

- **Source**: read in the SDK source code.
- **Docs**: stated in the manufacturer's documentation.
- **Tested**: run on this computer over loopback, without a robot.
- **Unknown**: can only be settled on your hardware.

## 1. What was inspected

| Package | Version | Where it came from | Installed here? |
|---|---|---|---|
| `ur_rtde` | 1.6.6 | PyPI source archive | No |
| `fairino` | tags for firmware 3.7.6 to 4.0.2 | `github.com/FAIR-INNOVATION/fairino-python-sdk` | No |
| `lerobot` | 0.6.1 (dataset format v3.0) | `so101_robot_local/.venv` | Yes, on this Mac |

This computer is a Mac. The robot computer is a Linux PC, so its installed versions still need to be checked.

- `ur_rtde` 1.6.6 has ready-made Linux wheels for Python 3.12. LeRobot 0.6.1 needs Python 3.12 or later. Python 3.12 therefore suits both.
- `fairino` is not on PyPI. From firmware 3.7.6 onward it is one plain Python file, `Robot.py`, under Apache-2.0. The plan is to copy the file that matches your firmware into the project, unmodified, and record its git tag and file hash.
- Do not trust `GetSDKVersion()` for the version record. The tag for firmware 3.9.9 reports itself as SDK `V2.2.8` although the tag is `v2.2.9`.

## 2. Corrections to the brief

1. **J3 limit.** FAIRINO's table gives the FR5 soft limit for axis 3 as **±160°**. ±162° is the *hard* limit. The other five values in the brief are soft limits. Proposed setting: ±160° for J3. At start-up we also read the controller's own soft limits and use whichever is tighter.
2. **`ServoJ` needs a second argument.** From firmware 3.7.6 onward the call is `ServoJ(joint_pos, axisPos, ...)`. `axisPos` holds the external axes and is `[0, 0, 0, 0]` when there are none.
3. **`vel`, `acc`, `filterT` and `gain` in `ServoJ` do nothing.** The docs mark all four "not open". Our own speed and acceleration limits are required, as you expected.
4. **`cmdT` range.** Most pages say 0.001 to 0.0016 s, which excludes the default of 0.008. One C++ page says 0.001 to 0.016 s, so the others look like a typing error. 0.008 s is fine.

The mapping defaults look right. The published UR3 and FR5 link tables use the same joint axis directions (`alpha` = 90, 0, 0, 90, -90, 0) and the same signs on the link lengths. That supports `sign = +1`, `offset = 0`. The `calibrate` command must still confirm it. The upper arm plus forearm is 820 mm on the FR5 and 457 mm on the UR3, a ratio of 1.79.

## 3. Hazards found in the SDKs

### FAIRINO

| # | Finding | Evidence | What we will do |
|---|---|---|---|
| F1 | If the link drops, `ServoJ` retries **forever** and never returns. The control loop would hang. Present in the versions checked from 3.8.1 to 4.0.2, but not in 3.7.8. | Source; Tested on the 3.9.9 file: still blocked after 3 s | Give the SDK's `robot` proxy a transport with a short timeout that raises an error the SDK does not swallow. Tested on both controllers. No SDK edit needed. |
| F2 | While the SDK reconnects, every call sleeps until it succeeds. | Source, 3.8.5 and later | *Corrected:* our driver reads the status port itself, so the SDK's reconnecting thread never runs. |
| F3 | In 3.9.9, if the robot closes the state connection, the SDK treats it as "no data yet" and keeps returning the **old joint angles** with no error. | Source | *Corrected:* every packet we read gets its arrival time, and old data stops the arm. |
| F4 | `RPC(ip)` does not raise an error when the connection fails. | Source | *Corrected:* the flag is spelled `is_conect` up to SDK 3.9.3. We ask for the version and wait for the first status packet instead. |
| F5 | `GetActualJointPosDegree` returns `(0, [...])` on success but a bare number on failure. | Source | Check the shape of every return value. |
| F6 | `ServoJ` only checks the two safety-stop inputs. It does not check the e-stop, collisions or fault codes. | Source | Check those fields ourselves in every cycle. |
| F7 | Servo commands wait in a queue. FAIRINO's own example limits how many are pending. | Source, example file | Monitor `mc_queue_len`. A growing queue means hidden delay, and queued points may still run after we stop sending. |
| F8 | UDP mode (`cmdType=1`) returns 0 when the packet is *sent*, not when it is accepted. | Source | Use the default XML-RPC mode. Keep UDP only as a fallback. |
| F9 | After a damaged packet the SDK sets J1 to J3 to **zero**. In 3.7.8 it also decodes the wrong bytes when packets arrive joined. Its status reader gives up after 30 ms of silence in 3.8.0 to 3.8.6. | Source; Tested | Read the status port ourselves, with a checksum. |
| F10 | Small jumps, high speeds, and commands outside servo mode are carried out. | Tested | All limits must be ours. See [SIMULATION.md](SIMULATION.md#fr5). |

### UR3

| # | Finding | Evidence | What we will do |
|---|---|---|---|
| U1 | `getActualQ()` returns the last stored value and carries no age. | Source | Use `getTimestamp()` to measure age for the 50 ms rule. |
| U2 | `teachMode()` and `endTeachMode()` wait for the robot and can block for a long time. | Source | *Corrected:* they run in a thread of the control process. They release Python's lock, and the loop stayed at 124.95 Hz. In the same process, one crash cannot leave the other half running. |
| U6 | Creating the UR3 connections freezes every Python thread. | Tested | They are made first, before the FR5 connects. |
| U3 | `disconnect()` does **not** end freedrive or stop the script on the robot. | Source | Always exit in this order: `endTeachMode()`, `stopScript()`, `disconnect()`. |
| U4 | If the program is killed outright, the UR3 could stay in freedrive. | Source | Use `setWatchdog()` and `kickWatchdog()`. Confirmed: it leaves freedrive after about 0.14 s, with a protective stop that you unlock on the pendant. |
| U5 | Connecting with `RTDEControlInterface` stops any program already running on the UR3. | Source | `check` and all read-only modes use `RTDEReceiveInterface` only. |

### LeRobot

| # | Finding | Evidence | What we will do |
|---|---|---|---|
| L1 | With `streaming_encoding=True`, version 0.6.1 **drops video frames** when the encoder is slow and only logs a warning. Images and joint data would then no longer line up. | Source | Use `streaming_encoding=False`. (Version 0.7.1 adds `encoder_drop_on_full`, which must be `False` if streaming is ever used.) |
| L2 | The saved `timestamp` is just `frame_index / fps`. It hides real timing errors. | Source | Save true times in the debug fields. `validate` uses those. |
| L3 | Any field starting with `observation` is treated as model input. | Source | Name debug fields `debug.*`, which training ignores. |
| L4 | MolmoAct2 finds the gripper by looking for "gripper" in the dimension **name**, and needs its values within [-1, 1]. | Source | Name the 7th value `gripper.pos`. Your 0 to 1 range is valid. |

Both pi0.5 and MolmoAct2 normalise state and action by quantiles, and LeRobot computes those when saving. Both pad 7 values up to 32, so 7 is fine.

## 4. Exact functions we will use

### UR3: `ur_rtde` 1.6.6

Reading, class `RTDEReceiveInterface(hostname, frequency, variables)`:
`getActualQ`, `getActualQd`, `getTimestamp`, `isConnected`, `getRobotMode`, `getSafetyMode`, `isProtectiveStopped`, `isEmergencyStopped`, `disconnect`

Freedrive, class `RTDEControlInterface(hostname)`:
`teachMode`, `endTeachMode`, `setPayload`, `setWatchdog`, `kickWatchdog`, `isProgramRunning`, `stopScript`, `disconnect`

No UR3 motion function (`moveJ`, `servoJ`, `speedJ` and so on) will be used anywhere.

### FR5: `fairino.Robot.RPC(ip)`

| Purpose | Call |
|---|---|
| Joint reading | `jt_cur_pos` in the SDK's `RobotStatePkg`, read from port 20004 |
| Status | Other fields of the same packet: `main_code`, `sub_code`, `EmergencyStop`, `collisionState`, `safety_stop0_state`, `safety_stop1_state`, `robot_state`, `rbtEnableState`, `mc_queue_len` |
| Versions and limits | `GetSoftwareVersion()`, `GetSDKVersion()`, `GetJointSoftLimitDeg(0)` (sent as low 1, high 1, low 2, ...), `GetForwardKin(joint_pos)` |
| Servo motion | `ServoMoveStart()`, `ServoJ(joint_pos, axisPos, acc, vel, cmdT)`, `ServoMoveEnd()` |
| Stop | `StopMotion()` |
| Gripper on digital output | `SetDO(id, status)` or `SetToolDO(id, status)` |
| Gripper on FAIRINO's gripper bus | `ActGripper(index, action)`, `MoveGripper(index, pos, vel, force, maxtime, block, type, rotNum, rotVel, rotTorque)`, `GetGripperMotionDone()`, `GetGripperCurPosition()` |
| Close | `CloseRPC()` |

Version differences that affect us:

| Firmware | `ServoJ` | State data |
|---|---|---|
| 3.7.4 and older | Compiled file only, source cannot be read | Not checked |
| 3.7.6 to 3.8.2 | No `id` argument | Port 20004 |
| 3.8.3 to 3.9.3 | Adds `id` | Port 20004 |
| 3.9.4 | Adds `cmdType` (UDP) | Port 20004 |
| 3.9.5 to 4.0.2 | Same as 3.9.4; `SetReConnectParam` available | Port 20005 |

The workspace box and minimum tool height use our own forward kinematics, because the loop should not depend on a network call. It is compared with `GetForwardKin` at every start.

FR5 link table (mm): d1 = 152, a2 = -425, a3 = -395, d4 = 102, d5 = 102, d6 = 100. *Corrected:* this is hardware V6.0. Hardware V5.0 has d4 = 130. The FR5-C and FR5-WML variants have different values.

### LeRobot 0.6.1

*Since 23 December 2026 the project uses 0.7.1, because only that version has the client for trained models. All tests of the recorder were repeated with it.*

`LeRobotDataset.create(...)`, `LeRobotDataset.resume(repo_id, root=...)`, `add_frame(frame)`, `save_episode()`, `clear_episode_buffer()`, `has_pending_frames()`, `finalize()`

`task` goes inside the frame. `timestamp` and `frame_index` must not be supplied.

## 5. Behaviour I propose where the brief is silent

- **Leader moves faster than the limit.** At 10 deg/s the FR5 will fall behind a normal hand motion. If the gap between the mapped UR3 pose and the command exceeds 15° (configurable), slow down and hold, then require re-alignment. Otherwise the FR5 would chase along a path you did not demonstrate.
- **Hard speed cap in code:** 60 deg/s. The FR5's rated maximum is 180 deg/s.
- **Robot mode and enabling.** The software will not enable the FR5 or change its mode. It will refuse to start and say what to set on the pendant.
- **Failed episodes.** They are not written to the training dataset. An option can save them to a separate `<name>_failures` dataset.
- **Tasks.** Instructions come from the `tasks` list in the settings, with any number of entries, shuffled evenly. The six cube-bowl pairs would be one such list.

## 6. Open questions, answered on the simulated controllers

| Question | Answer | Still to confirm on the real arm |
|---|---|---|
| How long does one `ServoJ` call take? | 0.4 to 0.7 ms, at most 5 ms | Yes, on your network |
| What does the FR5 do when commands stop? | Finishes the last one, still within about 24 ms | Yes, in Phase 4 |
| Does the watchdog end freedrive? | Yes, with a protective stop | Yes, in Phase 3 |
| Does `ServoJ` need automatic mode? | No. It also works in manual mode | No |

### What the VILAS paper adds

The paper you supplied ([arXiv 2605.02037](https://arxiv.org/abs/2605.02037)) trained VLA models on an FR5. It supports the design here: joint-to-joint mapping, 6 joints in radians plus the gripper, 640x480 at 30 fps from an overhead and a wrist camera. Its code is not published.

- 100 demonstrations gave pi0.5 84% success on single grasps, but 36% when several objects had to be grasped. The authors blame too little variety in the layouts. So rearrange objects widely between episodes.
- Gripper flicker caused failures. So the gripper changes only once per press.

## 7. Information needed from you

Needed for real FR5 code (Phase 3):

1. FR5 firmware version. The nameplate shows a standard FR5 built in November 2023, but not its firmware. If it was never updated, it may be older than 3.7.6, where the SDK is a compiled file whose source cannot be read. It might then need a firmware update first.
2. IP addresses of both robots. You enter these yourself in the settings.
3. UR3 PolyScope version, and the weight of anything mounted on its flange. A wrong payload makes the arm drift in freedrive.
4. Versions of `ur_rtde`, `fairino` and `lerobot` on the Linux PC, if already installed.

Needed for Phase 5:

5. Gripper model, how it is connected, and the output number or bus address.
6. Input device for hold-to-run and for the gripper. A foot pedal or a held button is safer than a keyboard key, because terminals do not report key release reliably.
7. Camera models.
8. Your list of instructions. Any tasks will do.

Phase 2 needs none of these.

## Sources

- [ur_rtde on PyPI](https://pypi.org/project/ur-rtde/)
- [FAIRINO Python SDK](https://github.com/FAIR-INNOVATION/fairino-python-sdk)
- [FAIRINO Python motion docs](https://fairino-doc-en.readthedocs.io/latest/SDKManual/PythonRobotMovement.html)
- [FAIRINO C++ motion docs](https://fairino-doc-en.readthedocs.io/latest/SDKManual/CPPRobotMovement.html)
- [FAIRINO robot parameters and link tables](https://fairino-doc-en.readthedocs.io/latest/CobotsManual/robot_brief_introduction.html)
- [UR link tables](https://www.universal-robots.com/articles/ur/application-installation/dh-parameters-for-calculations-of-kinematics-and-dynamics/)
- [MolmoAct2 in LeRobot](https://huggingface.co/docs/lerobot/main/molmoact2)
