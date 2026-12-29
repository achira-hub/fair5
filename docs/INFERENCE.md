# Running a trained model on the FR5: research, design and test results

Date: 23 December 2026. How to use it is in the [reference](REFERENCE.md#run-a-trained-model) and the [step-by-step guide](GUIDE.md). This page says why it is built this way.

**Goal:** pi0.5 or GR00T N1.7, fine-tuned on our recordings, moves the FR5. The model runs on a GPU computer, and the FR5 stays behind the same safety checks as in teleoperation.

How sure each statement is: **[tested]** we ran it, **[source]** read in the official code or a paper, **[open]** not known yet.

## 1. What the research showed

**LeRobot 0.7.1 already has what we need [source].** `lerobot-policy-server` loads a checkpoint on the GPU computer. Its client on the robot computer sends pictures and joint angles, and plays the predicted actions while the next prediction is being made. It supports our two models, handles delays, and refuses a client whose joints, cameras, units or step rate differ from the model's. So we use it instead of writing our own.

LeRobot itself has not confirmed pi0.5 or GR00T with this server on a real robot yet. It lists both as "candidates" **[source]**. So we tested both with small random versions, see section 4.

**Both models predict many steps at once** (50 for pi0.5, 16 for GR00T). There are three ways to go from one prediction to the next:

| Way | What happens | Judgement |
|---|---|---|
| Wait | The arm plays all steps, stops, and waits for the next prediction | Simple, but the arm stops every time. VILAS ran its FR5 without looking again within a prediction |
| **Aligned** | The next prediction is made while the arm moves. Steps that the arm has already made are dropped | **Our default.** Works with every checkpoint. LeRobot also recommends it as the start |
| Real-time chunking (RTC) | As above, and the model is also told what is already planned, so that both predictions fit together | Bridges longer delays. Costs extra time and memory for each prediction. Available with `--rtc` |

What matters for speed:

- VILAS measured 83 ms per prediction for pi0.5 and 64 ms for GR00T N1.6 on an H200 **[source]**. NVIDIA reports 28 ms for GR00T N1.7 on an H100 with its fastest software and one camera **[source]**. For the A100 there is no number **[open]**.
- The RTC authors saw no loss of success with up to 200 ms of extra delay, and normal waiting suffered much earlier **[source]**.
- pi0.5 predicts 1.67 s ahead and GR00T 0.53 s. The arm trails its target by about 0.15 s, and the next prediction must arrive before the rest of this one is over. So a prediction, network included, may take **0.75 s with pi0.5, but only 0.19 s with GR00T**.
- Two uncompressed 640x480 pictures are 1.8 MB. That takes 15 ms at 1 Gbit/s, and 150 ms at 100 Mbit/s. For a slower network there is JPEG compression.
- GR00T 2 is announced, but no weights could be found on 23 December **[source]**.

**Errors on recordings do not tell which checkpoint works.** A study with 930 trials on a real arm, also with pi0.5, found no link between this error and success among models trained on the same data. The error on unseen episodes (`eval_loss`) even rose while the actions got better. A second study with pi0.5 came to the same result. So the guide says: take the newest checkpoint, and let trials decide.

**The most common failure in that study was an arm that never began to move.** For one kind of model, trained on demonstrations with pauses at the beginning, this ended 96% of the trials. So the start of every recording matters, and so does the start pose of every trial.

## 2. Design

```text
 GPU computer                          Robot computer (Linux)
+----------------------+   pictures   +-----------------------------------------------+
| ./vla serve          |   joints     | vla-fr5 run                                   |
|                      | <----------- |   cameras, gripper, your keys, trial results   |
| LeRobot's policy     |              |   LeRobot's client: queue of coming actions    |
| server with pi0.5    | -----------> |        | one target 30 times a second          |
| or GR00T             |   actions    |        v                                       |
+----------------------+              |   control process, 125 Hz                      |
                                      |   pedal, limits, fault rules  ---->  FR5       |
                                      +-----------------------------------------------+
```

**The model takes the place of the UR3, and nothing else changes.** Its targets go through the same control process: hold-to-run pedal, speed and acceleration limits, joint limits, workspace, tracking check and fault rules. The model has no way to send anything to the FR5 directly.

Extra rules for a model:

1. It moves the FR5 only during a trial that you started, **and** only while you hold the pedal. The press must come after the start. When a trial ends, the FR5 brakes, also if the pedal is still held.
2. When you press the pedal, the first target is where the FR5 stands. The model then predicts from a fresh picture. Nothing from before the press is used. Without a fresh picture, the FR5 does not start.
3. If the model is late, the FR5 stops on the way and waits, for at most one second. If the model or the network fails, it brakes and stays stopped.
4. If a target is more than 8 degrees away from where the FR5 is told to be, it brakes. In teleoperation this limit is 15.
5. The gripper value is limited to 0 to 1. An open/close gripper switches at 0.4 and 0.6, so that it does not flicker. It acts when the arm has reached the step it belongs to, as in the recording. A step that was reached is over: small trembling of the targets cannot open the gripper again.
6. If the gripper gives no new position for 0.25 s, the trial ends. A recording has the same limit.
7. Server and robot must agree on joint names and order, radians, gripper direction, camera names, picture size and steps per second. If one differs, nothing starts.

**The connection has no password.** LeRobot's plain connection does not check who connects. So by default the server opens no port at all, but a file in a folder that only you can enter. The robot computer reaches it through SSH, which checks and encrypts **[tested with a relay in place of SSH]**. Other users of a shared GPU computer can neither use the server nor take its place. **On the robot computer it is the same:** `ssh` ends in a file in `~/.vla-fr5`, not at a port. A port there could be taken by any other user, who could then steer the FR5 in place of the model **[tested over such a file]**. With `--listen tcp/127.0.0.1:7447`, every user of that computer could do both. So with a real FR5, only the address `private` is accepted. A server that claims to predict more than 5 s ahead is refused, because old pictures would then count as new. The robot computer itself makes one outgoing connection and opens no port **[tested]**.

**Slower, but not with the speed limit alone.** With only a lower speed limit, the FR5 would fall behind the model, and rule 4 would stop it. So `--slower 4` plays the predicted steps at a quarter of the speed. The speed limits of the joints and of the tool become a quarter as well, so that a sudden wrong jump is slow too. The model then also has four times as long to answer.

## 3. What was built

| Part | Content |
|---|---|
| One LeRobot version | The recorder moved from 0.6.1 to 0.7.1, because the client exists only there. One line had to change. All recorder tests were repeated |
| GPU side | `./vla serve NAME`. Training now writes into every checkpoint which robot it is for |
| Robot side | `vla-fr5 run`: dry run, or trials with a result list and a success rate |
| Check without a robot | `vla-fr5 check-model RECORDING`: sends recorded pictures to the server and compares the answers with what was recorded. It also measures the delay. A model must be right in at least 80% of the steps with an open gripper, and in 80% of those with a closed one. Otherwise it is not usable, however good its joints are |
| Start pose | `run --recording RECORDING` shows where the recorded episodes begin and which joint to turn, and refuses an instruction that was never recorded |
| Comparison | `vla-fr5 results`: success rates of several models, and whether the difference can be chance. A winner is named only below 0.35%, because people look again after every few trials, and never in an unfair comparison. Two models are compared task by task, so that an easy task that was tried more often is no advantage. It needs at least 10 trials with each model, and 5 of every task. Trials that were not counted are kept, and their number is shown. So is a trial that was ended with Ctrl+C before anybody said whether it succeeded |
| Hints | A trial in which the arm hardly moves is named. `validate` warns if nothing moves in the first second of an episode |

Real FR5 motion stays locked until Phase 4 is approved. After that, a model may move the FR5 only when this one model has passed the tests **Answers of the model** and **Dry run of the model** on the page (`uv run vla-fr5 web`).

## 4. What the tests showed

All on 23 December 2026, without a real robot or a trained model.

**The arm jerked back at every new prediction, and this is corrected.** Even a perfect model was 20% too slow at first. The arm trails its target, because it glides and speeds up gently. A new prediction starts where the arm *is*, so it repeated the steps that were still on their way. Our program now tells LeRobot's client how many steps the arm has not reached yet:

| Perfect model, 38 degrees, delay 100 ms | Recorded | Before | After |
|---|---|---|---|
| Time, 50 steps per prediction (like pi0.5) | 4.79 s | 5.76 s | 4.90 s |
| Time, 16 steps per prediction (like GR00T) | 4.79 s | 5.73 s | 4.87 s |
| Largest step back of the target | | 0.95° | 0.10° |

**On FAIRINO's simulated controller** the same kind of model needed 2.24 s for a movement that should take 2.29 s, and 6.43 s instead of 6.87 s at a third of the speed. Firmware 3.7.8 gave the same. The FR5 trailed the targets by 0.18 s. Details are in [SIMULATION.md](SIMULATION.md#a-model-instead-of-the-ur3).

**Both real model types work through the whole chain,** in small versions that were trained for only two steps. They were served on this Mac's graphics chip:

| | pi0.5 | GR00T N1.7 |
|---|---|---|
| Delay for one prediction, on this Mac | 0.22 s | 0.26 s |
| With real-time chunking | Works | Works |
| `check-model` | Rejected it as useless, which is right | Better than standing still, but rejected as too slow, which is right |
| Moving the made-up FR5 | It jumped by 40°, and was stopped before the FR5 followed | Ran 7 s. It waited 7 times, and never with `--slower 2` or `rtc` |

**A small trained-format model gave the same answers** through the server as in an offline test, to within 0.0001. So units, colours, camera order and step order are right.

**Failures that were tried:** server crashed, killed or frozen; model too slow; a jump of 40°; an invalid number; a camera that stops; pedal released; Ctrl+C. The FR5 stopped each time. A model for another robot, other cameras, another picture size or another step rate was refused before anything moved.

**Two problems found on the way:**

- `evaluate` and the new `serve` still asked the internet for GR00T's tokenizer. On a GPU node without internet this would have failed. Both now read it from the disk.
- LeRobot's server demands a picture for the third camera of pi0.5, which does not exist here and is masked in training. `serve` leaves it out, as LeRobot itself does for another model.

## 5. What is still open

- **Speed on the A100**, and over your network. `check-model` measures it.
- **Whether a task succeeds.** Only trials with a trained model and the real FR5 can show that.
- **Which computer runs the model.** The university's A100 works only if a tunnel to it is allowed and fast enough. Otherwise a computer with a GPU next to the robot is needed. For pi0.5, its makers name an RTX 4090.
- LeRobot itself has not confirmed pi0.5 or GR00T with this server on a real robot.

## Sources

- LeRobot 0.7.1: [remote inference guide](https://huggingface.co/docs/lerobot/v0.7.1/remote_inference), [real-time chunking](https://huggingface.co/docs/lerobot/v0.7.1/rtc), and the source code
- Real-time chunking: [paper](https://arxiv.org/abs/2506.07339), [article](https://www.pi.website/research/real_time_chunking), and the [version for training](https://arxiv.org/abs/2512.05964)
- VILAS on the FR5: [arXiv 2605.02037](https://arxiv.org/abs/2605.02037)
- GR00T N1.7 on an H100: [arXiv 2609.16705](https://arxiv.org/abs/2609.16705), and [NVIDIA's overview](https://developer.nvidia.com/isaac/gr00t)
- GR00T 2: [NVIDIA GEAR](https://research.nvidia.com/labs/gear/gr00t-2)
- Choosing a checkpoint, and arms that never start: [arXiv 2611.00283](https://arxiv.org/abs/2611.00283), [arXiv 2611.12676](https://arxiv.org/abs/2611.12676)
- pi0.5 hardware needs: [openpi](https://github.com/Physical-Intelligence/openpi)
