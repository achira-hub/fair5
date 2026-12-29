# From nothing to a robot that works by itself

This is the whole path. Do the steps in order. Each one says on which computer you type, what you should see, and what to do if you do not.

> **Nothing here has been tested on real hardware yet.** The program was tested with simulated robots, made-up cameras and very small models. So the first time with each real part is a test. Go slowly, and stop when something is not as described.

| Part | State | What you do |
|---|---|---|
| UR3 and FR5 | Tested on the makers' simulated controllers only | Step 2 |
| **Moving the real FR5** | **Locked in the program** | Step 2. The lock is opened after you have done the first connection and agreed to go on ("phase 4") |
| Cameras | USB cameras are supported, tested only with video files | Set them up in step 2 |
| Pedal | **No driver yet**, because the model is not chosen | Needed before the FR5 can move |
| Gripper | **No driver yet**, because the model is not known | Needed before real recordings |
| University GPU (A100) | Not tested | The self-test in step 1 does this |

You can do **step 1 today**, without any robot. Real recordings, and so everything from step 3 on, need step 2 first.

You use two computers:

| Computer | Folder | Its command |
|---|---|---|
| **ROBOT computer**: a Linux PC beside the arms and cameras | the whole project | `uv run vla-fr5 ...` |
| **GPU computer**: for example at the university | only `training` | `./vla ...` |

Both commands work only inside their folder. `YOU@GPU-COMPUTER` stands for your own login there.

**Lost?** Type `./vla status` on the GPU computer, or `uv run vla-fr5 status` on the robot computer. Both show what is ready and what comes next.

| Word | Meaning |
|---|---|
| Episode | One recorded demonstration of a task |
| Checkpoint | The model as it was at one moment of the training, saved on the disk |
| Loss | How wrong the model still is on the training data. It should fall |
| Queue (Slurm) | Many universities let you hand in GPU work, which then waits for its turn |
| Pendant | The robot's own hand-held control panel |
| Pedal, hold-to-run | The FR5 can move only while you hold this. It must have a cable, never radio |
| Stand-in | A made-up part that the program uses while the real one is missing |
| Trial | One attempt of a trained model on the robot |
| Loose, hand-guiding | The UR3 can be moved by hand. **It can sink, so hold it** whenever the page says that it becomes loose |

## Step 1. Set up the GPU computer (once)

**On the ROBOT computer**, or wherever the project is now, copy the `training` folder. Copy it to a large disk if your home folder is small:

```bash
rsync -a --exclude .venv training/ YOU@GPU-COMPUTER:vla/
```

**On the GPU computer**, install [uv](https://docs.astral.sh/uv/). Then:

```bash
cd ~/vla
```

```bash
./vla setup
```

Log in to the Hugging Face website and accept the licence on both pages. Only you can do this:

- [google/paligemma-3b-pt-224](https://huggingface.co/google/paligemma-3b-pt-224)
- [nvidia/Cosmos-Reason2-2B](https://huggingface.co/nvidia/Cosmos-Reason2-2B)

```bash
.venv/bin/hf auth login
```

```bash
./vla download
```

Now test this computer with practice data, one after the other. Expect two to three hours for each. That is an estimate:

```bash
./vla selftest pi05
```

```bash
./vla selftest groot
```

**You should see:** `ok` for the models and both self-tests in `./vla status`.

**Disk space:** about 60 GB for this step. You can delete the `selftest` folder afterwards. Training both models needs about 270 GB more, or about 140 GB with `--checkpoints 4`.

| Problem | Do this |
|---|---|
| The queue refuses the job | Write your queue and project name at the top of `server/run.sh`. `./vla info` lists the queues |
| `PyTorch sees no GPU` | The driver may be old. Try `./vla setup cu118` |

## Step 2. Set up the robot computer and the hardware (once)

**On the ROBOT computer**, in the project folder:

```bash
uv sync --extra dataset --extra robots
```

Everything on this computer is done on one page in the browser. First practise with made-up arms, not beside a moving one:

```bash
uv run vla-fr5 web --mock
```

At the bottom of the page are sliders for both arms, a pedal, emergency stops and cables. Do every test there once. Recording, repeating a recording, and trials of a model are there too. Ctrl+C in the terminal ends the page.

For the real robots, leave out `--mock`. Then the program only reads, and nothing can move the FR5:

```bash
uv run vla-fr5 web
```

The page always names the next step. It remembers what was tested, and when a setting has changed, it asks for the test again. Connect the real parts in this order:

1. **Both robots, only reading:** [First connection](FIRST_CONNECTION.md). It ends with a saved calibration.
2. **Cameras:** enter them on the **Settings** page. Fix them so that nobody can move them by accident. The test **Cameras** saves how they look now, and finds a camera that was moved later.
3. **Pedal and gripper:** buy only a pedal with a cable. Each needs a small driver for your model, see [Your own gripper, camera, pedal, arm or model](REFERENCE.md#your-own-gripper-camera-pedal-arm-or-model).
4. **First motion of the FR5:** [First motion](FIRST_MOTION.md). The program refuses this until phase 4 is approved.

**You should see:** the overview of the page says `Next: Test recording`, and `uv run vla-fr5 status` names no stand-in any more.

## Step 3. Record and check

**On the ROBOT computer.** Write your tasks on the **Settings** page first, one sentence each. The model learns exactly these words. Then start the page so that it may move the FR5. This works only after step 2:

```bash
uv run vla-fr5 web --enable-motion
```

**Every day, before anything else:**

1. **Stops and cables**, with **For today: pedal and emergency stops**. The FR5 does not move on a day without it.
2. **Cameras.** It shows at once if one was moved since the last time. Recordings and trials are refused on a day without it.

**Then:**

1. **Test recording.** One short episode, and the page measures it: missing steps, dropped pictures, the delay of the FR5, and whether pictures and arm belong together.
2. **Repeat a recording.** The FR5 repeats this episode several times. If it does the task again, your recordings are right. Do this before you record a hundred of them.
3. **Record.** Give the recording a name, for example `cube`. The page guides you through each episode, and asks whether it worked.

- Record at least 100 episodes for each task.
- Put the objects in other places every time. **Keep your fingers out of the gripper while you do it:** it follows its button also while the pedal is released and the FR5 stands still.
- **Begin to move as soon as the recording starts.** A model that has seen arms waiting may wait forever.
- Leave the cameras where they are, from the first recording to the last trial.

After every session, open **Look at recordings**. It checks every episode, and plays the videos next to the curves of all joints. Tick **Leave this episode out of the training** for each one that you would not want to see repeated.

**You should see:** a green mark at every episode. At the end of the page is the command for step 4, with the episodes to leave out, such as `--exclude 3 17`.

## Step 4. Train

**On the ROBOT computer**, copy the recording:

```bash
rsync -a datasets/cube YOU@GPU-COMPUTER:vla/recordings/
```

**On the GPU computer**, one command for each model. The runs are then called `pi05-cube` and `groot-cube`:

```bash
./vla train pi05 recordings/cube
```

```bash
./vla train groot recordings/cube
```

To leave out episodes, add for example `--exclude 3 17`. Use the same ones for both models. The ticks of the page come along inside the recording, so `./vla train` warns you if you forget one of them.

The command checks the recording, prepares it, finds the batch size that fits on the GPU, trains, and tests the result.

- **With a queue** it says `Job ... is in the queue`. You can log out.
- **Without a queue** it runs in this window and stops when you log out. So type `tmux` before the command. Leave it running with **Ctrl+B**, then **D**, and come back with `tmux attach`.

To see how it goes:

```bash
./vla status
```

**You should see:** a line such as `pi05-cube  training, step 4000 of 20000 (20%), loss 0.041, about 9 h 20 min left`, and later `finished`.

**It stopped?** Give exactly the same command again. It continues from the last checkpoint. That is normal when your university limits the time of a job.

| Problem | Do this |
|---|---|
| `STOPPED` in the status | `./vla status pi05-cube` says why |
| Not enough disk space | Delete the `selftest` folder, or add `--checkpoints 4`. Delete runs only if you no longer need them |
| `the recording has changed` | You recorded more. Start a new run with `--name pi05-cube-b` |

## Step 5. Look at the result

**On the GPU computer:**

```bash
./vla status pi05-cube
```

It shows the error in degrees on episodes that the model has never seen, next to the error of a robot that never moves.

**You should see:** an error far below the one for never moving.

**On the ROBOT computer**, fetch the picture and open it. Predicted and recorded movement should lie close together:

```bash
rsync -a YOU@GPU-COMPUTER:vla/runs/pi05-cube/new-episode.png .
```

> **`NOT USABLE`? Stop here with this model.** It is worse than a robot that never moves, so never run it on the FR5. Usual causes: too few episodes, episodes that begin with a pause, or a training that was too short. Record more, then train again with a new `--name`.

**What this does not tell you:** whether the task works. Two models with nearly the same error can be very different on the robot. So use the newest checkpoint, and let trials decide.

## Step 6. Connect the model to the robot

**On the GPU computer:**

```bash
./vla serve pi05-cube
```

Its output shows a ready `ssh` command. **On the ROBOT computer**, start that command in a second terminal and leave it open. It prints nothing, and that is right. **If it prints an error or ends, there is no connection.** Give the whole command again, together with the part before `ssh`. That part makes the folder `~/.vla-fr5`, which only you can enter. The model is reached through a file in it, so no other user of this computer can answer in its place. The command is a new one each time you start `serve`.

Wait until the output on the GPU computer says `Policy server ready`. Then test the model **on the ROBOT computer**. Nothing moves. On the page, open **Answers of the model**. Choose the recording. Under **Only these episodes**, enter those that `./vla status pi05-cube` names, because the model has never seen them.

**You should see:** `Passed`, and curves of the model that lie close to those of the recording. **Do not go on without it.** The program does not let a model move the FR5 that has not passed this.

| Problem | Do this |
|---|---|
| `No model answers` | Is `Policy server ready` there? Does the `ssh` command still run, and is it the one from this start of `serve`? |
| `ssh` says `cannot bind to path` or `cannot listen to path` | The folder is missing. Give the whole command, together with `mkdir` before it |
| The folder `is open to other users` | Give the `chmod` command that the message names |
| It worked with an older version of this program | On the page **Settings**, the address of the model must be `private`. With any other address, the real FR5 does not move |
| `TOO SLOW` | See [If answers are slow](#if-answers-are-slow) |
| `NOT USABLE` | The result in step 5 was good? Then compare camera names, sizes and places with those of the recording |

**To stop the model:** press **Ctrl+C** on the GPU computer, or `scancel` with the job number if it runs in a queue.

## Step 7. Dry run

**On the ROBOT computer.** The model sees the real cameras and the real FR5, but nothing moves. On the page, open **Dry run of the model** and choose the recording.

1. The table shows how far each joint of the FR5 is from where your recordings begin. Turn them with the pendant until you read `start pose OK`.
2. Press **Start the model**, then hold the pedal. The model runs, but the FR5 stands still. The faint arm shows where the model wants to go.
3. Release the pedal to end it.

**You should see:** the faint arm moves a few degrees, in the direction in which your task begins. Do it several times, with the objects in different places.

**Not good:** large values from the beginning, or values that jump. More than 8 degrees would stop a real trial.

## Step 8. Trials on the robot

> **This moves the real FR5 by itself, and nobody knows exactly where.** It is locked until phase 4 is approved.
>
> - Never run a model that was `NOT USABLE` in step 5 or 6.
> - A second person holds the emergency stop and watches only the FR5. Everybody stays out of its reach.
> - The FR5 must be switched on and enabled on its pendant, with its own speed limit, joint limits and collision detection on. The program never does this for you.
> - Clear the table of everything that must not be hit.

Start the page with `uv run vla-fr5 web --enable-motion`, and open **Trials**. Give the results a name, for example `pi05-cube`. Choose the recording, and begin with **4 times slower**.

1. Bring the FR5 to the start pose, and place the objects.
2. Press **Start the model**, then hold the pedal. If you hold it already, release it first: every trial needs a new press. The model moves the FR5.
3. **Release the pedal to stop it.** That works at any time. The FR5 also stops when the trial ends, although you still hold the pedal.
4. The page asks whether it did the task.

When it looks safe, choose a higher speed.

**After an emergency stop or a fault:** the test ends. Find out what happened. Clear the stop on the robot's pendant. Then do the test **Connections** until nothing fails, before you start again.

### Compare both models

1. **On the GPU computer**, stop the first model with **Ctrl+C** or `scancel`. Start the other one with `./vla serve groot-cube`. End the old `ssh` command, and start the new one from the output.
2. **On the ROBOT computer**, repeat steps 6 and 7 with it.
3. Do the trials with **another name for the results**, here `groot-cube`. Use the same speed and the same number of trials: at least 10 for each model, and at least 5 for each task.
4. Open **Compare models**.

**You should see:** either which model is better, or that more trials are needed. With 10 trials each, only a very clear difference counts, such as 9 against 2 successes. With 20 each, 17 against 8 is enough. If the page warns that the comparison is unfair, for example because of different speeds, it names no winner.

### If the robot does not do the task

| What you see | Most likely cause |
|---|---|
| `The model wanted to go too far away` | The model jumps. Not enough training or episodes, or cameras that differ from the recording |
| It hardly moves | It does not stand where the recordings begin, or the recordings begin with a pause |
| It moves to a wrong place | A camera was moved, or the objects lie where you never recorded them |
| It comes close but misses | Too few episodes. Record more there |
| It stops again and again to wait | See below |
| It worked at first, and later not | The light or a camera has changed |

Better recordings help more than longer training.

## If answers are slow

pi0.5 must answer within 0.75 s, and GR00T within 0.19 s, network included. Try these in order:

1. **Run the model on a computer in the same room.** The makers of pi0.5 name more than 8 GB of GPU memory. Do step 1 there, but with `./vla download run` instead of `./vla download`, and without the self-tests. Then copy the trained model from the university computer:

   ```bash
   ssh YOU@NEAR-COMPUTER mkdir -p vla/runs/pi05-cube
   ```

   ```bash
   rsync -a runs/pi05-cube/checkpoints/last/pretrained_model/ YOU@NEAR-COMPUTER:vla/runs/pi05-cube/
   ```

2. **Send smaller pictures.** In `config/local.yaml`, add `model: {options: {jpeg_quality: 90}}`.
3. **Go slower.** Choose **2 times slower** in the test **Answers of the model**, and the same or a slower speed in the trials. A model that answered in time only at a lower speed is refused at a higher one.

## All commands on one page

| GPU computer | |
|---|---|
| `./vla status` | What is ready, how the training goes, what comes next |
| `./vla train MODEL RECORDING` | Everything from the recording to a tested model. `MODEL` is `pi05` or `groot` |
| `./vla status NAME` | All checkpoints of a run, or why it stopped |
| `./vla evaluate NAME` | The error of every checkpoint |
| `./vla serve NAME` | Lets the robot computer use the model. `NAME/2000` takes an earlier checkpoint |
| `./vla COMMAND --help` | All options |

| ROBOT computer | Can the FR5 move? |
|---|---|
| `uv run vla-fr5 web --mock`: the page, to practise | No |
| `uv run vla-fr5 web`: the page. Settings, tests, looking at recordings | No |
| `uv run vla-fr5 web --enable-motion`: the page, with every test, recording and trials | **Yes** |
| `uv run vla-fr5 status`: what is real, what is a stand-in, what comes next | No |
| `uv run vla-fr5 check`: tests every connection | No |
| `uv run vla-fr5 record RECORDING --enable-motion` | **Yes** |
| `uv run vla-fr5 validate RECORDING`: finds bad episodes | No |
| `uv run vla-fr5 check-model RECORDING`: tests connection, delay and answers | No |
| `uv run vla-fr5 run`: dry run | No |
| `uv run vla-fr5 run RESULTS --enable-motion`: trials | **Yes** |
| `uv run vla-fr5 results RESULTS RESULTS`: compares models | No |

The commands below the page do the same in the terminal, and follow the same rules. The FR5 does not move before the tests on the page are passed.

Your own settings belong in `config/local.yaml`. Every command on the robot computer uses this file by itself, except with `--mock`.

**Messages that you can ignore:** `TorchCodec could not load`, `Redirects are currently not supported`, and on a Mac `objc[...] Class ... is implemented in both`.
