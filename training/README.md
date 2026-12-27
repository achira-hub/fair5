# Training pi0.5 and GR00T N1.7 on the FR5 dataset

This folder turns a recorded dataset into a fine-tuned model on one 40 GB GPU. It uses LeRobot 0.7.1 for both models, and it never connects to a robot.

**Start with the [step-by-step guide](../docs/GUIDE.md).** It is in the project on the robot computer, in `docs/GUIDE.md`, and leads from the recordings to the robot. This page holds the details behind it. The background and sources are in [TRAINING_PHASE1_RESEARCH.md](../docs/TRAINING_PHASE1_RESEARCH.md).

There is one command, `./vla`. Without anything behind it, it shows what is ready and what to do next.

| Command | What it does |
|---|---|
| `./vla setup`, `./vla download` | Install everything, and download the models. Once |
| `./vla selftest pi05` | Tests this computer with practice data |
| `./vla train pi05 RECORDING` | Everything from the recording to a tested model |
| `./vla status [NAME]` | How it goes, or why it stopped |
| `./vla evaluate NAME` | The error of every checkpoint |
| `./vla serve NAME` | Lets the robot computer use the model |
| `./vla info` | What this computer has: GPU, queues, disk space |

If there is a Slurm queue, `./vla` puts the GPU work into it, after it has checked your command. Without one, the work runs at once in this window, so use `tmux` for a training.

## What has been tested

| Test | Result |
|---|---|
| Dataset checks, gripper direction, schedules (on a Mac) | Pass |
| Short training of small random versions of both models, on the CPU | Pass |
| Stopping a run and continuing it | Pass |
| Installation on a clean Linux as a normal user | Pass |
| The complete self-test of step 4, with the small versions, on the CPU | Pass |
| Serving both small versions to the robot program, also with real-time chunking | Pass |
| The complete way with one `./vla train` command, with a small pi0.5 and 4 updates | Pass |
| **The real models on an A100** | **Not tested yet.** The self-test does this |

## Setting up

- **Two kinds of computers.** Many universities have a login computer with internet, and GPU nodes where jobs run. `setup` and `download` need internet. Everything else does not.
- **Queue and time limit.** Set them once at the top of `server/run.sh`.
- **Small home folder.** Put this folder on a large disk. If you must keep it in your home folder, `export VLA_STORAGE=/path/to/large/disk/vla` in your `~/.bashrc` moves the downloads (about 60 GB), but not the trained models.
- **Driver.** `setup` works with NVIDIA driver 525 or newer. For an older one, use `./vla setup cu118`.
- **Fixed versions.** `setup` installs exactly the versions in `server/requirements-*.txt` and refuses files with another checksum. `download` takes the models and their tokenizers at fixed versions. After a change of `uv.lock`, write these lists again with `server/pin.sh`.
- **Load only your own checkpoints.** With `./vla setup cu118`, the GPU computer gets PyTorch 2.7.1, because no newer version is built for CUDA 11.8. PyTorch before 2.10.0 has a known hole ([CVE-2026-24747, GHSA-63cw-57p8-fm3p](https://github.com/advisories/GHSA-63cw-57p8-fm3p)): a checkpoint file made for that purpose can run code, although it is loaded in the safe way. So never continue from, or serve, a checkpoint of somebody else there. With the usual packages (`cu126`), PyTorch is 2.14.1.
- **The packages for the GPU computer have never run on a GPU.** All tests used PyTorch 2.15.0 on a Mac. `./vla selftest` is the first real test of them.
- **GPU slices.** If `./vla info` shows a slice (MIG), you get only a part of the card. Ask for the whole card.
- A message that TorchCodec cannot load FFmpeg is harmless. Videos are then read in another way, which can be slower. If your server offers FFmpeg 4 to 8 as a module, load it in `server/run.sh`, for example with `module load ffmpeg`.

## The self-test

`./vla selftest pi05` draws a small dataset in which a simple arm picks up a red or a blue block. It measures which batch size fits, trains the real model on this data, and compares predicted with recorded actions. The result is in `selftest/pi05/report.txt`, with two pictures next to it.

It needs up to 60 GB of disk space. Afterwards you can delete the `selftest` folder. The practice model is useless for the real robot, so never run it on the FR5.

## What `train` does

1. **Checks** the recording. `./vla check RECORDING` does only this.
2. **Prepares** a copy in `prepared/NAME`. The recording is only read, and videos are linked instead of copied when they are on the same disk. The copy holds the motion ranges that scale the actions. LeRobot leaves out the last second or so of every episode here, which cuts off movements at the end for GR00T. So `train` accepts only a recording or a copy made by `prepare`.
3. **Finds the batch size** that fits on this GPU, once, and keeps it in `measured.json`. Every weight update uses 32 samples. If pi0.5 does not fit completely, the vision encoder stays frozen (saves about 5 GB), and after that only the action part is trained (saves about 20 GB).
4. **Checks the disk space.** A run keeps 10 checkpoints of about 8 GB for pi0.5 and 14 GB for GR00T. The newest one also has the optimizer state (about 16 GB), which older ones lose, because only continuing needs it.
5. **Trains** with 8 passes over the data, in `runs/NAME`. The complete log is `runs/NAME.log`.
6. **Tests** the newest checkpoint on the last 10% of each task, which it has never seen.

| Option | Meaning |
|---|---|
| `--name NAME` | Another name than `pi05-RECORDING` |
| `--exclude 3 17` | Leave out these episodes. The program warns at every start if somebody has ticked an episode on the page that is not in this list, also if the copy was prepared before. Use the same ones for both models, or the comparison is not fair |
| `--passes 5` | Fewer or more passes over the data |
| `--checkpoints 4` | Keep fewer checkpoints |
| `--seed=1` | Any LeRobot option, written with `=`. The settings are in `configs/pi05.yaml` and `configs/groot.yaml` |

Do not continue a run with changed settings. LeRobot uses the settings saved in the checkpoint. Start a new run with `--name` instead.

## Which checkpoint to use

**Use the newest one, and let trials on the robot decide.** Recent studies on real arms, some with pi0.5, found that errors on unseen episodes do not tell which checkpoint works best ([1](https://arxiv.org/abs/2611.00283), [2](https://arxiv.org/abs/2611.12676)). They do show whether a model has learned anything.

**Do not worry if `eval_loss` in the log rises.** This was found for pi0.5 and two similar models while their actions still got better ([1](https://arxiv.org/abs/2611.00283)). GR00T learns with the same method, flow matching, so expect the same. So `./vla status` does not show it, but the error of the actions in degrees.

`./vla evaluate NAME` measures this for every checkpoint. It uses the first 16 steps of every prediction for both models. With `--training-episodes` it uses the episodes it was trained on, and with `--picture FILE` it saves a comparison of the first one. Give `NAME/2000` for a single checkpoint.

The training log stays on the server. Nothing is uploaded: when the log says `Uploading logs to Trackio`, it means a folder on the same computer.

## Serving

A trained GR00T also needs its base model on the computer that runs it. `./vla download run` gets what both models need for this.

`./vla serve NAME` runs until you stop it or the job ends, and serves one robot at a time. The makers of pi0.5 name more than 8 GB of GPU memory for this, for example an RTX 4090.

**The connection has no password.** So the server opens a file in a folder that only you can enter, and no port. You connect to it through SSH. `serve` prints the command, which is a new one each time, also for a Slurm node behind a login computer. The command ends at once if the port on the robot computer is already taken. If your university does not allow SSH to compute nodes, ask its support for the right way. Do not open a port with `--listen` instead: then every user of that computer, or of the network, could use the server, and send wrong actions to your robot by taking its place.

- `--rtc` also offers real-time chunking.
- Every checkpoint knows its robot, cameras and steps per second. A robot computer that differs is refused. A checkpoint from an older version of this program needs `--dataset` with the prepared dataset.
- **Speed matters.** From the pictures to the answer, network included, pi0.5 may take at most 0.75 s, and GR00T 0.19 s. `vla-fr5 check-model` measures it.

## Gripper direction

The recording uses 0 = closed and 1 = open. pi0.5 was pretrained the other way around. `prepare` handles this for pi0.5 inside the statistics, and every checkpoint stores it. So:

- The recording and the robot program always use 0 = closed.
- **Never train pi0.5 with another program on a dataset that was not made by `prepare`.**
- Load a checkpoint together with its own `policy_preprocessor.json` and `policy_postprocessor.json`. LeRobot does this by itself.

## Using NVIDIA's or openpi's own code

Both need the older v2.1 format. NVIDIA's converter renames the dataset it is given and can delete it, so never run it on your recording. Use this command, which works on a copy:

```bash
./vla export-v21 /path/to/recording datasets/v21 --converter /path/to/Isaac-GR00T/scripts/lerobot_conversion
```

It needs `ffmpeg`. Note that openpi then needs its own gripper flip, because this copy keeps 0 = closed.

## Tests

```bash
uv run pytest
```

The tests need the recorder package in the folder above, so run them in the full project.
