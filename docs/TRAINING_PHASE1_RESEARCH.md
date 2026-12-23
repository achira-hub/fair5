# Training pipeline, phase 1: research

Date: 23 December 2026. Approved the same day. The pipeline that follows from it is in [training/](../training/README.md). Points corrected while building it are marked **[corrected in phase 2]**.

**Goal:** fine-tune pi0.5 and the latest GR00T on the FR5 dataset, on one A100 with 40 GB.

How sure each statement is: **[tested]** we ran it, **[source]** read in the official code or docs, **[estimate]** our own arithmetic, **[open]** not known yet.

## 1. Recommendation

| Question | Choice |
|---|---|
| Models | pi0.5 (`lerobot/pi05_base`) and **GR00T N1.7** (`nvidia/GR00T-N1.7-3B`) |
| Training software | **LeRobot 0.7.1 for both models** |
| Backup | The makers' own code: openpi for pi0.5, Isaac-GR00T for GR00T |
| Action format | Joints relative to the current pose, gripper absolute |
| pi0.5 on 40 GB | Full fine-tune at a small batch if the memory test passes. Otherwise freeze the vision encoder |
| GR00T on 40 GB | NVIDIA's default: train the action head, keep the vision-language part frozen |
| Data | At least 100 good episodes per task, 200 or more if possible, with varied object positions |
| Final judge | Success rate on the real robot, not the training loss |

Why LeRobot for both:

- It reads our v3.0 dataset directly **[tested]**. openpi and Isaac-GR00T both need the older v2.1 format.
- Both models then see the same data, the same held-out episodes and the same training loop, so the comparison is fair.
- Published LIBERO results are close to the original code: pi0.5 97.5% against 96.85% for openpi. GR00T N1.7 96.5% against about 97.0% for NVIDIA's own four suites **[source]**.

## 2. Which GR00T is the latest

**N1.7 is the latest version that can be used today.**

GR00T 2 (N2) was announced in November 2026. NVIDIA's page says "Code Available in December", but on 23 December there were no weights on Hugging Face and no release in the repository. A branch named `codex/n2-action-expert` exists, but it is not a release.

N2 matters because NVIDIA reports 95% success on new tasks after five demonstrations per task and a 30-minute fine-tune on one RTX 5090. We have not verified this. **Check again before the real training starts.** The pipeline should keep model settings in separate files so that N2 can be added.

## 3. What fits in 40 GB

Memory before any image is processed, calculated from the published weight files **[estimate]**. The card has about 42.9 GB in the same units, and some of that is taken by CUDA.

| Setup | Weights | Gradients and Adam | Total | Left for the batch |
|---|---|---|---|---|
| pi0.5, everything trained | 8.1 GB | 24.2 GB | **32.3 GB** | about 10 GB |
| pi0.5, vision encoder frozen | 8.1 GB | 19.2 GB | **27.3 GB** | about 15 GB |
| pi0.5, only the action expert trained | 8.1 GB | 4.2 GB | **12.2 GB** | about 30 GB |
| GR00T N1.7, action head trained | 13.8 GB | 19.4 GB | **33.3 GB** | about 9 GB |

The pi0.5 rows are for LeRobot in bfloat16, where the vision encoder stays in float32. The GR00T row is for float32 weights with bfloat16 calculation.

This agrees with the published figures **[source]**:

- LeRobot lists 24 to 40 GB for both models at batch 8, and names the A100 40 GB as a suitable card.
- NVIDIA asks for 40 GB or more, and says the default fine-tune stays under about 35 GB.

What does **not** fit:

- **openpi's full pi0.5 fine-tune.** It needs more than 70 GB. Its LoRA version needs more than 22.5 GB and does fit.
- **LeRobot's example pi0.5 command.** Batch 64 is sized for an 80 GB card.
- **Weight averaging (EMA) with a full pi0.5 fine-tune.** LeRobot keeps the average in float32 on the GPU, which adds 14.5 GB.
- **Training GR00T's language or vision part.** NVIDIA recommends 80 GB or more for this.

These are calculations, not measurements. **The first job on the A100 is a short memory and speed test.**

### Training time

LeRobot gives 4 to 8 hours for pi0.5 on an A100 40 GB, for 225,000 samples, and says real runs differ by 50% or more **[source]**. Scaled to our data **[estimate]**:

| Data | 5 passes | 10 passes |
|---|---|---|
| 100 episodes of 40 s (120,000 frames) | 11 to 21 h | 21 to 43 h |
| 200 episodes of 40 s (240,000 frames) | 21 to 43 h | 43 to 85 h |

LeRobot says imitation learning usually needs 5 to 10 passes over the data.

For GR00T there is no published A100 figure **[open]**. From NVIDIA's H100 benchmark, the calculation alone would take about 1.5 hours for 20,000 steps at batch 32, without loading images **[estimate]**. Loading video will probably be the limit, so the number of CPU cores matters.

## 4. Starting settings

All options below were used in short training runs with small random versions of both models **[tested on a CPU, not on a GPU]**.

**LeRobot counts small batches as steps, not weight updates [corrected in phase 2].** With batch 8 and 4 accumulation steps, 30,000 LeRobot steps are only 7,500 updates. The learning-rate schedule counts the same way. The `train` command therefore takes the number of passes over the data and calculates the rest.

### pi0.5

| Setting | Start value | Reason |
|---|---|---|
| `policy.pretrained_path` | `lerobot/pi05_base` | Official port of the base model |
| `policy.dtype` | `bfloat16` | Needed for 40 GB |
| `policy.gradient_checkpointing` | `true` | Less memory, slower |
| `batch_size` | 8 | From the memory table. The test decides |
| `accelerator.gradient_accumulation.steps` | 4 | Gives an effective batch of 32, openpi's default |
| `policy.chunk_size` | 50 | As pretrained. 1.67 s at 30 Hz |
| `policy.use_relative_actions` | `true` | Matches openpi's own UR5 example |
| `policy.relative_exclude_joints` | `["gripper"]` | Matches our name `gripper.pos` |
| Learning rate | 2.5e-5, falling to 2.5e-6 | openpi default |
| `policy.empty_cameras` | 1 | pi0.5 expects three cameras. We have two |

One risk: weights stored in bfloat16 can round away very small updates. openpi keeps the weights it trains in higher precision. If the loss stops falling early, compare with openpi's LoRA.

If the settings above do not fit, set `policy.freeze_vision_encoder=true`. If that also fails, use openpi's LoRA.

**Statistics must be recomputed for relative actions** with the same chunk size, using `lerobot-edit-dataset`. We ran this function on test data and it changed the six joints and left the gripper alone **[tested]**. Do this on a copy of the dataset.

### GR00T N1.7

| Setting | Start value | Reason |
|---|---|---|
| `policy.base_model_path` | `nvidia/GR00T-N1.7-3B` | |
| `policy.embodiment_tag` | `new_embodiment` | The FR5 is not in its pretraining data. LeRobot silently gives it robot number 0 instead of NVIDIA's 10, so our `train` command adds the number **[corrected in phase 2]** |
| `policy.chunk_size`, `policy.n_action_steps` | 16 | NVIDIA's default. Use 32 or more with RTC (section 8). The limit is 40 |
| `policy.use_relative_actions` | `true` | NVIDIA's default for arms |
| `policy.use_bf16` | `true` | |
| `batch_size` | 16 to 32 | NVIDIA uses 32 for one GPU |
| Steps | 10,000 to 20,000 | NVIDIA's defaults |
| Learning rate | 1e-4 | NVIDIA's default |
| `dataset.image_transforms.enable` | `true` | Colour changes, against overfitting |

NVIDIA's repository includes a six-joint arm with a gripper (Seeed reBot) that has the same layout as ours: joints 0 to 5, then gripper.

## 5. Our dataset: what works and what must change

We wrote a small dataset with this project's real field definitions, using LeRobot 0.6.1, and then opened it with the other tools.

| Check | Result |
|---|---|
| Opens in LeRobot 0.7.1 | Yes, no conversion **[tested]** |
| Only state, action and two cameras are used for training | Yes. All `debug.*` fields are ignored **[tested]** |
| Quantile statistics for pi0.5 are present | Yes **[tested]** |
| Converts to v2.1 with NVIDIA's script | Yes, and every checked video frame matches its step **[tested]** |

Four points need action:

1. **Gripper direction.** Our data uses 0 = closed and 1 = open. pi0.5 was pretrained with 0 = open and 1 = closed **[source]**. LeRobot does not convert this. We should flip it inside the model's saved input and output steps, so the dataset and the robot code keep one convention. A test must prove that "close" still closes. GR00T needs no flip.
2. **Record video in H.264.** LeRobot records AV1 by default. NVIDIA's own loader does not guarantee AV1. H.264 works in every tool, so set it when the recorder is built.
3. **Never run NVIDIA's converter on the original dataset.** It renames the original folder, and its `--force-conversion` option deletes the local copy in order to download it again. For a dataset that exists only on our disk, that means losing it. Always convert a copy.
4. **Use statistics from our own data.** The pi0.5 base includes UR5e statistics, but its base joint reaches 218 degrees, which the FR5 cannot do. A joint that hardly moves also gives a very small range and unstable training, so the pipeline must check for this.

## 6. Lessons from the FR5 papers

### VILAS, the paper you sent ([arXiv 2605.02037](https://arxiv.org/abs/2605.02037))

This is the closest work to ours: an FR5 with a gripper, a hand-moved leader arm, two cameras and fine-tuned VLA models. One author works at Amazon, but the paper says the work is independent of Amazon. We found no other Amazon paper that uses an FR5.

| | VILAS | Our plan |
|---|---|---|
| GPU | H200 | A100 40 GB |
| Models | pi0, pi0.5, GR00T N1.6 | pi0.5, GR00T N1.7 |
| Data | 100 episodes of 1,200 frames | At least the same, more varied |
| State | 6 joints in radians and gripper | Same |
| Steps | 50,000. Batch size not stated | Set by passes over the data |
| Running the model | 20 Hz, whole chunk without looking again | Look again more often (section 8) |

Their results over 50 trials:

| Model | One object | Several objects | Time per prediction |
|---|---|---|---|
| pi0 | 70% | 22% | 73.8 ms |
| pi0.5 | **84%** | 36% | 82.8 ms |
| GR00T N1.6 | 82% | **58%** | 63.6 ms |

What we take from it:

- pi0.5 and GR00T are nearly equal on a simple task. GR00T was better with several objects. Training both is worthwhile.
- The pi models kept returning to the same place. The authors blame too little variety in object layout. **Varied positions matter more than extra repeats.**
- The gripper flickered or let go early. We should check the gripper signal in the data and add a small dead band when running the model. Our recorder already has one for analogue inputs.

### Others

- [arXiv 2606.00966](https://arxiv.org/abs/2606.00966): a pi0-type model on a low-cost FR5. Predicting the next chunk while the robot moves gave smoother and faster motion.
- [RobustVLA, arXiv 2510.00037](https://arxiv.org/abs/2510.00037): FR5 experiments. Errors in the actions hurt the most, so clean demonstrations matter.

## 7. How much data

NVIDIA's guidance **[source]**:

| Task | Episodes |
|---|---|
| One simple pick and place | About 100. At least 200 is more stable |
| Several steps or a complex scene | 500 or more |

- Change object positions, lighting and start pose on purpose, but only after one simple setup works.
- Keep the overhead camera fixed and the wrist camera rigid.
- Remove idle time at the start and end, failed attempts and blurred episodes.
- Hold out about 10% of the episodes of each task (`dataset.eval_split=0.1`). These are never trained on.
- When a model fails at something, record corrections for exactly that case and train again. NVIDIA recommends this over simply collecting more of the same.

## 8. Testing and running the models

**Order of tests:**

1. Overfit a few episodes. If the model cannot copy these, the setup is wrong.
2. Loss and predicted against recorded actions on the held-out episodes.
3. The model running as a dry run, with no motion.
4. The real robot at low speed. You run this step.

**Comparing the models:** the same data, the same object positions, at least 50 trials for each model, in mixed order. With 50 trials, a difference such as 84% against 82% proves nothing.

**Running:**

- LeRobot 0.7.1 measures the range of relative actions without the last 39 frames of every episode for GR00T, and without the last 49 for pi0.5, but trains on them. For GR00T this cut off movements that only happen at the end, by up to 22 degrees in our practice data. `prepare` now calculates these ranges from all frames, and the error is 0 **[tested, corrected in phase 3]**.
- The gripper output of pi0.5 is not limited to 0 to 1 **[tested]**. The program that runs the model must limit it.
- Model output must go through the existing safety controller, with the same speed, acceleration, joint and workspace limits and the same hold-to-run input. A model never sends commands to the FR5 directly.
- Both models predict a chunk of future steps. Real-time chunking (RTC) predicts the next chunk while the robot still moves, which avoids stopping between chunks. LeRobot supports it for both models.
- The model can run on a separate GPU computer over a wired network, as in VILAS.

## 9. Licences and access

| Item | Licence | You need to |
|---|---|---|
| LeRobot, openpi, Isaac-GR00T code | Apache 2.0 | Nothing |
| pi0.5 weights | Gemma terms | Follow the use restrictions, and pass them on if you share the model |
| PaliGemma tokenizer (`google/paligemma-3b-pt-224`) | Gemma terms, **gated** | Accept the terms on Hugging Face yourself |
| GR00T N1.7 weights | NVIDIA Open Model License, commercial use allowed | Include the licence and notice if you share the model |
| Cosmos-Reason2-2B (part of GR00T) | Same, **gated** | Request access on Hugging Face yourself, and write "Built on NVIDIA Cosmos" on published work |

Downloads: about 14.5 GB for pi0.5 and 6.9 GB for GR00T. From the two gated models only small tokenizer files are needed, not the weights **[corrected in phase 2]**. A training run needs up to 160 GB for its checkpoints **[estimate]**.

## 10. Proposed phases

| Phase | Content | Needs |
|---|---|---|
| 1 | This research | Your approval |
| 2 | Build the pipeline: settings for both models, dataset checks, held-out split, gripper flip, memory test, tests on this Mac with small fake data | Done and approved on 23 December 2026 |
| 3 | Set up the A100: install, measure memory and speed, train on a small practice dataset | Prepared as one command per model, see [step 4 of the guide](../training/README.md). **Waiting for access to the A100** and the two gated licences |
| 4 | Train both models on the real FR5 data and compare them offline | **Real recorded demonstrations** |
| 5 | Run the models through the safety controller: dry run first, then your real-robot tests | Data collection phases 4 and 5 |

**Phase 4 cannot start without real demonstrations.** The data collection pipeline is paused before its motion and recording phases, so it cannot record any yet. Training phases 2 and 3 can go ahead without it.

## 11. Still open

1. The A100 belongs to the university. Do we get the whole card, or a slice (MIG)? Is there a job queue and a time limit?
2. Its operating system, NVIDIA driver version, CPU cores, RAM and free disk.
3. Which computer will run the model next to the robot, and does it have a GPU?
4. Is GR00T N2 released before phase 4?
5. The real memory use and speed of both models on this card. Phase 3 measures this.

## Sources

Versions read: LeRobot 0.7.1 (`059f344`), openpi `215abfb`, Isaac-GR00T `83485ee`. Model revisions on 23 December 2026: `lerobot/pi05_base` `22c30e5b`, `nvidia/GR00T-N1.7-3B` `373d34e2`, `nvidia/Cosmos-Reason2-2B` `9ce19a19`. The pipeline should pin these.

- [LeRobot](https://github.com/huggingface/lerobot): `docs/source/pi05.mdx`, `groot.mdx`, `hardware_guide.mdx`, `peft_training.mdx`, `rtc.mdx`, `remote_inference.mdx`
- [openpi](https://github.com/Physical-Intelligence/openpi): `README.md`, `docs/norm_stats.md`, `examples/ur5`
- [Isaac-GR00T](https://github.com/NVIDIA/Isaac-GR00T): `README.md`, `FAQ.md`, `getting_started/`, `examples/rebot-arm-dm`, `examples/LIBERO`
- [GR00T 2 project page](https://research.nvidia.com/labs/gear/gr00t-2/) and [the open question about its release](https://github.com/NVIDIA/Isaac-GR00T/issues/844)
- [NVIDIA Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/), [Gemma terms](https://ai.google.dev/gemma/terms)
