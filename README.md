# fair5

**Teach a robot arm by showing it.** You move a small arm (UR3) by hand, a larger arm (FAIRINO FR5) copies you, and every demonstration is recorded. An AI model learns from the recordings and then does the task by itself.

![Simulation: the FR5 (white) copies the UR3 (grey) and puts a red cube in a blue bowl](docs/simulation.gif)

*3D simulation. The white FR5 copies the grey UR3. On the right is what the two cameras see.*

> [!WARNING]
> **Only simulated robots have been used so far.** Moving a real FR5 is locked in the program until its first connection has been tested and approved. Do not remove this lock to "just try it". This software does not replace the emergency stop.

## How it works

```mermaid
flowchart LR
    A["1. Show<br/>Move the UR3 by hand,<br/>the FR5 copies it"] --> B["2. Record<br/>Joint angles and<br/>camera pictures"]
    B --> C["3. Train<br/>pi0.5 or GR00T<br/>on a GPU computer"]
    C --> D["4. Run<br/>The model moves<br/>the FR5"]
```

The task can be anything that one arm with a gripper can do. You describe it in a sentence, such as "Put the red cube in the blue bowl."

## Try it now, without a robot

You need a Mac or Linux computer, [git](https://git-scm.com/downloads) and [uv](https://docs.astral.sh/uv/getting-started/installation/), which also installs the right Python. The program does not run on Windows.

```bash
git clone https://github.com/achira-hub/fair5.git
```

```bash
cd fair5
```

```bash
uv sync --extra dataset
```

```bash
uv run vla-fr5 web --mock
```

A page opens in your browser, with two made-up arms. Nothing real is connected, so you cannot break anything.

![The practice page, with both arms drawn in 3D and sliders to move them](docs/practice_page.png)

**First thing to try:** choose **Robot state** on the left and press **Start**. Then drag the sliders at the bottom, and watch the arms move. After that, go through the tests from top to bottom. **Ctrl+C** in the terminal ends the page.

## Where do I go next?

| I want to... | Read |
|---|---|
| Follow the whole path, from the first cable to a robot that works by itself | [Step-by-step guide](docs/GUIDE.md) |
| Connect the real robots | [First connection](docs/FIRST_CONNECTION.md), then [First motion](docs/FIRST_MOTION.md) |
| Record demonstrations | [Guide, step 3](docs/GUIDE.md#step-3-record-and-check) |
| Train a model on a GPU | [Guide, step 4](docs/GUIDE.md#step-4-train), details in [training](training/README.md) |
| Let a trained model move the arm | [Guide, step 6](docs/GUIDE.md#step-6-connect-the-model-to-the-robot) |
| Add a gripper, pedal or camera | [Write a small driver](docs/REFERENCE.md#your-own-gripper-camera-pedal-arm-or-model) |
| Look up a command or setting | [Reference](docs/REFERENCE.md) |
| Understand or change the code | [How it is built](docs/REFERENCE.md#how-it-is-built), [testing with simulators](docs/SIMULATION.md) |

**Lost?** This shows what is ready, what is missing, and what to do next. It touches no robot:

```bash
uv run vla-fr5 status
```

## What works, and what is still open

| Part | State |
|---|---|
| Copying the UR3, with all safety stops | Works on the simulated controllers of both makers |
| Recording, checking and repeating demonstrations | Works in simulation |
| Training pi0.5 and GR00T | Works with tiny test models. **Open:** the self-test on a real 40 GB GPU (A100) |
| A model that moves the FR5 | Works in simulation, with tiny untrained models |
| Real UR3 and FR5 | **Open:** the [first connection](docs/FIRST_CONNECTION.md), which only reads. Real motion stays locked until then |
| Pedal | **Open:** choose one with a cable, then write its driver |
| Gripper | **Open:** the driver, once the model is known |
| Cameras | USB cameras are supported. **Open:** a test with real ones |

## What you need for the real setup

- A UR3 and a FAIRINO FR5 with firmware 3.7.6 to 3.9.4
- A Linux PC beside the arms, connected to both by cable
- One or more USB cameras that deliver 30 pictures a second
- A gripper on the FR5
- **A foot pedal with a cable.** The FR5 moves only while it is held. Never use one by radio: if it dies while pressed, the FR5 goes on
- For training, a GPU with 40 GB of memory

## Five safety rules

1. **Keep a hand on the emergency stop** whenever the FR5 can move, and keep everybody out of its reach.
2. **Set the FR5's own limits first:** speed, joint range and collision detection, on its pendant.
3. **Hold the UR3 when it becomes loose.** It can sink.
4. **Release the pedal to stop.** The red button on the page is not an emergency stop.
5. **Do the tests in the order of the page.** The program refuses to move the FR5 before they are passed.

By default everything is a dry run. The FR5 is then only read, never moved. All rules, and what the software *cannot* protect against, are in [How it keeps the FR5 safe](docs/REFERENCE.md#how-it-keeps-the-fr5-safe).

## What is in this repository

| Folder | Content |
|---|---|
| [`src/vla_fr5/`](src/vla_fr5) | The program for the robot computer |
| [`training/`](training) | Training on the GPU computer. It works without the rest |
| [`config/default.yaml`](config/default.yaml) | Every setting, explained |
| [`docs/`](docs) | Guides, research and safety reviews |
| [`sim/`](sim) | The makers' simulated robot controllers |
| [`tests/`](tests) | Automatic tests |

## Working on the code

```bash
uv run pytest
```

```bash
uv run ruff check src tests
```

- The tests take several minutes and need no robot. If one says that the computer could not keep up, close other programs and run it again.
- Work on a branch of your own, and open a pull request.
- Your own settings belong in `config/local.yaml`. Git ignores this file, and also recordings, results and calibrations.
- **A change of anything that can move the FR5 needs a second person** who reads it, and a run on the [simulated controllers](docs/SIMULATION.md).
