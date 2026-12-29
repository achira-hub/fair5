# First connection to the real robots (Phase 3)

In this phase the program sends no motion command to the FR5. You move both arms by hand.

> **The UR3 can sink.** In the test **Rehearsal without motion**, the program makes the UR3 loose, and the page says so before. Hold the arm before you press the button, **and keep holding it until you feel that it is stiff again**, whatever the page says. If the program cannot confirm that, it says so. In **Joint by joint** and **Calibration** the program only reads. There you make the UR3 loose yourself, with the freedrive button on the back of its pendant. Hold the arm then too.

You do everything on a page in the browser. It tells you what to do, step by step, and remembers what is done.

## Practise first, without robots

```bash
uv sync --extra dataset --extra robots
```

```bash
uv run vla-fr5 web --mock
```

The page opens in your browser. At the bottom are two made-up arms with sliders, a pedal, emergency stops and cables. Do every test once with them. Then nothing will surprise you beside the real robots. Ctrl+C in the terminal ends the page.

## Before you start with the robots

Read these from the pendants:

- FR5 firmware version. It must be 3.7.6 to 3.9.4. The program was tested with 3.7.8 and 3.8.3. If yours is outside this range, do not update anything yet: decide together with whoever maintains this program. Write down **every** version that the pendant shows, not only this one. The test **Connections** prints what the program reads. The two must agree, and only the real FR5 can show whether they do.
- The weight and centre of gravity of anything mounted on the UR3 flange. If nothing is mounted, the weight is 0. The program does not make the UR3 loose before you have entered it.

**Safety checklist**

- [ ] Both emergency stops work and are within reach. Test them.
- [ ] Nobody stands within reach of either arm.
- [ ] On the FR5 pendant: joint limits, speed limit and collision detection are set, and tool 0 and workpiece 0 are selected.
- [ ] The payload is set correctly on **both** robots. With a wrong payload, an arm can sink or drift by itself as soon as hand-guiding is switched on. **The rehearsal gives the UR3 the weight from the settings of this program**, in place of the one on its pendant. The test **Connections** fails if the two differ by more than 0.1 kg.
- [ ] Hold the arm before you switch on hand-guiding, and let go only when you feel that it is stiff.
- [ ] No program that you need is running on the UR3. The rehearsal ends it.
- [ ] No other program is connected to the FR5. It serves only one.
- [ ] The automatic sleep of this computer is switched off.

## 1. Connect the cables

Both robots must be reachable by cable from this PC. The FR5 leaves the factory as `192.168.58.2`, so the PC needs an address such as `192.168.58.100` on that cable.

Switch both robots on. On the UR3 pendant, confirm the safety configuration and release the brakes.

**On Linux, your user must be allowed to use cameras and serial devices** (many pedals and grippers). Do this once, then log out and in again:

```bash
sudo usermod -aG video,dialout $USER
```

## 2. Get the FR5 software

Use your own firmware version in place of `3.8.3`:

```bash
sim/fetch.sh 3.8.3
```

## 3. Enter your settings

```bash
uv run vla-fr5 web
```

Open **Settings** on the page. Enter the addresses of both robots, the folder of the FR5 software, and the weight on the UR3 flange. Press **Save the settings**. **The weight on the UR3 flange must be right**, also when it is 0: with a wrong one, the arm sinks or rises as soon as it is loose. The settings are kept in `config/local.yaml`. The file before it is kept as `config/local.before.yaml`.

You need the fields under **Protect the table** only before the first motion.

## 4. Do the tests, from top to bottom

The page always names the next one. Each test says what it needs, and ends with a clear result.

| Test | What you do | It finds |
|---|---|---|
| Connections | Press the pedal and the gripper input while it measures | A wrong address, cable or version, and data that comes too slowly |
| This computer | Wait 20 seconds | A computer that is too slow to steer the FR5 |
| Robot state | Compare the numbers with both pendants | Swapped or wrong angles |
| Joint by joint | Turn each joint by hand | Joints in the wrong order |
| Calibration | Bring both arms into the same pose, three times (four if the bases look in different directions), as the pictures show. [See below](#the-calibration-step-by-step) | The sign and offset of every joint. The third pose checks the first two |
| Cameras | Cover one camera after the other | Swapped cameras, and later a camera that was moved |
| Stops and cables | Press both emergency stops, and pull out each cable. Another kind of stop, such as a protective stop or a door, does not count as the emergency stop. Pull out the pedal's cable **while you press the pedal, and keep your foot on it until the plug is out**: only that shows the dangerous case | A stop or a lost cable that the program does not notice |
| Rehearsal without motion | Hold the UR3 and steer as you will later. Move all six joints | Everything that goes wrong only while moving. The FR5 gets no command. A faint arm shows where it would be. It starts only after the tests before it were passed, also as `vla-fr5 teleop` in a terminal, because an arm with a wrong weight sinks |

- **Only a pedal with a cable.** When a pedal by radio dies while you press it, this computer goes on seeing "pressed". The program cannot notice that.
- **Keep the tab open in which you pressed the last button.** If you close it, the test stops, even if the page is open in another tab. If you press a button of the test in another tab, from then on that one counts.
- **No pedal yet?** In the rehearsal, the page shows a button to hold instead. This button can never move the real FR5. "Stops and cables" needs the real pedal.
- **No cameras or gripper yet?** Leave them for later. The page shows them as stand-ins, and never as tested.
- **Nothing happened when you pressed a stop or pulled a cable?** Press **I did it, and nothing happened here**. The test then fails, and that is right: a stop that the program does not notice is dangerous.
- **"Not complete"** means that a part was left out. The result names it.
- **Something failed?** The result says what to look at. Correct it and press **Do it again**.
- **A small clock beside a test** means that a setting has changed since then, so the test must be done again.

### The calibration, step by step

![The page shows the UR3, the pose it should take, and an arrow at the next joint](calibration.png)

There are three poses, or four if the bases look in different directions, and each has three stages. The program only reads, so nothing moves by itself.

1. **UR3.** The pale arm shows how it should stand. The ring is around the axis of the joint to turn next, and the arrow shows which way its far end goes and how far. Hold the freedrive button and move the arm. The page goes on by itself when the arm is close enough and stands still.
2. **FR5.** The same, with its pendant at low speed or its drag button. Look at the arm while it moves, not at the page.
3. **Compare.** Release the freedrive button of the UR3 and the drag button of the FR5. Let go of an arm only when you feel that it stands by itself. Then stand behind each base, and compare the **real arms**. The picture shows the UR3 as it stands, and pale, how the FR5 should look. It never shows how the FR5 really stands, because only you can see that. If they look different, press **No, they look different** and turn the FR5 until they look the same. Trust your eyes, not the picture: a joint may turn the other way than the picture expects, and that is what this test has to find out.

- **In pose 3, the FR5 has no arrow and no numbers.** This pose checks the other two. With help from the page, it would always fit, even if the calibration were wrong.
- **What this cannot find.** If you make the same mistake in every pose, all poses fit together, and a wrong calibration is saved. For example, somebody compares joint 1 from the front in place of from behind, every time. So compare from behind each base, and change places with the second person for the last pose. Whether each joint really turns the right way shows only when it moves by itself: in the rehearsal on the screen, and in [step 6 of the first motion](FIRST_MOTION.md#6-follow-the-ur3).
- **Room for the next poses.** If a joint is too close to its limit in pose 1, the page says so. Turn it on both arms, and compare again.
- **Is something in the way?** Choose another pose and press the button. The arms only have to look the same. Every joint must be at least 15 degrees away from the poses before, and the page tells you if one is not. In pose 3 it also refuses angles near 0, 45, 90 and so on, because a joint that turns the wrong way can look right there.
- **The two bases look in different directions?** Tick that before you start. It changes only joint 1. In every other joint, an odd angle is a mistake of the eye, and the program then asks you to compare again. There is then a **fourth pose, in which only joint 1 turns**. It is another check by eye. Without it, joint 1 could turn the wrong way and still look right in pose 3.
- **Look at the room first.** The page does not know your table, cables or tool. The poses keep both arms away from an empty table, and no more than that.

For most joints, sign +1 and offset 0 are expected in the calibration. For any other result, the program asks you to look at that joint again. It saves only after the last pose has confirmed the first two. If that fails, the calibration from before stays.

**You exchanged something later?** A robot, gripper, tool, pedal or cable, or you moved a base? Enter it on the **Settings** page under **You have exchanged something**. Every test is then open again. The program notices another robot model, firmware or computer by itself, but not another robot of the same kind.

## If the UR3 goes into a protective stop

This is intended when the program dies or loses the connection during hand-guiding. Wait 5 seconds, make sure the area is safe, and unlock it on the pendant.

## What to send back

- The file `config/hardware_tests.jsonl`. It holds every result
- Anything that surprised you

Phase 4, the first motion of the FR5, starts only after you approve it. Its steps are in [FIRST_MOTION.md](FIRST_MOTION.md).
