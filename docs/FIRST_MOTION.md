# First motion of the real FR5 (Phase 4)

**The program still refuses to move the real FR5.** The lock is removed only after Phase 4 is approved. Until then you can read this guide, practise it, and prepare what must be ready:

```bash
uv run vla-fr5 web --mock
```

The FR5 first moves only joint 6, at 5 degrees per second. Then you try every way to stop it. Only after that do the other joints move, then all six, and at the end at 10 degrees per second. The program keeps this order itself. If a step does not go as described, stop there and do not go on to the next one.

## The program checks these for you

It refuses to move the real FR5, on the page and in every command, until all of this is true:

- Phase 4 is approved.
- The UR3 and the pedal are real, and the calibration is saved.
- You have entered the weight on the UR3, the length of the tool on the FR5 (or that nothing is mounted), and the lowest allowed height of its tip.
- Every earlier test was passed **with the settings in use now**, for the joints that will move, and at the speed that they will have. This includes every way to stop.
- You did not press **Stop the test** in one of them while an arm was moving. If you did, that test has to be passed once more. Stopping is always right, but it is no result.
- The pedal, the unplugged pedal and both emergency stops were tested **today**.
- The robots and this computer are still the same. If the model or the firmware has changed, every test is open again. The program asks the robots for both each time it connects. **It cannot notice another robot of the same model and firmware**: enter that on the **Settings** page yourself.
- You have ticked the whole checklist, or typed the word that the command asks for.

## What must be ready

- [ ] All steps of [FIRST_CONNECTION.md](FIRST_CONNECTION.md) are done.
- [ ] **A real hold-to-run pedal or button with a cable, and its driver in `config/local.yaml`.** Never one by radio: if it dies while you press it, the FR5 goes on. The program has no driver for one yet, because the model is not known. See [Your own gripper, camera, pedal or arm](REFERENCE.md#your-own-gripper-camera-pedal-arm-or-model).
- [ ] The weight of the tool on the FR5 flange is set on the FR5 pendant.
- [ ] On the FR5 pendant: joint limits, speed limit and collision detection are on. The FR5 does not reject dangerous commands by itself, so these limits are your second line of defence.
- [ ] **What no software can replace.** This program runs on an ordinary computer. Neither the pedal nor any stop in it is a safety function in the sense of ISO 10218, ISO 13849 or IEC 60204-1. Before the FR5 moves, somebody who is responsible for machine safety at your place, for example the safety officer of the laboratory, must have looked at these with you:
  - **A fence, or a light curtain that stops the FR5** when somebody comes in. A line on the floor keeps nobody out. It is not enough by itself.
  - **An enabling switch and an emergency stop.** They do different things, and both are wired **directly to the FR5's controller**, so that they work without this computer. The pedal of this program is neither of them.
  - Both emergency stops, tested. It is decided, and written down, whether one of them has to stop both arms.
  - After every stop, the FR5 stays still until a person starts it again on purpose.
  - **The stopping distance, before the first movement.** Take it from FAIRINO's data for your firmware, for the reach, the load and the speed that you will have. Nobody may be closer than its reach plus this distance. If you cannot find it, ask FAIRINO. Step 7 measures later how far a joint goes on at your speed. That is a comparison, and no proof of safety: it leaves out the time of the pedal, and shows the way of the flange and not that of the tool.
  - What the gripper does without power, without air and without its cable. Can something heavy fall, or can it close by itself?
- [ ] Two people. One holds the UR3 and the pedal. The other holds the FR5's emergency stop, watches only the FR5, and presses at the first surprise.

## Before every run

- [ ] The emergency stop is in the second person's hand. It was tested today.
- [ ] Nobody is within reach of the FR5, and nobody can walk in.
- [ ] The table is empty. Every joint of the FR5 can turn 20 degrees both ways without touching the table, its cables or itself.
- [ ] No other program is connected to the FR5.
- [ ] The automatic sleep of this computer is switched off.
- [ ] You hold the UR3 before a test starts in which the FR5 copies it. It switches to hand-guiding at once, on all six joints.

**Expect this:** if the arms differ when you press the pedal, the FR5 moves by itself to close that difference. This can be up to 3 degrees per joint.

> The red button **Stop the test** on the page slows the FR5 down and ends the test. **It is not an emergency stop.** It needs the computer, the browser and the network. In danger, press the emergency stop.

## 1. Protect the table

On the page, open **Settings**. Under **Protect the table**, enter how far the tip of your tool is from the FR5 flange, and the lowest height that it may reach. The FR5 then stops before its tool reaches the table. If nothing is mounted on the flange, tick **Nothing at all is mounted**. The program does not accept an empty length without it. All three numbers are in millimetres. Each is 0 or at least 1, the third is at least 10, and the whole tool is at most 500 mm long: other numbers are typing mistakes or another unit.

The three numbers of the tool say where its tip is, seen from the middle of the flange. **The third one is the way straight out of the flange.** The first two are the way to the side. For a tool that points straight out, they are 0. For a bent tool, never enter the length of the tool itself in one of them.

To find the lowest height:

1. With the FR5 pendant, turn the **flange** until it looks **straight down**.
2. Lower it until the tip of the tool is about 20 mm above the table.
3. Read the height of the flange above the base on the pendant.
4. Subtract the **third number** of the tool, and only that one. This is the number to enter. It can be negative if the table is lower than the base.
5. **Check it with a ruler.** The checklist of the first movement says how high the tip is now, and how much lower the program lets it go. Compare both with the real table. Then tilt the tool to the side with the pendant, and start the test once more: the height of the tip must be right there too. A wrong first or second number shows only then.

This looks only at the tip, not at the elbow or the gripper's body. If the tip is measured more than 5 mm outside, although the commands were inside, the FR5 is stopped too.

**Another tool later?** Enter its length here. Every test with motion must then be repeated, because a heavier or longer tool needs a longer way to stop.

Do the test **Rehearsal without motion** again if the page asks for it, because the settings have changed. Then start the page so that it may move the FR5:

```bash
uv run vla-fr5 web --enable-motion
```

The bar at the top turns yellow.

## 2. Test the stops, every day

Do the test **Stops and cables**. On later days, choose **For today: pedal and emergency stops** in it. This includes pulling out the pedal's plug. If you press a stop and the program does not notice it, press **I did it, and nothing happened here**. The test then fails, and the FR5 stays locked.

## 3. Joint 6 by itself

**Have a ruler ready.** The checklist says how high the tip of the tool must be above the base of the FR5 now. Measure it. If it is wrong, the length of the tool in the settings is wrong, and the program would protect the wrong point from the table. Do not go on then.

Do **One joint by itself** with J6, 10 degrees, at 5 degrees per second. Nobody has to steer: the program turns one joint a little and back, while you hold the pedal.

**Right:** only joint 6 turns, smoothly and without noise, and the FR5 stands still as soon as you release the pedal. The page then shows the command and the measured angle as two curves. They should lie close together.

## 4. Every way to stop, while it moves

Do the test **Every way to stop, while it moves**. The FR5 copies only joint 6 of the UR3, and you stop it in five ways. The page tells you when the joint is fast enough, because a stop from a slow movement says nothing about a fast one. It tells you each way to stop, and judges it:

| You do this | Right |
|---|---|
| Release the pedal | Slows down at once |
| Nothing. The program ends while it moves | Slows down, and the UR3 becomes stiff |
| Press the FR5's emergency stop | Stops at once, and does not start again by itself. The page counts it by itself only if the FR5 says that it was the emergency stop. Otherwise it asks what you did |
| Pull the UR3's network cable. Hold the UR3 | The FR5 slows down and stays stopped. The UR3 goes into a protective stop |
| Pull the FR5's network cable | The FR5 stands still, because no commands arrive. The simulated controllers needed about 24 ms. **Nobody knows yet how long the real one needs, and how hard it brakes** |

After each of the last three, the page waits until you have cleared the stop on that robot's pendant. After its emergency stop, the FR5 must also be **enabled** again there. The page says so. **When the FR5's cable is plugged in again, the FR5 must not move at all.** Watch it closely, and keep the emergency stop in your hand. On the simulated controller it stood still.

The simulators cannot press the emergency stop, so this is its first test with this program while the FR5 moves.

**The program does not move any other joint before this test is passed, and no joint more than twice as fast as you have stopped it here.** Try these two yourself as well, with **Follow the UR3** and only J6 (step 6), while joint 6 is turning slowly:

- Press **Stop the test** with the pedal held.
- Close the tab in which you pressed the buttons, with the pedal held. The FR5 slows down after about 2 seconds, also if the page is still open in another tab.

## 5. The other joints by themselves

Do **One joint by itself** with J5, J4, J3, J2 and J1. Joints 3, 2 and 1 swing the whole arm. At 5 degrees per second and full reach, the hand moves about 80 mm per second. Check the space around the FR5 again before each of them.

## 6. Follow the UR3

Line up joint 6 of both arms. Do **Follow the UR3** with only J6. Turn joint 6 of the UR3 slowly, about 10 degrees one way and back.

**Right:** the FR5 turns the **same way** as the UR3. If it turns the other way, release at once: the calibration is wrong.

| Line in the result | Expect | Stop and ask if |
|---|---|---|
| Speed | At most the speed you set | It is higher |
| Other joints | Close to 0 | More than 0.1 deg |
| Delay | About 40 ms on the simulated controllers. The real FR5 may differ | More than 100 ms |
| Precision | Close to 0 | More than 0.5 deg |
| Late cycles | 0 | More than a few |
| Commands waiting in the FR5 | 0 or 1 | 3 or more |

The limits in the last column are cautious guesses, because nobody has measured your FR5 yet.

Repeat it with J5, J4, J3, J2 and J1. Line up only the joint that you are about to test. **This is the only place where a joint that was calibrated the wrong way round is sure to show,** so the program does not start **All joints** before each one has followed by itself. Then line up all six and choose **All joints**. Move every joint of the UR3 slowly, first a little, then further. Release and press again a few times. If the UR3 gets more than 15 degrees ahead, the FR5 stops, and you line the arms up again.

## 7. Stopping distance and repeatability

Do both at **5 degrees per second**, which the page suggests. A test at 10 comes only in step 8. The program does not start **Repeatability** faster than you have passed **Follow the UR3**.

- **Stopping distance** measures how far the FR5 still turns after you release the pedal. Do it with J6 and with J1. Both are needed. J1 swings the whole arm, so its result is the one that counts. Release the pedal while the arm turns evenly: a stop counts only if the joint moved at 90% of the speed limit or more. The page says so if you were too late. The way of the tool is longer than the way of the flange that the page shows. Keep people out of reach of the FR5 all the same.
- **Repeatability** goes to the same two poses many times, and shows how far apart the arrivals are.

## 8. Normal speed

Only if everything so far was right, repeat these at the normal limit of 10 degrees per second, in this order. Recording and repeating recordings need this:

1. **One joint by itself**, with every joint
2. **Every way to stop, while it moves**
3. **Follow the UR3**, with **All joints**
4. **Stopping distance**, with J6 and with J1

Leave the limit there for the first days. To raise it later, change `motion.max_speed_deg_s` in `config/local.yaml`. Every joint must then pass these tests again, because the FR5 needs longer to stop. The first movement of a joint in a test is at 5 at most. After that, a test may be at most **twice** as fast as the one that was passed before: 10, then 20, then 40. This also holds for **Every way to stop**, which has to be passed at the speed that you will use.

The program never asks for more than 250 mm per second at the tool, whatever the joints do together. It is `motion.max_tool_speed_mm_s`. Leave it there. **This does not make it safe to stand within reach.** The number is known as the limit for moving a robot by hand with its pendant. Here it is kept by an ordinary computer, and a heavy arm can injure at this speed too.

## What to send back

- The file `config/hardware_tests.jsonl`. It holds every result
- What you saw in each of the stops of step 4
- Anything that shook, made a noise or surprised you
