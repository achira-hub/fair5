"""The text of the comprehensive overview."""

from figures import architecture, curves_svg, delay, pictures, wiring

TITLE = "Teaching an FR5 by demonstration: comprehensive overview"

BODY = f"""
<h1>Teaching an FR5 robot arm by demonstration</h1>
<p class="under">Comprehensive overview: software architecture, simulation results, and what we need for the real robots</p>
<p class="date">27 December 2026. Code: <a href="https://github.com/achira-hub/fair5">github.com/achira-hub/fair5</a>. A two-page version exists as well.</p>

<div class="box">
<p><b>Goal.</b> A person moves a UR3 by hand, and a FAIRINO FR5 copies it. Every demonstration is recorded. A vision-language-action (VLA) model learns from the recordings, and then does the task with the FR5 by itself.</p>
<p><b>State.</b> The software for the whole path is written and tested in simulation. <b>It has not been connected to a real robot yet.</b> The program refuses to move the real FR5 until the first stage, which only reads the robots, is done and the first motion is approved.</p>
<p><b>Next.</b> We need the information and parts in <a href="#need">section 5</a>. Both teams can prepare them at the same time.</p>
</div>

<table>
<thead><tr><th style="width:33%">Part</th><th>Works in simulation</th><th style="width:33%">Still open</th></tr></thead>
<tr><td>FR5 copies the UR3</td><td>Yes: in 3D physics, and on the simulated controllers of both makers</td><td>Real robots</td></tr>
<tr><td>Recording, checking, replaying</td><td>Yes, with stand-in cameras</td><td>Real cameras</td></tr>
<tr><td>Training pi0.5 and GR00T N1.7</td><td>The whole pipeline, with small untrained versions of both models</td><td>The full models on a GPU with 40 GB</td></tr>
<tr><td>A model moves the FR5</td><td>Yes, with a stand-in model and with the small versions</td><td>A trained model, and its success rate</td></tr>
<tr><td>Pedal and gripper</td><td>The interfaces, with stand-ins</td><td>Which models, then one small driver each</td></tr>
</table>

<h2>1. The idea</h2>
<div class="path">
<div><b>1. Show</b>Move the UR3 by hand. The FR5 copies it while a pedal is held.</div>
<div><b>2. Record</b>Joint angles, commands and two camera pictures, 30 times a second.</div>
<div><b>3. Train</b>Fine-tune pi0.5 and GR00T N1.7 on the same recordings.</div>
<div><b>4. Run</b>The model takes the place of the UR3. The pedal and all limits stay.</div>
</div>
<p><b>Why a UR3 can lead an FR5.</b> Both arms have six joints, with the axes in the same order and directions. So we copy joint angles, not the position of the hand. This needs no inverse kinematics and has no trouble near singularities. The FR5 is larger: upper arm and forearm measure 820 mm together, against 457 mm on the UR3. The same joint movement therefore moves its hand almost twice as far.</p>
<p>The task is not fixed. It can be anything that one arm with a gripper can do, described in one sentence, such as "Put the red cube in the blue bowl."</p>

<h3>In this document</h3>
<ul class="contents">
<li><a href="#s2">2. Software architecture</a></li>
<li><a href="#s3">3. Simulation results</a></li>
<li><a href="#s4">4. Hardware interfaces</a></li>
<li><a href="#need">5. What we need from the hardware team</a></li>
<li><a href="#s6">6. Working in parallel, and the stages of integration</a></li>
</ul>

<h2 id="s2" class="new" style="margin-top:0">2. Software architecture</h2>
<h3 style="margin-top:0">2.1 Where everything runs</h3>
<figure>{architecture()}
<figcaption><b>Figure 1.</b> Left: the hardware. Middle: the robot computer with its two processes. Right: the GPU computer. Blue is the UR3 and every command, orange is what the FR5 reports.</figcaption></figure>
<ul>
<li><b>Two processes on the robot computer.</b> The control process does nothing but steer the FR5. Everything slower runs in the main process. They share only the latest state and never wait for each other.</li>
<li><b>One control loop for everything.</b> The same loop, unchanged, runs with stand-ins, in 3D physics, on the simulated controllers, and later on the real robots. A recording or a model only takes the place of the UR3.</li>
<li><b>Every device sits behind a small interface.</b> Each has a stand-in, so everything runs without hardware. A new gripper, pedal or camera needs one small class, and no change elsewhere.</li>
</ul>

<h3>2.2 One control cycle, 8 ms</h3>
<table>
<thead><tr><th style="width:12%">Step</th><th>What it does</th><th style="width:36%">Values at the start</th></tr></thead>
<tr><td>Read</td><td>Takes the newest UR3 angles, FR5 status and pedal state. Data that is too old counts as lost</td><td>UR3 50 ms, FR5 100 ms, pedal 100 ms</td></tr>
<tr><td>Map</td><td><i>q</i><sub>FR5</sub> = <i>s</i> · <i>q</i><sub>UR3</sub> + <i>o</i> for each joint. The calibration measures sign <i>s</i> and offset <i>o</i>. Angles are never wrapped</td><td>Expected: <i>s</i> = +1, <i>o</i> = 0</td></tr>
<tr><td>Smooth</td><td>A first-order low-pass filter takes out the trembling of the hand</td><td>5 Hz</td></tr>
<tr><td>Limit</td><td>Limits speed and acceleration of every joint, and the speed of the tool. FAIRINO does not open these settings of <code>ServoJ</code>, so ours are the only ones</td><td>10°/s (first movements 5°/s), 50°/s², tool 250 mm/s</td></tr>
<tr><td>Check</td><td>Separate code checks the result again: joint range, workspace, lowest tool height, and whether the arm could still brake inside all of them</td><td>5° away from the FR5's own joint limits</td></tr>
<tr><td>Send</td><td>One <code>ServoJ</code> command. No position is ever sent twice</td><td>Every 8 ms</td></tr>
</table>

<h3>2.3 What is recorded</h3>
<p>One step every 1/30 s, in the LeRobot v3.0 format. The first camera sets the pace.</p>
<table>
<thead><tr><th style="width:30%">Field</th><th>Content</th></tr></thead>
<tr><td><code>observation.state</code></td><td>7 values: six <b>measured</b> FR5 joints in radians, and the gripper opening (0 closed, 1 open)</td></tr>
<tr><td><code>action</code></td><td>7 values: six <b>commanded</b> FR5 joints in radians, and the gripper command</td></tr>
<tr><td><code>observation.images.*</code></td><td>One video for each camera, here <code>overhead</code> and <code>wrist</code>, 640 × 480, H.264</td></tr>
<tr><td><code>task</code></td><td>The instruction in words</td></tr>
<tr><td><code>debug.*</code></td><td>True times, the age of every reading, and the UR3 angles. Training ignores these</td></tr>
</table>
<p>State and action are never the same reading. In simulation the state follows the action by 42 to 44 ms, which is mainly the delay of the FR5 itself. Episodes with a fault, a missing step or a silent camera are not saved. After every session, a separate check names the episodes to leave out.</p>

<h3>2.4 Learning, and running the model</h3>
<table>
<thead><tr><th style="width:32%"></th><th>pi0.5</th><th>GR00T N1.7</th></tr></thead>
<tr><td>What is trained on 40 GB</td><td>The full model if it fits, otherwise with a frozen vision encoder</td><td>The action head, as NVIDIA suggests</td></tr>
<tr><td>Predicts at once</td><td>50 steps (1.67 s)</td><td>16 steps (0.53 s)</td></tr>
<tr><td>A prediction may take at most, network included</td><td>0.75 s</td><td>0.19 s</td></tr>
</table>
<p>Both models are trained with LeRobot 0.7.1 on the same episodes, with 32 samples in each update and 8 passes over the data. The last 10% of each task are never trained on. Errors on recorded data show whether a model has learned anything, but not which checkpoint works best [1, 2]. So trials on the robot decide.</p>
<p><b>At run time</b>, the robot computer sends pictures and joint angles to the GPU computer and gets the next steps back. The next prediction is made while the arm still moves, so the arm does not stop in between. The steps go through the same control process as the UR3 did. The model has no way to send anything to the FR5 directly.</p>

<h3>2.5 Safety in the software</h3>
<table>
<thead><tr><th style="width:20%">When</th><th>What the program does</th></tr></thead>
<tr><td>Before any motion</td><td>All earlier tests must have been passed with the settings in use now, and the stops tested on the same day. The FR5 must be enabled, at rest and free of faults, and every joint within 3° of the UR3. A stuck pedal starts nothing</td></tr>
<tr><td>While it moves</td><td>Only while the pedal is held. Every command is limited, then checked again</td></tr>
<tr><td>Slows down and holds</td><td>Pedal released or unplugged, UR3 data lost, UR3 more than 15° ahead, a model that wants to go more than 8° away, tool at the edge of the workspace, too many late cycles, or the rest of our program hangs for 1 s</td></tr>
<tr><td>Stops at once</td><td>FR5 fault, collision or lost data, more than 5° off its command, or commands piling up inside the FR5</td></tr>
</table>
<div class="stop"><p><b>None of this is a certified safety function.</b> It runs on an ordinary computer. It cannot replace an emergency stop, an enabling switch wired to the FR5's controller, or a fence. See <a href="#safety">section 5.3</a>.</p></div>

<h2 id="s3">3. Simulation results</h2>
<h3 style="margin-top:0">3.1 Three layers of tests</h3>
<table>
<thead><tr><th style="width:24%">Layer</th><th>What is real in it</th><th>What it shows</th><th style="width:21%">Size</th></tr></thead>
<tr><td>Stand-ins</td><td>Our program only</td><td>Every rule, one by one</td><td>1,262 tests, and 111 for training</td></tr>
<tr><td>3D physics (MuJoCo)</td><td>Shapes, masses and contacts of both arms, from the makers' models</td><td>Motion, contact, pick and place</td><td>Part of the above</td></tr>
<tr><td>Makers' controllers</td><td>The controller software of Universal Robots and FAIRINO, their SDKs, and a network</td><td>Drivers, timing, faults</td><td>48 tests on each of two FR5 firmware versions</td></tr>
</table>
<p>All of them pass. The 3D model of the FR5 agrees with FAIRINO's own kinematics within 0.2 mm in 50 poses.</p>

<h3>3.2 Pick and place in 3D physics</h3>
<figure>{pictures()}
<figcaption><b>Figure 2.</b> A simulated hand guides the UR3 (grey, right). The FR5 (white) copies it and puts the cube in the bowl. Below each picture: what the overhead and the wrist camera see.</figcaption></figure>
<figure>{curves_svg()}
<figcaption><b>Figure 3.</b> The joint that moves most. Over the whole demonstration, the FR5 follows the hand 112 ms later. With this delay taken out, all six joints agree within 0.07° on average and 1.7° at most. On the right, the hand is at its fastest, faster than the speed limit, and the delay grows to 160 ms.</figcaption></figure>
<p>The cube ended 6 mm from the centre of the bowl, and the gripper touched nothing but the cube. The speed limit was 30°/s here, three times the first limit on the real arm. The path of the hand is written in advance, as a smooth human reach with a slight tremor. So this shows that the chain works. It is not a success rate.</p>

<h3 class="new" style="margin-top:0">3.3 On the makers' simulated controllers</h3>
<p>The complete chain, from the UR3 through our loop to the FR5, with the real SDKs and network protocols. All of it ran on one Mac, so the real robot computer must still show the same timing.</p>
<table class="n whole">
<thead><tr><th>Measured</th><th>FR5 firmware 3.8.3</th><th>FR5 firmware 3.7.8</th></tr></thead>
<tr><td>Rate of the control loop, wanted: 125 Hz</td><td>124.97 Hz</td><td>124.97 Hz</td></tr>
<tr><td>Our calculation in one cycle of 8 ms, 99th percentile</td><td>0.8 ms</td><td>0.9 ms</td></tr>
<tr><td>Delay from our command to the FR5</td><td>42 ms</td><td>40 ms</td></tr>
<tr><td>Delay from the hand to the FR5</td><td>146 ms</td><td>142 ms</td></tr>
<tr><td>Joint error with this delay taken out</td><td>0.016°</td><td>0.015°</td></tr>
<tr><td>Recording of 255 steps: late steps, lost pictures</td><td>0 and 0</td><td>0 and 0</td></tr>
<tr><td>Replay of this recording: largest difference in any joint</td><td>0.3°</td><td>0.3° to 0.4°</td></tr>
<tr><td>Stand-in model, a movement that should take 2.29 s</td><td>2.24 to 2.27 s</td><td>2.23 to 2.26 s</td></tr>
<tr><td>One joint alone at 5°/s: movement of the other five</td><td>0.00°</td><td>0.00°</td></tr>
</table>
<figure>{delay()}
<figcaption><b>Figure 4.</b> Where the 146 ms come from (firmware 3.8.3). The middle part is what remains after the other two. A higher acceleration limit would make it shorter.</figcaption></figure>

<h3>3.4 Faults that we caused on purpose</h3>
<table class="plain whole">
<thead><tr><th style="width:44%">What we did</th><th>What happened</th></tr></thead>
<tr><td>Released the pedal while the FR5 moved</td><td>It slows down and holds. It moves again only after a new press</td></tr>
<tr><td>Silenced the UR3</td><td>The FR5 slows down and stays stopped</td></tr>
<tr><td>Silenced the FR5's status, its commands, or both</td><td>It stands still, and the program reports a fault</td></tr>
<tr><td>Disabled the FR5 on its pendant</td><td>The program stops everything</td></tr>
<tr><td>Killed the control process while the FR5 moved</td><td>The FR5 stands still within about 24 ms. The UR3 stops being loose after about 0.14 s, with a protective stop</td></tr>
<tr><td>Pulled the network cable and plugged it in again</td><td>No old command arrives. Without our protection, joint 1 jumped by 3.0° at this moment</td></tr>
<tr><td>Drove the FR5 towards the table (3D physics)</td><td>With a lowest tool height set, it stops before it touches. Without one, it stops after the contact</td></tr>
<tr><td>A model that crashes, freezes, is late, or jumps by 40°</td><td>The FR5 stops each time</td></tr>
</table>

<h3>3.5 What we learned about the FR5 controller</h3>
<p>These points matter to both teams. We found them on FAIRINO's simulated controller.</p>
<ul>
<li><b>It carries out what it receives.</b> A command at 300°/s was accepted, and a jump of up to 5° is carried out at once, also outside servo mode. So the limits on its pendant must be set as a second line of defence.</li>
<li><b>It serves one program at a time.</b> No other program may be connected to its status port while ours runs.</li>
<li><b>One command that comes 9 ms late makes it brake hard.</b> So the robot computer must be punctual, and connected by cable.</li>
<li><b>There are two hardware generations</b>, V5.0 and V6.0. One wrist link is 130 mm long in the first and 102 mm in the second. The program finds out which one it is.</li>
<li><b>From firmware 3.9.5 on, it reports its state in another format.</b> We support 3.7.6 to 3.9.4. Please do not update the FR5 before we have talked about it.</li>
</ul>

<h3>3.6 What simulation cannot show</h3>
<ul>
<li>Vibration, load, friction, and real collision detection. The simulated FR5 follows perfectly.</li>
<li>How the loose UR3 feels in the hand.</li>
<li>Timing on our real computer, network and cameras.</li>
<li>The emergency stops. Nobody can press them in a simulator, so they are among the first tests on the real arms.</li>
<li>Whether a trained model does the task. Only trials on the real FR5 can show that.</li>
</ul>

<h2 id="s4">4. Hardware interfaces</h2>
<h3 style="margin-top:0">4.1 Connections</h3>
<figure>{wiring()}
<figcaption><b>Figure 5.</b> What is connected to what. The safety circuit in red does not pass through our program.</figcaption></figure>

<h3>4.2 The two robots</h3>
<table>
<thead><tr><th style="width:16%"></th><th>UR3 (leader)</th><th>FR5 (follower)</th></tr></thead>
<tr><td>Library</td><td><code>ur_rtde</code> 1.6.6</td><td>FAIRINO Python SDK, exactly the version of the firmware</td></tr>
<tr><td>Versions</td><td>CB3. Tested with controller software 3.15.8</td><td>Firmware 3.7.6 to 3.9.4. Tested with 3.7.8 and 3.8.3</td></tr>
<tr><td>Ports</td><td>30004 (data), 29999 (version)</td><td>20003 (commands), 20004 (status)</td></tr>
<tr><td>We read</td><td>Joint angles and robot clock at 125 Hz, robot and safety mode, whether it is loose, the weight it expects</td><td>Every 8 ms: joint angles, faults, emergency stop, safety stop, collision, enabled or not, commands waiting. At the start: versions and joint limits</td></tr>
<tr><td>We send</td><td>Only: weight on the flange, watchdog, hand-guiding (freedrive) on and off. <b>No motion command exists in our program</b></td><td><code>ServoMoveStart</code>, <code>ServoJ</code> every 8 ms, <code>ServoMoveEnd</code>, <code>StopMotion</code></td></tr>
<tr><td>We never do</td><td>Release brakes, or unlock a protective stop</td><td>Enable it, clear a fault, or change its mode or limits. A person does this on the pendant</td></tr>
</table>

<h3 id="devices">4.3 The other devices</h3>
<table>
<thead><tr><th style="width:19%">Device</th><th>What it must do</th><th style="width:33%">Why</th></tr></thead>
<tr><td>Hold-to-run pedal</td><td>Tell its state within 0.05 s, at any time, without bouncing. Show an error when it is unplugged. <b>Cable only, no radio.</b> Best: the contact is closed while pressed</td><td>A dead radio pedal would look "pressed" for ever. A broken wire must count as released</td></tr>
<tr><td>Gripper</td><td>Take a command from 0 (closed) to 1 (open). Open/close only is fine too. Keep its state when the connection ends</td><td>It may hold something when the program ends</td></tr>
<tr><td>Gripper position</td><td>Wanted: a measured opening, new at least every 0.25 s, also while it moves</td><td>Without a sensor we can only record the command as the state</td></tr>
<tr><td>Gripper input</td><td>A button, or a trigger from 0 to 1</td><td>The operator needs it beside the UR3</td></tr>
<tr><td>Cameras</td><td>USB, 640 × 480, a real 30 pictures a second in the light of the lab. Exposure and focus fixed. Rigid mounts</td><td>The model depends on the same view in every recording and every trial</td></tr>
<tr><td>Robot computer</td><td>Linux, cable to both robots, used for nothing else while the FR5 moves</td><td>A test of 20 seconds shows if it is punctual enough</td></tr>
<tr><td>GPU computer</td><td>40 GB for training. A smaller one can run pi0.5: its makers name more than 8 GB. Network 1 Gbit/s</td><td>Two uncompressed pictures take 15 ms at 1 Gbit/s, but 150 ms at 100 Mbit/s</td></tr>
</table>

<h3>4.4 The driver interface</h3>
<p>This is the contract between both teams for the pedal and the gripper. Whoever knows the device can write its class:</p>
<pre>from vla_fr5.interfaces import Button, ButtonSample, Gripper

class MyGripper(Gripper):
    def connect(self): ...
    def command(self, opening: float): ...      # 0 = closed, 1 = open. May wait until it is done
    def opening(self) -> float | None: ...      # measured opening, or None without a sensor
    def close(self): ...                        # ends the connection, does not open the gripper

class MyPedal(Button):
    def connect(self): ...
    def read(self) -> ButtonSample: ...         # pressed: True or False
                                                # t: when the pedal itself last answered
    def close(self): ...</pre>
<p>The class is then named in the settings. It can be tested with made-up arms, long before the robots are ready. The settings, in a file <code>my_device.yaml</code>, and the command:</p>
<pre>leader: {{driver: mock, freedrive_driver: mock}}
follower: {{driver: mock}}
gripper: {{driver: "my_gripper:MyGripper", type: open_close, options: {{port: /dev/ttyUSB0}}}}</pre>
<pre>PYTHONPATH=. uv run vla-fr5 check --config my_device.yaml</pre>

<h2 id="need" class="new" style="margin-top:0">5. What we need from the hardware team</h2>
<h3 style="margin-top:0">5.1 Information</h3>
<p>The last column is the stage in <a href="#stages">section 6.2</a> for which we need it.</p>
<table class="tick">
<thead><tr><th></th><th style="width:43%">What</th><th>Why</th><th class="last">Stage</th></tr></thead>
<tr><td></td><td><b>FR5:</b> every version that its pendant shows</td><td>The SDK must match the firmware exactly</td><td>1</td></tr>
<tr><td></td><td><b>UR3:</b> PolyScope version</td><td>To check that the library supports it</td><td>1</td></tr>
<tr><td></td><td><b>UR3:</b> weight and centre of gravity of anything on its flange</td><td>With a wrong weight, the loose arm sinks or rises by itself</td><td>1</td></tr>
<tr><td></td><td><b>Network:</b> addresses of both robots, and how they are connected</td><td>The FR5 leaves the factory as 192.168.58.2</td><td>1</td></tr>
<tr><td></td><td><b>Robot computer:</b> model, Linux version, network and USB ports</td><td>Two robots, two cameras, pedal and gripper need a place</td><td>1</td></tr>
<tr><td></td><td><b>Pedal:</b> model and connection</td><td>We need its driver before the stops can be tested</td><td>1</td></tr>
<tr><td></td><td><b>Layout:</b> position and direction of both bases, table height, obstacles</td><td>Calibration and workspace. If both bases look the same way, the calibration is shorter</td><td>1</td></tr>
<tr><td></td><td><b>Tool on the FR5:</b> length from flange to fingertip, weight, centre of gravity</td><td>Keeps the tool above the table, and the FR5 needs the weight</td><td>2</td></tr>
<tr><td></td><td><b>Gripper:</b> model, connection, protocol, open/close or continuous, position sensor, closing time</td><td>For its driver. Best is a direct connection to the robot computer, because it is then independent of the FR5's commands</td><td>3</td></tr>
<tr><td></td><td><b>Cameras:</b> models, mounts, and where they look</td><td>They must not move from the first recording to the last trial</td><td>3</td></tr>
<tr><td></td><td><b>GPU:</b> access, whole card or a part, waiting queue, network to the lab</td><td>Decides where the model can run</td><td>4</td></tr>
</table>

<h3>5.2 Functions</h3>
<ul>
<li>The UR3 can be guided by hand over the whole working area, and does not sink or rise by itself.</li>
<li>On the FR5's pendant: joint limits, speed limit and collision detection are set. Tool 0 and workpiece 0 are selected, and the weight of the tool is entered.</li>
<li>The FR5 is enabled and at rest, runs no program, and no other program is connected to it.</li>
<li>The gripper, the pedal and the cameras do what <a href="#devices">section 4.3</a> lists.</li>
</ul>

<h3 id="safety">5.3 Safety equipment</h3>
<div class="stop">
<p>Before the FR5 moves for the first time, somebody who is responsible for machine safety must have looked at these with us:</p>
<ul>
<li>A fence, or a light curtain that stops the FR5. A line on the floor keeps nobody out.</li>
<li>An enabling switch <b>and</b> an emergency stop, both wired <b>directly to the FR5's controller</b>, so that they work without our computer.</li>
<li>Both emergency stops within reach, and tested. It is decided which stop has to stop both arms, and nothing starts again by itself.</li>
<li>The stopping distance from the maker's data, before the first movement. Our program has a test to compare it with the real arm.</li>
</ul></div>

<h2 id="s6">6. Working in parallel</h2>
<h3 style="margin-top:0">6.1 Until the first connection</h3>
<table class="plain">
<thead><tr><th style="width:50%">Hardware team, without our program</th><th>Software team, without the robots</th></tr></thead>
<tr><td>Collect the information of section 5.1</td><td>Check it against what the program supports</td></tr>
<tr><td>Mount both arms, table, tool and cameras</td><td>Prepare the settings, and the test of the robot computer</td></tr>
<tr><td>Choose pedal and gripper, and show that they can be read and commanded from Linux</td><td>Write their drivers, and test them with made-up arms</td></tr>
<tr><td>Plan fence, enabling switch and emergency stops</td><td>Run the self-test of the training on the GPU</td></tr>
</table>
<p>Everybody can already try the program without a robot. The page shows two made-up arms, and all tests can be practised on it:</p>
<pre>uv run vla-fr5 web --mock</pre>

<h3 id="stages">6.2 The stages of integration</h3>
<table>
<thead><tr><th style="width:18%">Stage</th><th>What we do</th><th style="width:14%">FR5 moves?</th><th style="width:31%">Finished when</th></tr></thead>
<tr><td>1. Only read</td><td>Connect both robots, compare angles with the pendants, calibrate, test all stops and cables, rehearse with the FR5 standing still</td><td>No</td><td>All these tests are passed, and we have reviewed the results together</td></tr>
<tr><td>2. First motion</td><td>Joint 6 alone at 5°/s, five ways to stop it, the other joints one by one, then following. Measure the stopping distance</td><td>Yes, slowly</td><td>Motion, stops and stopping distance are as expected at 10°/s</td></tr>
<tr><td>3. Record</td><td>One test recording, replay it, then at least 100 episodes for each task, with the objects in new places every time</td><td>Yes</td><td>The replay does the task again, and the check finds no errors</td></tr>
<tr><td>4. Train</td><td>Self-test on the GPU, then both models on the same data</td><td>No</td><td>On held-out episodes, both models are clearly better than standing still</td></tr>
<tr><td>5. Run</td><td>Dry run, in which no command reaches the FR5. Then trials with the pedal held and the emergency stop in a second person's hand</td><td>Yes</td><td>The success rate of both models is measured</td></tr>
</table>
<p>Stages 2, 3 and 5 always need two people: one with the pedal, and one who watches only the FR5 with a hand on its emergency stop.</p>

<h3>6.3 To decide together</h3>
<ol>
<li>Which task comes first? One simple pick and place is a good start.</li>
<li>Open/close gripper or a continuous one? The program supports both.</li>
<li>Where does the model run: on the university's GPU through the network, or on a GPU beside the robot? GR00T must answer within 0.19 s, which may be too short for a distant one.</li>
<li>Who is responsible for machine safety, and when can this person look at the setup?</li>
</ol>

<h3>Sources</h3>
<p class="small">[1] <a href="https://arxiv.org/abs/2611.00283">arXiv 2611.00283</a>. [2] <a href="https://arxiv.org/abs/2611.12676">arXiv 2611.12676</a>. The closest published work with an FR5: VILAS, <a href="https://arxiv.org/abs/2605.02037">arXiv 2605.02037</a>. All measurements are ours, from 22 to 27 December 2026. Details are in the project: <code>docs/SIMULATION.md</code>, <code>docs/REFERENCE.md</code>, <code>docs/FIRST_CONNECTION.md</code> and <code>docs/FIRST_MOTION.md</code>.</p>
"""
