"""The text of the brief overview: three pages. The last one is for the hardware team."""

from figures import architecture, pictures, wiring

TITLE = "Teaching an FR5 by demonstration: brief overview"

BODY = f"""
<h1>Teaching an FR5 robot arm by demonstration</h1>
<p class="under">Brief overview: software, simulation results, and what we need for the real robots</p>
<p class="date">27 December 2026. Code: <a href="https://github.com/achira-hub/fair5">github.com/achira-hub/fair5</a>. The comprehensive overview has the details.</p>

<p style="margin-top:3.4mm">A person moves a <b>UR3</b> by hand, and a <b>FAIRINO FR5</b> copies it. A vision-language-action model (<b>pi0.5</b> or <b>GR00T N1.7</b>) learns from the recorded demonstrations, and then does the task with the FR5 by itself. The software for this whole path is written and tested in simulation. <b>It has not been connected to a real robot yet.</b> Motion of the real FR5 stays locked until the first tests, which only read, are done and the first motion is approved.</p>
<p>After the software, the simulation results and the hardware interfaces, <b>page 3</b> lists the <b>information and functionalities we need from the hardware team</b>, so that both sides can be developed <b>in parallel</b>. Once everything is ready, we <b>review the pipeline together</b> and begin the first hardware integration and testing.</p>

<h2>1. Software architecture</h2>
<figure class="less">{architecture()}</figure>
<ul>
<li><b>The control process</b> copies the joint angles of the UR3, smooths them, limits speed and acceleration, and checks every command again. It moves the FR5 only while the pedal is held.</li>
<li><b>The main process</b> records 30 steps a second in the LeRobot format: measured joints (state), commanded joints (action), pictures and instruction.</li>
<li><b>A trained model</b> only takes the place of the UR3. The pedal, the limits and the stops stay the same.</li>
<li><b>Every device</b> sits behind a small interface. A new gripper or pedal needs one small class, and no other change.</li>
</ul>

<h2>2. Simulation results</h2>
<figure>{pictures(wrist=False)}</figure>
<div class="two">
<table class="n">
<thead><tr><th>Makers' simulated controllers</th><th>Result</th></tr></thead>
<tr><td>Control loop, wanted: 125 Hz</td><td>124.97 Hz</td></tr>
<tr><td>Delay from the hand to the FR5</td><td>142 to 146 ms</td></tr>
<tr><td>Joint error without this delay</td><td>below 0.02°</td></tr>
<tr><td>Replay of a recording, largest error</td><td>0.3° to 0.4°</td></tr>
</table>
<div>
<p><b>3D physics:</b> the FR5 picks up the cube and puts it in the bowl, 6 mm from its centre.</p>
<p><b>Faults:</b> pedal released, cable pulled, data lost, program killed, model too late. The FR5 stopped every time.</p>
<p><b>Not shown yet:</b> real motors, load, cameras, emergency stops, and how often a trained model succeeds.</p>
</div>
</div>

<h2 class="new" style="margin-top:0">3. Hardware interfaces for the real robots</h2>
<figure>{wiring()}</figure>

<table>
<thead><tr><th style="width:19%">Device</th><th>Our program gets</th><th style="width:42%">Our program sends</th></tr></thead>
<tr><td>UR3</td><td>Joint angles and robot state, 125 times a second</td><td>Hand-guiding on and off, and the weight on its flange. <b>Never a motion command</b></td></tr>
<tr><td>FR5</td><td>Joint angles, faults, emergency stop and collision, every 8 ms</td><td>One position every 8 ms, or stop</td></tr>
<tr><td>Pedal</td><td>Pressed or not, asked every 5 ms</td><td>Nothing</td></tr>
<tr><td>Gripper</td><td>Measured opening, if it has a sensor. The operator's button or trigger</td><td>Opening from 0 (closed) to 1 (open)</td></tr>
<tr><td>Two cameras</td><td>30 pictures a second from each</td><td>Nothing</td></tr>
<tr><td>GPU computer</td><td>The next steps that the model predicts</td><td>Both pictures, joint angles, gripper and instruction</td></tr>
</table>

<h2 style="margin-top:5mm">4. Developing both sides in parallel</h2>
<table class="plain">
<thead><tr><th style="width:50%">Hardware team, without our program</th><th>Software team, without the robots</th></tr></thead>
<tr><td>Collects the information on page 3</td><td>Checks it against what the program supports</td></tr>
<tr><td>Chooses pedal and gripper, and shows that Linux can read and command them</td><td>Writes their drivers, and tests them with made-up arms</td></tr>
<tr><td>Mounts arms, tool and cameras. Plans the safety equipment</td><td>Prepares the settings, and tests the training on the GPU</td></tr>
</table>

<h2 style="margin-top:5mm">5. Review together, then integration and testing</h2>
<p>When everything on page 3 is ready, we go through the whole pipeline together. Then we begin with stage 1. The FR5 moves for the first time in stage 2, after we have reviewed the results of stage 1 together.</p>
<div class="path five">
<div><b>1. Only read</b>Connect, compare, calibrate, test all stops</div>
<div><b>2. First motion</b>One joint at 5°/s, then all six</div>
<div><b>3. Record</b>At least 100 episodes for each task</div>
<div><b>4. Train</b>Both models on the same data</div>
<div><b>5. Run</b>Trials, and the success rate</div>
</div>

<h2 class="new" style="margin-top:0">6. What we expect from the hardware team</h2>
<p>This page can be used by itself. The number says for which stage of section 5 we need it: <b>1</b> only read, <b>2</b> first motion, <b>3</b> record, <b>4</b> train, <b>5</b> run. If something is not possible, please tell us early. Much of it can be changed in our settings.</p>
<p><b>Needed first: the software versions of both robots, and the pedal.</b> Without the versions we cannot connect safely, and without a real pedal the program never moves the FR5.</p>

<h3>Equipment and what it must do</h3>
<table class="need">
<thead><tr><th style="width:13%">Part</th><th>What it must do</th><th style="width:34%">It is ready when</th><th class="last">Stage</th></tr></thead>
<tr><td>UR3</td><td>Can be guided by hand in the whole working area. The right weight is entered on its pendant</td><td>Loose, it stays where you leave it, and neither sinks nor rises</td><td>1</td></tr>
<tr><td>FR5</td><td>Firmware 3.7.6 to 3.9.4. Set on its pendant: joint limits, speed limit, collision detection, weight of the tool</td><td>The robot computer reaches it, and no other program is connected to it</td><td>1</td></tr>
<tr><td>Robot computer</td><td>Linux. Network cables to both arms. USB for two cameras, pedal and gripper. No other work while the FR5 moves</td><td>Our test of 20 seconds says that it is punctual enough</td><td>1</td></tr>
<tr><td>Hold-to-run pedal</td><td>Says within 0.05 s whether it is pressed, without bouncing. <b>With a cable.</b> Its contact is closed while it is pressed, so that a broken wire counts as released</td><td>Linux can tell apart: pressed, released, unplugged</td><td>1</td></tr>
<tr><td>Safety</td><td><b>A fence or light curtain.</b> A line on the floor is not enough. An enabling switch <b>and</b> an emergency stop, both wired <b>directly to the FR5's controller</b>. A plan which stop has to stop both arms. Nothing starts again by itself</td><td>1: every emergency stop was tried. 2: the person responsible for machine safety agrees, and the FR5's stopping distance is known from the maker's data</td><td>1, 2</td></tr>
<tr><td>Gripper</td><td>Opens and closes on command. Without cable or power, it keeps its hold and never closes by itself. Wanted: its measured opening, 4 times a second or more. A button or trigger beside the UR3</td><td>Linux can open it, close it, and read its opening</td><td>3</td></tr>
<tr><td>Two cameras</td><td>USB. One above the table, one on the FR5's wrist. 640&nbsp;×&nbsp;480, a real 30 pictures a second. Fixed focus and exposure, rigid mounts</td><td>Both run together in the light of the lab, and the wrist cable is free in every pose</td><td>3</td></tr>
<tr><td>GPU computer</td><td>40 GB of GPU memory for the training. For the trials, a model must answer within 0.75 s (pi0.5) or 0.19 s (GR00T), network included</td><td>We can log in through SSH and use the whole GPU</td><td>4, 5</td></tr>
</table>

<div class="two">
<div>
<h3>Information to send us, and why</h3>
<ul class="open">
<li><b>FR5:</b> every version that its pendant shows. The maker's library must match it exactly (1)</li>
<li><b>UR3:</b> PolyScope version, and weight and centre of gravity of what is mounted on it. With a wrong weight, the loose arm sinks or rises (1)</li>
<li><b>Network:</b> addresses of both robots (1)</li>
<li><b>Robot computer:</b> model, Linux version, ports (1)</li>
<li><b>Pedal:</b> model, connection, manual (1)</li>
<li><b>Layout:</b> place and direction of both bases, table height, obstacles. For calibration and limits (1)</li>
<li><b>Tool on the FR5:</b> length from flange to fingertip, weight, centre of gravity. Keeps it above the table (2)</li>
<li><b>Gripper:</b> model, protocol, open/close or continuous, position sensor, closing time. For its driver (3)</li>
<li><b>Cameras:</b> models, and where they are mounted (3)</li>
<li><b>GPU:</b> access, waiting queue, network to the lab (4)</li>
</ul></div>
<div>
<h3>Pedal and gripper: who does what</h3>
<p>You choose the device, and show with a short example that Linux can read or command it. We write its driver, and test it with you on the real device.</p>
<h3 style="margin-top:3mm">People</h3>
<ul>
<li><b>One contact person</b> for the devices.</li>
<li><b>One person responsible for machine safety,</b> who looks at the setup before the FR5 moves.</li>
<li><b>Two people whenever the FR5 moves:</b> one with the pedal, one with a hand on its emergency stop.</li>
</ul>
<div class="stop">
<p><b>Please do not</b></p>
<ul>
<li>update the FR5 before we have talked. We support only the firmware versions above.</li>
<li>use a pedal by radio. If it dies while it is pressed, the FR5 goes on.</li>
<li>connect another program to the FR5.</li>
<li>change the tool, or move a base or a camera, without telling us. Tests must then be repeated, and old recordings may no longer fit.</li>
</ul></div>
</div>
</div>
"""
