# Safety review of the robot side, 23 December 2026

Four independent reviewers read all software of the robot computer: the motion core, the drivers, the page with its tests and guides, and recording, replay and models. They worked as if phase 4 were already open. They found 47 faults and gaps, and each one got a fix and a test. The lock of phase 4 stays on.

> **Not all of these first fixes held.** A [second review](REVIEW_2.md) on the same day found that B20 did not work for the FR5, and that A2, B2, B4, B8, C1, C3, C7, C9 and C11 were incomplete. They have been fixed since. Where the two lists differ, the second one is right.

> **Nothing here was tried on real robots.** The tests use stand-ins, a made-up FR5 on the network of this computer, and the makers' simulated controllers. [Part F](#f-what-only-the-real-robots-can-show) lists what only the real robots can show.

The last column names the test, without `test_`. Its file is in brackets, also without `test_`: "(gate)" is `tests/test_gate.py`.

## A. Needed before the first connection, even without FR5 motion

| | What was wrong | What it does now | Test |
|---|---|---|---|
| A1 | Without a weight for the UR3, the program sent 0 kg and made it loose. The arm could sink | No value is assumed. Hand-guiding is refused until you enter it. The test "Connections" shows the weight that the UR3 itself expects | a_real_ur3_is_not_set_loose_before_its_weight_is_known (config) |
| A2 | Closing the page during the rehearsal left the UR3 loose | Every test that makes the UR3 loose ends about 2 s after the page is gone | a_loose_ur3_does_not_stay_loose_without_the_page (web) |
| A3 | A joint turned the wrong way could pass calibration and rehearsal | Pose 3 must differ from pose 2 by at least 15° in every joint, and the rehearsal needs all six joints | calibration, a_rehearsal_needs_every_joint (bench) |
| A4 | Tests passed although nothing was done | Each test names the parts that it needs. If one is missing, the result is "Not complete" and names it | a_part_that_was_skipped_does_not_count (bench) |
| A5 | The page said "Nothing moves by itself", but the UR3 became loose | The page and the guides say before each such test that the UR3 becomes loose and can sink | read on the page |
| A6 | After an error on the line, the UR3 could leave hand-guiding unnoticed | The program looks at the UR3's own report that hand-guiding is on. If it is not, that is a fault | on the simulated UR3 (controllers) |
| A7 | `calibrate` saved a reversed joint without a question | An unusual sign or offset must be confirmed by typing `checked` | an_unusual_joint_is_asked_about_twice (check) |

## B. Needed before the real FR5 moves

| | What was wrong | What it does now | Test |
|---|---|---|---|
| B1 | **Critical.** After the FR5's cable came back, the network still delivered the last command, even after the program had ended. The arm jumped | Commands that were not delivered are thrown away with their connection. On the simulated FR5, the old program moved J1 by 3.0° when the cable came back. Now it moves by 0.0° | unsent_commands_never_outlive_their_connection (fr5_driver), and on the simulated FR5 |
| B2 | A pedal driver that hung counted as pressed for ever | The driver reports when the pedal itself last answered. After 0.1 s of silence it counts as released. The test on the page measures this time | a_pedal_that_keeps_its_last_value_counts_as_released (process), a_pedal_that_answers_late_is_a_failure (bench) |
| B3 | The start check did not see that the FR5 was moving or ran another program | Refused, with the reason. See the [note](#two-decisions) about manual mode and tool | an_fr5_that_moves_or_works_for_somebody_else_is_busy (fr5_driver) |
| B4 | One slow test with J6 opened fast motion of all joints | Each result keeps which joints moved and how fast. A new speed may be at most twice the one that was passed before | a_slow_test_of_one_joint_opens_nothing_else, a_speed_is_raised_in_steps (gate) |
| B5 | The length of the tool was not required | Refused without a length, unless you confirm that nothing is mounted | the_length_of_the_tool_must_be_known (gate) |
| B6 | Very gentle braking was accepted: 118 mm after a release | The FR5 may need at most 0.4 s to stop. Other settings are refused | settings_that_weaken_the_safety_too_much_are_refused (config) |
| B7 | The way of braking was not checked, only its end. The tool came 23 mm too low, and reached 289 mm/s | Before each command, every step of the braking after it is checked, for both decelerations | the_tool_limit_and_the_table_hold_while_braking_too (controller) |
| B8 | After the computer had stalled, the first command had the old speed | After such a stall, no position is sent any more. The FR5 leaves servo mode | after_a_long_stall_no_position_is_sent_any_more (controller) |
| B9 | Closing the terminal ended the control process at once, with servo mode still on | It slows down and leaves servo mode, as after Ctrl+C | servo_mode_ends_however_the_program_is_stopped (process) |
| B10 | The guard that stops a test when the page is closed could end unnoticed | It reports every error and goes on | nothing_ends_the_thread_that_watches_the_page (web) |
| B11 | "Stop the test" did nothing if the test hung | After 3 s, the control process is stopped directly | stop_works_while_the_test_hangs (web) |
| B12 | Stopping distance was accepted for speeds that were never reached | Only a stop from at least 90% of the speed limit counts | stopping_distance, a_swing_that_cannot_reach_its_speed_is_refused (bench) |
| B13 | "Repeat a recording" worked with only some of the joints | All six are needed, also for recording | recording_and_replaying_need_all_six_joints (cli) |
| B14 | A stop that was not noticed could only be recorded as "skip" | The button "I did it, and nothing happened here" fails the test. The unplugged pedal is part of the daily test | a_stop_that_is_not_noticed_is_a_failure (bench) |
| B15 | Leaving servo mode was tried only once | It is tried again until the FR5 confirms it. If it never does, the program stays locked and says so | the_way_out_of_servo_mode_is_repeated_until_the_fr5_confirms_it (loop) |
| B16 | A blocked terminal could hold up the stop command | The stop comes first, then the text | the_stop_comes_before_anything_is_written_down (loop) |
| B17 | Pressing Stop hid a failure | The failure is kept | stop_does_not_hide_a_failure (web) |
| B18 | The cable test passed after a gap of 60 ms | It needs 1 s of fresh data, then 1 s of silence | a_short_gap_is_no_pulled_cable (bench) |
| B19 | "This computer" passed after a fault | It fails | a_computer_that_was_in_a_fault_does_not_pass (bench) |
| B20 | Results stayed valid after robots or computer were exchanged | Model, firmware and computer are kept with each result. If one differs, every test is open again. For the rest, there is a button on the Settings page | another_computer_needs_its_own_tests, another_firmware_is_noticed_by_itself, exchanged_hardware_needs_new_tests (gate) |
| B21 | Repeated FR5 packets, and times from the future, counted as fresh | The FR5's own counter must rise, and an age below 0 is refused | a_packet_that_is_repeated_grows_old (fr5_driver) |
| B22 | Firmware 3.8.1 and 3.8.3 counted as the same | All three numbers must fit the SDK | the_firmware_must_be_exactly_that_of_the_sdk (fr5_driver) |
| B23 | Two safety settings had no maximum | They have one, and no command may be waiting at the start | settings_that_weaken_the_safety_too_much_are_refused (config) |
| B24 | A section written twice in the settings lost the first one | Refused | a_section_that_is_written_twice_is_refused (config) |
| B25 | The gripper could move when the program started | It keeps still until its input is used | the_gripper_keeps_still_until_its_input_is_used (process) |
| B26 | A script could get past the lock of phase 4 | The lock is also in the function that makes the driver, and in the control process | a_script_cannot_go_around_the_lock (gate) |
| B27 | A checklist left open overnight still worked | Everything is checked again after the checklist | the_gate_is_asked_again_after_the_checklist (gate) |
| B28 | `teleop` and `replay` did not notice a control process that hangs | They report it and end | a_control_process_that_hangs_is_reported (process) |
| B29 | Trials did not need a camera test of the same day | Recordings and trials need it | the_cameras_must_be_tested_today (gate) |

## C. Needed before you record or trust a model

| | What was wrong | What it does now | Test |
|---|---|---|---|
| C1 | With a slow gripper driver, every recorded gripper value was late | The command is noted when it is given. The sensor is read in a thread of its own, and the age of each reading is saved | a_slow_gripper_is_recorded_when_it_gets_its_command_and_not_when_it_is_done (process) |
| C2 | Joint angles that are only a copy of the command were called usable | An error, here and in the training program. So is an arm that follows within 15 ms | only_the_joints_can_be_a_copy (validate), wrong_values_are_errors (training) |
| C3 | A gripper sensor that is stuck or reversed was not found | An error, here and in the training program | damage_is_found_and_named (validate) |
| C4 | `check-model` said OK although the gripper was wrong every time | Not usable below 80% | the_verdict (remote_model) |
| C5 | "4 times slower" did not slow down a sudden wrong jump of a model | The speed limits become 4 times lower as well | only_what_leads_the_fr5_changes_and_no_limit_gets_wider (run_model) |
| C6 | An episode that a fault had cut off could be saved | Never saved | a_fault_while_recording_loses_only_that_episode (record) |
| C7 | A recording could be continued with another setup | Refused for another FR5 generation, gripper, gripper input, picture rate or speed limit | a_mixture_is_refused, another_fr5_cannot_continue_a_dataset (store) |
| C8 | Comparing models could name the wrong winner | Compared task by task. Other settings give a warning | an_easy_task_that_was_tried_more_often_is_no_advantage, other_settings_are_named (results) |
| C9 | Trials that were not counted left no trace | They are kept, and their number is shown | a_trial_that_is_not_counted_leaves_a_trace (trials) |
| C10 | One damaged line made the page empty | It is left out, and the page says so | half_a_line_from_a_crash_spoils_nothing (gate), damaged_and_uncounted_lines (results) |
| C11 | A camera was released while another thread still read it | The thread that reads it releases it | a_camera_is_released_by_the_thread_that_reads_it (camera) |

## D. Small points

All fixed. In a replay, the gripper acts when the arm gets to the place where it did so in the recording.

- `check` no longer says "no position sensor" for every gripper, and an FR5 error no longer ends it.
- Two cameras with the same device are refused, and the settings offer the names of the USB sockets too.
- The lock against a second recording program lies beside the dataset, where every program finds it.
- `tmp` folders of a crash are removed at the next start.
- The `--exclude` hint of `validate` includes the episodes that were ticked on the page.
- `run` and the page show which model answered.
- The program starts the browser with an address that works only once, because other users of the computer can see how a program was started. The address in your terminal keeps working.
- A frozen page counts as closed.
- The daily stop test counts as passed for today, and says so.
- A refusal names the joint.

## E. What was missing

- **"Every way to stop, while it moves"** is now a test on the page. Until it is passed, only J6 may move.
- A test cuts the FR5's line, brings it back and watches the arm: on a made-up FR5, and on the simulated controller.
- **Every safety rule has a test that notices if it is gone.** We removed 97 rules one at a time in a copy: all limits of the settings, all reasons for not starting or for stopping, the last check before sending, and every refusal of the gate. 95 were noticed. The other two are covered by a second rule that does the same.
- The guides say what Linux needs for cameras and serial devices. Nobody has run this program on Linux with real devices yet.
- After a fault, the message says that the UR3 is still loose.
- A replay compares the FR5 of the recording with the connected one.
- The age of a gripper reading and the start pose of a trial are saved.
- The author of a pedal driver finds its rules, with an example, in [interfaces.py](../src/vla_fr5/interfaces.py).

**Still open:** the program cannot notice another program that sends commands to the FR5. The guides forbid it.

### Found while the fixes were tested

- **A reading of the UR3 could look fresh although it was old.** The program gave it the time at which it looked, not the time at which it came. If the program had paused for 0.2 s while the UR3 fell silent, the last reading counted as new. In the control loop this could hide at most 0.05 s, because a longer pause is a fault by itself. Now the UR3's own clock tells how old a reading is, and after a long pause the next reading must come first. Test: an_old_reading_is_not_fresh_only_because_nobody_looked (ur3_driver).
- **A press of the pedal could start the FR5 in the very moment in which the computer hung.** The first command is where the arm stands, so it would not have jumped. Such a press is refused now. A search through random situations found this. After the fix, it tried 40,000 of them and found no broken rule. Test: a_press_while_the_computer_hangs_starts_nothing (controller).

### How the whole program was tested at the end

- All tests with stand-ins, and all tests of the training program: passed.
- All 47 tests on the makers' simulated controllers with FR5 firmware 3.7.8: passed.
- With 3.8.3: 46 of 47 passed. The last one failed because of a mistake in one of the fixes. This was corrected, and then this test and all others that the correction touches passed.
- **One failure is not explained.** While the computer was busy with many tests, "Follow the UR3" with the practice arms once ended with a fault, so the made-up FR5 stopped. It did not happen again in 127 repetitions. Most likely the computer was too late for a moment, but this is not proven. The page and the message name the reason of every fault. If you see one that you cannot explain, stop and look into it.

### Two decisions

- **Manual mode is shown, but not refused.** The simulated FR5 obeys `ServoJ` in manual mode too. Which mode is right for your FR5 is a question for its own manual and your lab.
- **Another tool or workpiece on the pendant is shown, but not refused.** This program sends joint angles, and these do not depend on it. The only part that does is the check of the table, and this refuses a tool other than 0.

## F. What only the real robots can show

- Whether the emergency stop, a collision and a safety stop are reported as the maker describes. The simulators cannot trigger them.
- What the real FR5 does when its cable comes back.
- How far the UR3 sinks with a wrong weight, and how the arms vibrate and brake.
- Timing on your Linux computer and network, and with your pedal, gripper and cameras.

The tests of the page are built to find exactly this, in an order in which a mistake does little harm. Start with [FIRST_CONNECTION.md](FIRST_CONNECTION.md).

## What the reviewers found right from the beginning

- Without a change of the code, nobody got past the lock of phase 4 through a command or the page. The button on the page cannot move the real FR5.
- Speed, acceleration and joint limits while following. Units, joint order and mapping.
- Names, arguments, units and return codes of all FR5 calls, against both SDK versions.
- A new press is needed after every stop. A pedal driver that reports an error counts as released.
- No model and no replay got past the pedal, the joint limits or the speed limits.
- The program was killed at 18 points while it saved. No earlier episode was lost.
- Requests from other web pages and other computers are refused.
