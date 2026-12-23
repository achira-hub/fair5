# Second safety review of the robot side, 23 December 2026

Four new independent reviewers read the program after the [first review](REVIEW.md) was fixed: the motion core, the drivers, the page with its tests and guides, and recording, replay and models. **All 34 points and the small ones are now fixed, except where a line says otherwise.** Nothing was tried on real robots.

**No reviewer found a way to move the real FR5 past the lock of phase 4.** None of the findings was rated critical. But several fixes of the first review did not work, or only partly. They are marked with their old number, for example "first review B20".

"What it does now" comes with the name of a test, without `test_`. Its file is in brackets, also without `test_`: "(gate)" is `tests/test_gate.py`. The tests go through the same path as the program, because the first review's tests sometimes did not. For example, one of them wrote the firmware version by hand, so nobody noticed that the driver never passed it on.

After the fixes, every test of the main program and of the training part passes. So do all 47 tests on the makers' simulated controllers, with FR5 firmware 3.8.3 and with 3.7.8. Twenty of the new rules were also taken back one at a time in a copy, and a test noticed each of them.

## A. Before the first connection, even without FR5 motion

| | What was wrong | What it does now | Test |
|---|---|---|---|
| A1 | **Closing the page does not stop the test while a second tab is open.** The UR3 stays loose, and later the FR5 goes on. The program opens a browser and prints the address too, so two tabs are likely (first review A2) | Only the tab in which something was pressed last counts. If it is closed, the test stops within about 2 s, whatever other tabs are open | another_open_tab_does_not_keep_the_fr5_moving, the_person_may_go_on_in_another_tab (web) |
| A2 | If the server of the page hangs, nothing stops the test, although page and README promise it. The pedal still works | The test listens for the server itself. After 2 s of silence it stops, and shortly after that it halts the control process | a_server_that_hangs_stops_the_test (web) |
| A3 | "Pedal unplugged" passes although the pedal was not held while the plug was pulled. The dangerous case was then never tried | It counts only if the pedal was seen pressed until the plug came out | a_plug_pulled_from_a_pedal_that_was_not_pressed_proves_nothing (bench) |
| A4 | The example of a pedal driver raises an error that the pedal test and `check` do not catch. Whoever copies it can never pass the daily test | The example raises the right error, and every error of a driver is caught and shown | a_driver_with_an_error_of_its_own_can_pass_the_pedal_test (bench) |
| A5 | The guides say that the program makes the UR3 loose in "Joint by joint" and "Calibration". It only reads there: you hold the freedrive button. Pose 3 must also differ from pose 1, which the guide does not say | The guides say who makes the UR3 loose in each test, and that each pose must differ from both others | read again beside the program |
| A6 | A UR3 that accepts the connection but never answers makes "connecting" wait. The program gives up only later | The UR3 is asked something with a time limit first. Silence is reported after 2 s | a_ur3_that_says_nothing_is_reported_soon (ur3_driver) |

## B. Before the real FR5 moves

| | What was wrong | What it does now | Test |
|---|---|---|---|
| B1 | **A wireless pedal that dies while pressed counts as pressed for ever**, although its driver keeps every rule. The operating system remembers the last state. "Pedal unplugged" passes, because there you pull out the receiver | **No program can notice this.** So the guides and `interfaces.py` say: only a pedal with a cable. The test "Pedal" asks for it, and a pedal by radio fails | a_pedal_by_radio_is_refused (bench) |
| B2 | **A silent pedal also counts as pressed for ever if its driver uses the wrong clock**, for example `time.time()`. This is an easy mistake. With a made-up FR5, it went on following for 3 s until the try ended (first review B2) | A time in the future, or one that is no number, is an error and stops the arm | a_pedal_with_the_wrong_clock_never_counts, a_pedal_that_uses_the_wrong_clock_later_stops_the_arm (process) |
| B3 | **Another FR5 model or firmware is never noticed.** Old results stay valid. The test of this fix wrote the version by hand, so it did not see this (first review B20) | The version goes through every layer. A real robot that tells no version fails "Connections" | an_exchanged_fr5_is_noticed_through_its_real_driver, a_robot_that_does_not_tell_its_version_is_a_failure (gate) |
| B4 | **A failed "Every way to stop" is forgotten** when a setting is changed and then changed back. After two tests without motion, following and recording are open again | A failure counts, whatever the settings were | a_failure_is_not_forgotten_with_the_old_settings, a_stop_that_failed_today_counts_with_all_settings (gate) |
| B5 | **Saving the Settings page can lower the protection of the table without a word**, if you entered a higher box by hand. In the example from 150 to 20 mm | The lowest height is always shown, and saving never lowers it without a word | saving_the_page_never_lowers_the_protection_of_the_table (web) |
| B6 | If the program is stopped inside a cycle, or the computer sleeps, up to three old positions are sent afterwards. If somebody moved the FR5 by up to 5 degrees meanwhile, it jumps back. Very unlikely (first review B8) | The clock is read again just before sending. Sleep is noticed, and nothing is sent afterwards. After servo mode starts, the FR5 must still stand where it stood | a_position_is_not_sent_after_the_computer_hung_in_the_middle_of_a_cycle, nothing_is_sent_after_the_computer_slept, the_fr5_was_moved_while_it_entered_servo_mode (loop) |
| B7 | After a new tool is entered, only the rehearsal must be repeated. The stopping distance was never measured with the tool | The tool belongs to the settings of every motion test | a_new_tool_needs_every_test_with_motion_again (gate) |
| B8 | "All joints" counts slow joints as tested at full speed. In the example J1 had 14 deg/s and the others 3, and all six counted as 20 (first review B4) | Each joint counts only with the speed that it had itself | what_a_movement_counts_for (bench) |
| B9 | **You can get stuck:** if the daily stop test fails once, for example because the UR3 is not switched on yet, a good daily test does not open the FR5 again. Nothing says that the long version is needed | Results of the daily version are marked, and a good one opens the FR5 again | a_robot_that_is_still_off_does_not_spoil_the_stops (web) |
| B10 | A wrong number in the form, or a cable that is not plugged in, counts as a failure and takes back what a joint had passed | If nothing was tried, the result is "skipped" and takes nothing back | a_wrong_number_takes_nothing_back (web) |
| B11 | "Every way to stop" waits for ever after the emergency stop if the FR5 must be enabled again. The page does not say so | The page says that the FR5 must be enabled on its pendant | the_page_says_that_the_fr5_must_be_enabled_again (bench) |
| B12 | Ctrl+Z freezes the program with servo mode still on. Commands stop, but the way out is not taken | Ctrl+Z is treated like Ctrl+C | servo_mode_ends_however_the_program_is_stopped, with SIGTSTP (process) |
| B13 | After following to a joint limit, the next press is often refused because of the noise of the reading. In the example 25 of 40 times | It stops 0.1 degrees before a joint limit, and 0.5 mm before the edge of the box | after_a_joint_limit_every_press_works_again, after_the_edge_of_the_box_every_press_works_again (controller) |
| B14 | The result of a failed test can be lost if the next test starts at once: 5 of 12 | The result is written before the next test may start | no_result_is_lost_when_the_next_test_starts_at_once (web) |
| B15 | The form accepts a negative tool length, which protects the wrong side of the flange. And if a section is written twice in the file, saving drops one | Both are refused, with the reason | a_tool_cannot_reach_into_the_arm, a_section_that_is_there_twice_is_not_thrown_away (web) |
| B16 | An FR5 reading can look fresh after a pause of the program: "6 ms" for 315 ms. The same was fixed for the UR3 today. A longer pause while following is a fault anyway | What waited during a pause of the program gets the time from before the pause | what_waited_while_this_program_hung_is_not_fresh (fr5_status) |
| B17 | An old or failed software upgrade inside the FR5 may refuse every start, with a misleading reason | Only an upgrade that is running refuses a start | an_upgrade_that_has_ended_does_not_refuse_every_start (fr5_driver) |

Small:

- A pause of the computer is no longer blamed on the UR3: hanging_while_the_robots_are_read_is_not_blamed_on_the_ur3 (loop).
- The motion report uses the link lengths of the connected generation of the FR5.
- The page stays fast with many results: many_results_do_not_slow_the_page_down (web).
- A dry run does not count as "Repeat a recording": a_dry_run_is_no_repetition (web).
- **Left as it is:** at 60 deg/s, the limit for the tool sometimes stops a normal movement. The FR5 then slows down smoothly, and you press again. You begin at 5 and 10 deg/s.

## C. Before you record or trust a model

| | What was wrong | What it does now | Test |
|---|---|---|---|
| C1 | **`record` can delete a folder of yours.** If you give it a wrong folder, it removes subfolders with names such as `tmp_clips_1` that hold only `.mp4` or `.txt` files, and only then says that this is no dataset. This came with a fix of today | Nothing is removed from a folder that is no dataset. In a dataset, only the folders are removed that the interrupted save itself has made | a_wrong_folder_loses_nothing, videos_of_a_crash_are_removed (store) |
| C2 | One bad episode blocks the training of the whole dataset, also with `--exclude` | Only the episodes that are used are checked | a_damaged_episode_can_be_left_out (training: prepare) |
| C3 | A healthy gripper is called "stuck" when it holds a wide object, or squeezes harder. A reversed sensor is still missed if the gripper rests less than 1.5 s before and after (first review C3) | A gripper that is told to close may stand still at an object. A reversed one is found from its first movement after a command, also with short rests | a_gripper_that_works_is_never_called_stuck, a_gripper_that_does_not_work_is_named (validate) |
| C4 | **When a model runs, the gripper can open again just after it closed**, and drop the object. It happened in 1 of 3 runs with a noise of 0.05 degrees in the targets, and never without noise. How much a real model trembles is not known | A target that was reached is over. The program never goes back to an older one | the_gripper_never_opens_again_while_the_arm_trembles (run_model) |
| C5 | A gripper that hangs is not noticed in a model run, in `teleop` and in a replay. The model goes on with the old opening (first review C1) | A model run ends the trial after 0.25 s without a new position, as the recorder does. In all programs, a call that takes longer than 5 s is a fault | a_gripper_that_hangs_ends_the_trial (run_model), a_gripper_that_hangs_is_reported_and_never_closed_meanwhile (process) |
| C6 | Ctrl+C at the question "Did it succeed?" leaves no trace of the trial (first review C9) | The trial is kept as "not counted", with the reason | ctrl_c_does_not_hide_a_trial (run_model) |
| C7 | Continuing a recording is refused if only the name of a USB port changed. It is allowed with another gripper type, or from V5.0 over "unknown" to V6.0 (first review C7) | It compares with the last known value of all sessions, also the type of the gripper. Ports and addresses do not matter | another_plug_is_the_same_gripper, another_gripper_is_noticed, an_unknown_fr5_in_between_hides_nothing (store) |
| C8 | Ending `vla-fr5 web` while a long episode is being saved can lose this episode, after about 25 s | The page waits until the episode is saved. **This line also said that the FR5 is stopped first. That was wrong:** the program waited for the save, and only then stopped the arms. It is right since the [third review](REVIEW_3.md), finding 1 | ending_the_page_waits_for_an_episode_that_is_being_saved (web) |
| C9 | One damaged picture of a camera ends the session | It is skipped. Only a second with nothing but damaged pictures is an error | a_damaged_picture_is_only_left_out (camera) |
| C10 | The connection of a gripper can be closed while another thread uses it. This was fixed for cameras only (first review C11) | The last thread that uses the gripper closes it | a_gripper_that_hangs_is_reported_and_never_closed_meanwhile (process) |
| C11 | On Linux, the camera setting "one buffer" may halve the picture rate. Not proven | Two buffers, and `buffers` can be set in the options of a camera. **Whether one buffer really halved the rate is still not proven.** The test "Cameras" and `check` measure the rate on your computer | linux_gets_more_than_one_buffer (camera) |

Small:

- `check-model` asks for 80% right with an open gripper, and 80% with a closed one: a_model_that_never_closes_the_gripper_is_not_usable (remote_model).
- Ticks belong to a recording and not to its name: ticks_belong_to_a_recording_and_not_to_its_name (validate).
- A replay says so if the recording does not tell the generation of the FR5: an_unknown_fr5_is_said_and_not_passed_over (replay).
- The check of the delay accepts an arm that hardly moves and stands a little beside its command. Copied and swapped values are still refused: an_arm_that_stands_beside_its_command_is_not_too_fast (validate).
- A winner is named only after an exact test. Tried with equal models in nine situations, 4,000 times each: a false winner appeared in at most 3.3%. With 5 models and 4 tasks it was 23% before: equal_models_seldom_get_a_winner (results).
- Options in another order are the same options: options_in_another_order_are_the_same (results).
- An old dataset still cannot be continued, and the message now names the right reason: an_old_recording_says_why_it_cannot_be_continued (store).
- A folder without write permission is explained: a_folder_that_may_not_be_written_is_explained (store).
- Without a gripper sensor, the recorded state is the command of one step before, as a model sees it later: without_a_sensor_the_command_is_never_its_own_state (recorder).
- Found while fixing: the training checked for copied values only in the whole dataset. One copied episode among good ones got through. Now each episode is checked.
- **Known, and left as it is:** if the program starts while the gripper already holds something wide, the command until its first use is a guess. `validate` then refuses that episode. Open the gripper once before you record.

## What the reviewers found right

- The lock of phase 4, tried with six driver names and four commands.
- The limiter and the last check before sending agreed in 216,000 cycles with odd settings.
- Names, arguments, units, return codes and packet fields of all FR5 calls, for SDK 3.7.8 and 3.8.3.
- The new age of a UR3 reading, with the real library and a made-up robot.
- Commands from before a pulled cable are thrown away.
- Killing the server of the page ends every test within 0.4 s.
- The order of tests in the guides has no dead end at the normal speed, except B9 and B11.
- The formulas for success rates agree with independent calculations.
- Another model cannot slip in after the check.

## What only the real robots can show

- Whether a real UR3 (CB3) reports hand-guiding in the same way as the simulated one. The maker documents this signal only for the Teach button. If it does not, every start of hand-guiding ends after 1 s. **Hold the arm then too.**
- What the FR5 reports at rest, after an emergency stop, and after servo mode. A surprise there would refuse a start, not move the arm.
- Noise of the real joint readings against the limits of the tests.
