# Fourth review, by five helpers of the same AI model, 26 December 2026

After the [first](REVIEW.md), [second](REVIEW_2.md) and [third review](REVIEW_3.md), and after the calibration had got its pictures, five separate runs of the AI model that writes this program read it again. Each had one area: the control loop, the robot drivers, the tests on the page, the page itself, and recordings with training. They tried what they claimed with small scripts, on made-up robots only. They reported 38 points: 4 high, 17 medium and 17 low. **All 38 are answered below.** Nothing was tried on real robots.

**The worst one was new:** the picture of the third calibration pose made the page refuse the right answer for a joint that turns the other way, and accept the wrong one. Whoever has calibrated with the version of 25 December 2026 has to calibrate again.

After the repairs, all 1056 tests of the main program and all 98 of the training part pass. So do all 48 tests on the makers' simulated controllers, with FR5 firmware 3.7.8 and with 3.8.3. 39 of the new rules were also taken back one at a time in a copy, and the tests noticed every one.

**One simulated test did not pass every time.** In the complete run with 3.8.3, following the UR3 ended early with "This computer could not keep up with the control rate." The program stopped the FR5, as it should. The same test then passed six times out of six, without one late cycle. What delayed the Mac in that moment is not known. The repairs are not the reason: the version before them needs just as long for each cycle, 1.4 to 2.1 ms of 8 ms, against 1.3 to 2.2 ms now. The robot computer has to show this for itself, see [SIMULATION.md](SIMULATION.md).

Two tests of the program itself failed now and then, and were wrong themselves: one ended a trial at exactly the second that it takes to measure the pace, and one stopped reading the terminal before the program had ended.

"Test" names a test without `test_`. Its file is in brackets, also without `test_`.

## Before the arms are touched

| | What was wrong | What it does now | Test |
|---|---|---|---|
| 1, high | **A calibration could save a wrong direction as "right".** If a joint of the FR5 turns the other way, the page asked for more movement until the person copied the picture | The page never sends you away in pose 3 because of the FR5. Pose 3 avoids angles at which a wrong direction looks right. "Compare" shows how the FR5 should look, and never how it stands. A wrong direction is named | whoever_says_yes_by_habit_gets_no_wrong_direction_saved, a_last_pose_that_would_show_nothing_is_not_taken (bench) |
| 2, high | **The second half of a double click answered the next question.** In "Every way to stop", that was "I hold the UR3", and the arm became loose | A new question takes no answer for 0.7 s, and its buttons are grey for that time | the_second_half_of_a_double_click_answers_nothing (web) |
| 3 | "Connections" said ok although the UR3 and the settings had different weights. The arm would sink in the rehearsal | It fails above 0.1 kg of difference. The rehearsal shows the weight before the arm becomes loose | the_weight_on_the_ur3_must_be_the_same_in_both_places (check) |
| 4 | After the cable of the UR3 was pulled, the program hung for 13 s and blamed the FR5 | It ends within about 3 s and names the UR3 | a_lost_ur3_ends_the_program_soon_and_gets_the_blame (ur3_lines) |
| 5 | A UR3 with closed brakes or an open stop gave a message that did not help | It is named, with what to do on the pendant, before anything starts on the UR3 | a_ur3_with_closed_brakes_is_named_before_anything_starts_on_it (ur3_lines) |
| 6 | For an FR5 with firmware outside 3.7.6 to 3.9.4, the program recommended an SDK that would not work either | It says not to update anything, and to ask first | nobody_is_told_to_fetch_an_sdk_that_would_not_work_either (fr5_driver) |
| 7, low | If the FR5 was not there, a program stayed on the UR3 | It is ended | no_program_stays_on_the_ur3_if_the_fr5_is_not_there (ur3_lines) |
| 8, low | A camera that repeats one picture passed "Connections" | It fails | a_camera_that_repeats_one_picture_fails (check) |
| 9 | The ring marked the wrong joint for J2 and J3. The arrow was right | It is around the axis of the joint | looked at in the browser |
| 10 | "Compare" drew an FR5 that did not stand like that | See 1 | calibration_shows_every_stage (bench) |
| 11 | "The bases look in different directions" saved small mistakes of the eye in every joint | It changes only joint 1 | different_angles_of_the_bases_change_only_joint_1 (check) |
| 12, low | The arrow could lead J1 of the FR5 past its limit | Both arms can reach every pose | the_arrow_never_leads_the_fr5_past_its_limit (bench) |
| 13, low | After more than half a turn, the UR3 was sent the long way round | It takes the short way | the_first_pose_takes_the_short_way (bench) |

## Before the real FR5 moves

| | What was wrong | What it does now | Test |
|---|---|---|---|
| 14, high | **A failed test of the stops could vanish**, and the older passed one counted again. This happened if the page was ended too early, if the test hung, or if the file could not be written | A line that counts as failed is written **before** each test, and the result replaces it. If that line cannot be written, the test does not start. If the result cannot be written, the page says so | ending_the_page_at_once_does_not_lose_a_failure, a_result_that_never_arrives_counts_as_failed, a_result_that_cannot_be_written_counts_as_failed (web) |
| 15, high | **A tool length of `0.15` was accepted for 150 mm**, and so was a number in the wrong field. The table protection then let the tip 129 mm below its limit | Metres, a missing length and a height that the arm cannot reach are refused, on the page and in the file. "One joint by itself" asks you to measure the height of the tip with a ruler | half_a_tool_is_not_saved (web), the tests of unsafe settings (config), the_first_movement_asks_to_measure_the_tool (bench) |
| 16 | "One joint by itself" could also move other joints by up to 3 degrees, if somebody had moved the FR5 during the checklist | Only the tested joint can move, and the test ends if the FR5 stands elsewhere than before the checklist | only_the_tested_joint_can_move, an_fr5_that_was_moved_during_the_checklist_does_not_start (bench) |
| 17 | Two pictures showed old data of a robot as if they were live | The arm is pale, and its name says "no new data" | the_picture_is_live_while_the_arms_are_lined_up, an_fr5_that_is_lost_while_it_follows_is_shown_as_lost (bench) |
| 18 | Step 7 of the motion guide was twice as fast as it said, and then went no further | The page suggests 5 degrees per second there. The order of the guide is tested with the speeds that the page suggests | the_order_in_the_guide_works_with_the_speeds_that_the_page_suggests (gate) |
| 19, low | Three tests did not say how fast the FR5 would move | Every movement says it first | every_movement_says_first_how_fast_it_will_be (bench), a_repetition_says_first_how_fast_it_will_be (bench_data) |
| 20, low | The rehearsal counted a stop although the UR3 stood still | It counts only if the UR3 was moving | a_stop_counts_in_the_rehearsal_only_if_the_ur3_was_moving (bench) |
| 21, low | The second command could come late if writing down the first one took long | Its time is counted from the first one | the_second_command_comes_in_time (loop) |
| 22, low | A pedal that was released at this very moment could count as held for one step | It does not | a_pedal_that_is_seen_released_at_this_very_moment_does_not_count_as_held (process) |
| 23, low | A driver that never answers could not be ended from the page, and went on after the page had ended | It is ended 15 s after **Stop the test**, and when the page has gone. Never while a recording is being saved | a_test_that_hangs_for_ever_is_ended_and_the_next_can_start (web) |

While these were being repaired, one more thing came up: pulling the wrong cable could count as the emergency stop. The page now asks what you did if it cannot tell the two apart: what_else_stops_the_fr5_is_no_emergency_stop (bench).

## Models and training

| | What was wrong | What it does now | Test |
|---|---|---|---|
| 24 | A trial counted although slow cameras had made the model too slow | The trial ends above 10% of difference over 3 s. Above 5% over the whole trial, it does not count | a_slow_camera_ends_the_trial_and_it_does_not_count, the_pace_of_the_model_is_measured (run_model) |
| 25 | Recording with 10 pictures a second or fewer was accepted, but no model can run properly like that | 15 to 60 are accepted | the tests of unsafe settings (config) |
| 26 | A checkpoint that was cut off while it was being saved blocked the training, or an older model was used unnoticed | Only finished checkpoints count. The others are moved aside when the training goes on, and the program says so | a_checkpoint_that_was_cut_off_is_no_model (training: easy) |
| 27 | A winner was named although settings such as the acceleration had differed | Every setting that matters is kept with each trial and compared. *(The cameras and the gripper were missing. See number 18 of the [fifth review](REVIEW_5.md))* | any_other_setting_makes_a_comparison_unfair (results), every_setting_that_matters_is_kept_with_a_trial (run_model) |
| 28 | "Go slower" could not help a slow model, because the test before the trials failed at full speed | "Answers of the model" has the same choice. A model that was in time only at a lower speed is refused at a higher one | a_model_that_answers_in_time_only_when_slow_stays_slow (gate) |
| 29, low | The left arrow key threw a recording away, and F2 ended the program | Special keys do nothing | a_special_key_does_nothing, a_special_key_that_arrives_in_pieces_does_nothing (record) |
| 30, low | `validate` did not look at the age of the readings of the FR5 and the gripper | It does | old_readings_are_noticed (validate) |
| 31, low | A damaged line in the results of the trials vanished without a word | It is counted and named | trials_that_cannot_be_read_are_named (results) |
| 32, low | The training said nothing about episodes that somebody had left out on the page | The ticks are kept inside the recording, and the training warns if one is missing in `--exclude` | episodes_that_were_left_out_on_the_page_are_not_forgotten (training: prepare) |

## Other users of the same computer

| | What was wrong | What it does now | Test |
|---|---|---|---|
| 33 | **On the robot computer, another user could answer in place of the model.** The third review had closed only the side of the GPU computer. The pedal and all limits went on working | The tunnel ends in a file in `~/.vla-fr5`, which only you can enter, and at no port. A folder that others can enter is refused | the_model_is_reached_through_a_file_of_ones_own, a_folder_that_others_can_enter_is_not_used (remote_model), the_tunnel_command_leads_through_the_login_computer (training: easy) |
| 34 | The page's key also went to every other program on 127.0.0.1 that the browser opened | A second key is needed for every button. No other port can read it. **Stop the test** goes on working without it. *(It could still be had in exchange for the cookie. See the [fifth review](REVIEW_5.md#found-afterwards))* | a_button_needs_a_key_that_no_other_port_can_read (web) |
| 35, low | Many slow connections could lock you out of the page | At most 64 without the key, each for at most 10 s. This corrects the answer to number 7 of the third review | strangers_cannot_fill_the_page_up (web) |
| 36, low | The page stayed empty if its first request failed | It shows the reason | looked at in the browser |
| 37, low | The part that sends to the page could end unnoticed | The test stops and counts as failed | a_picture_that_is_none_does_not_silence_the_test (web) |
| 38, low | The tool that builds this package had no fixed version. The third review had said that all have one | It has one, and so has everything that it needs. The GPU computer also checks their checksums | what_builds_the_packages_has_a_fixed_version_too (training: easy) |

If you have saved your settings on the page before, look at the address of the model there. It must now be `private`.

## What only the real robots can show

- **Which of the FR5's versions the program reads.** The description of the SDK gives them another order than the program found on the simulated controller. Compare all of them with the pendant.
- Whether the UR3 keeps the weight that the rehearsal gave it. Read it on the pendant before and after.
- Whether `Connections` finds the flange of your FR5 within 3 mm of the place where its own controller sees it. A calibrated arm may differ, and is then refused.
- Whether the pendant of the FR5 can end servo mode after this program was killed.
- Whether a real `ssh` makes the file at your university. It was tried with a relay in its place.
