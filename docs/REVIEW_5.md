# Fifth review, by another AI model, 27 December 2026

After the [first](REVIEW.md), [second](REVIEW_2.md), [third](REVIEW_3.md) and [fourth review](REVIEW_4.md), an AI model of another maker (OpenAI Codex, GPT-6) got the text in [REVIEW_PROMPT.md](REVIEW_PROMPT.md) and read the whole project. It worked in a copy, with made-up robots only, and changed nothing. It reported 24 points.

We repeated the experiment for every point before we changed anything. **All 24 results came out as reported.** 19 were right as written. 5 were partly right (1, 7, 13, 22 and 23, explained below). None was wrong. 22 are repaired in the program. One needs a GPU (23), and one was about the copy on GitHub (24).

After the repairs, all 1167 tests of the main program and all 100 of the training part pass. So do all 48 tests on the makers' simulated controllers, with FR5 firmware 3.7.8 and with 3.8.3. 48 of the new rules were also taken back one at a time in a copy, and the tests noticed every one. Nothing was tried on real robots.

**This program is not ready to move a real FR5 near people, and software alone cannot make it so.** The reviewer is right about that, see [what no software can replace](#what-no-software-can-replace).

**Later we found that not all of this holds.** The [sixth review](REVIEW_6.md#claims-of-the-fifth-review-that-were-wrong) showed that the repairs 1, 6, 10, 11, 13, 16, 19, 20, 21 and 22 were not complete. What is written about them below is what we believed then. They are repaired now.

"Test" names a test without `test_`. Its file is in brackets, also without `test_`.

## What could move the FR5

| | What was wrong | What it does now | Test |
|---|---|---|---|
| 1 | **The FR5 could begin to move with an old press.** A press counts only if it is new, but the program looked at the pedal, the UR3 and the end of the program before it entered servo mode, and not again after it. Entering takes a moment. *Partly right: with a model, nothing moved in our repetition, because its first target is where the FR5 stands* | After it has entered servo mode, everything is looked at once more, the pedal last. If something has changed, servo mode is left without any command | nobody_wants_to_move_any_more_when_servo_mode_is_ready, what_the_fr5_follows_is_lost_while_it_enters_servo_mode (loop) |
| 2 | **When a trial ended, the FR5 went on to the last target of the model** as long as the pedal was held. We measured 1.1 to 1.2 degrees. Up to 8 were possible | The end of a trial brakes the FR5 at once. Every trial needs a new press after its start | the_end_of_a_trial_stops_the_fr5_although_the_pedal_is_held (run_model), without_a_wish_the_fr5_brakes_and_needs_a_new_press (controller) |
| 3 | The first picture of a trial could be old. The rule for old pictures began only with the second one | It counts from the first one. Without a fresh picture, the FR5 does not start | the_first_picture_of_a_trial_must_be_fresh_too (run_model) |
| 4 | The table was protected only from the commanded position. If the FR5 was somewhere else, nobody noticed that its tool was too low | The measured tool is looked at too. More than 5 mm outside stops the FR5 | the_measured_tool_counts_too_and_not_only_the_command (controller) |
| 8 | If the answer to a position was lost, the same position was sent again, although the first one may have arrived. The FR5 would carry out both, one after the other | A position is never sent twice. The FR5 is stopped. A stop may be sent again | a_position_is_never_sent_twice_because_its_answer_was_lost, a_stop_is_sent_again_if_its_answer_was_lost (fr5_driver) |

## Which test has to be passed before what

| | What was wrong | What it does now | Test |
|---|---|---|---|
| 5 | "All joints" on the page asked for permission only for the joints in `motion.joints`, but moved all six | One rule says what "all" means, for the permission, the movement and the history | all_joints_are_six_joints_whatever_the_settings_say (gate) |
| 6 | If the test of the stops broke off, passes from the same morning went on counting for the stops that it had not reached. If two runs overlapped, an older one could overrule a newer failure | A broken-off test takes back everything that it did not reach. A pass counts from when its test began, and a failure from when it was found | a_daily_test_that_broke_off_takes_back_what_it_did_not_reach, an_older_run_that_ends_later_overrules_nothing (gate) |
| 11 | **The UR3 could become loose before its weight, its connection and the calibration had been tested.** Only the page asked for this order, and it could be passed by. A weight that is no number counted as right | The server, the test itself and `vla-fr5 teleop` refuse. The weight of the UR3 is compared once more just before it becomes loose | the_ur3_becomes_loose_only_after_the_setup (gate), the_ur3_does_not_become_loose_with_another_weight (ur3_lines) |
| 12 | A model that answers in time only at a lower speed was allowed at full speed, because the page did not write the speed down | It is written down. If the speed is unknown, the test has to be done again | the_speed_that_a_model_was_tested_for_is_written_down (web), an_unknown_speed_of_the_answers_opens_no_trial (gate) |
| 13 | The guide says 5 degrees per second for the first movement, but 10 was allowed. "Every way to stop" did not care how fast joint 6 had been tested. *Partly right: the page suggested 5, so it needed a wrong entry* | 5 is the most, the first time in each test. "Every way to stop" is at most twice as fast as what joint 6 has passed | a_speed_is_raised_in_steps, every_way_to_stop_is_no_faster_than_what_j6_has_passed (gate) |

## Tests on the page that could pass with bad hardware

| | What was wrong | What it does now | Test |
|---|---|---|---|
| 7 | **If the two bases look in different directions, a wrong direction of joint 1 could be saved as right.** There is one angle at which it does not show, and nobody knows where it is. *Partly right: only with that tick, and only near that one angle* | A fourth pose, in which only joint 1 turns. A wrong direction cannot look right in both | a_turned_base_hides_no_wrong_direction_of_joint_1, the_fourth_pose_turns_only_joint_1 (bench) |
| 9 | A driver of a pedal that gives the text `"0"`, `-1` or "not a number" counted as pressed. The test of the unplugged pedal passed although the foot had left the pedal just before | Only `True` and `False` are accepted. The page asks where your foot was if the pedal seemed released before it was gone | only_true_and_false_say_whether_the_pedal_is_pressed (process), a_pedal_that_seems_released_while_its_plug_comes_out (bench) |
| 10 | **The program said that the UR3 had locked itself, without knowing it.** If the UR3 was silent or refused, it could still be loose | It is asked until it says itself that it is stiff. If it does not, you are told to keep holding it | an_arm_that_may_still_be_loose_is_never_called_locked (ur3_driver) |
| 14 | Closed brakes, a protective stop or an open door passed as "UR3 emergency stop". On the FR5, a stop at its safety inputs did | Only the emergency stop counts, as the robot itself reports it. Something else fails the test and is named | another_kind_of_stop_is_no_emergency_stop (bench), only_the_emergency_stop_counts_as_one (ur3_driver), a_door_is_no_emergency_stop (fr5_driver) |
| 15 | A tool of `[12, 0, 0.15]` or `[0, 0, 10000]` was accepted | Each number is 0 or at least 1 mm, the tool reaches out by at least 10 mm, and it is at most 500 mm long | the tests of unsafe settings (config) |

## Recordings, results and training

| | What was wrong | What it does now | Test |
|---|---|---|---|
| 16 | **`record` could delete your own files.** In a dataset without a saved episode, everything in the folder `images` was removed, also pictures that were yours. After a crash, so was every new file in the folders of the dataset | It removes only files with exactly the names that a recording gives them. A list of a half-finished save that is not from this program is refused | what_somebody_puts_in_a_dataset_is_never_deleted, an_undo_removes_only_what_a_recording_makes, a_list_that_is_not_ours_removes_nothing (store) |
| 17 | A camera with the name `leader`, `follower`, `command` or `gripper` wrote its age over that of the robot | These names are refused | a_camera_never_takes_the_place_of_another_field (config) |
| 18 | A dataset could be continued with another camera or tool, and results did not keep which camera, tool and gripper there was. **Our test for this proved nothing**: it compared the program with itself | Both are noticed. The new test goes through every setting there is, with a list that a person has written | another_camera_or_tool_is_noticed (store), a_change_of_any_setting_shows_in_a_trial (run_model) |
| 19 | "At most 5%" was wrong. Whoever looks after every trial, up to 100 with each model, found a winner between two equal models in 5.8% of the cases | The limit for one look is 0.8% in place of 1%. That gives 4.7%, calculated for every possible course | looking_after_every_single_trial_stays_below_5_percent (results) |
| 20 | An episode that somebody left out on the page after the first start was used again, without a word | The training warns at every start | a_copy_that_is_used_again_does_not_hide_them_either (training: prepare), a_mark_that_came_after_the_first_start_is_not_kept_quiet (training: easy) |
| 21 | A checkpoint that was cut off while it was being saved could still be served, if its own path was given | It is refused | a_checkpoint_that_was_cut_off_is_no_model (training: easy) |
| 22 | A model could move the FR5 from an address that others can use too. *Partly right: it was not the default, and the program gave a warning* | With a real FR5, only the address `private` is accepted | a_model_at_an_open_address_never_moves_a_real_fr5 (gate) |

## The last two

**23. The packages for the GPU computer have never run on a GPU.** This is right, and only the A100 can change it. *One part is not a fault of ours:* PyTorch 2.7.1, which is installed for an old driver (`cu118`), has a [known hole](https://github.com/advisories/GHSA-63cw-57p8-fm3p) (CVE-2026-24747), and no newer version exists for that driver. A checkpoint that was made to attack can run code there. The [training guide](../training/README.md#setting-up) now says to load only your own checkpoints.

**24. The copy on GitHub was older.** At the time of the review it held neither these repairs nor those of the fourth review. They were put there together with this file. **Nobody should calibrate or connect a robot with a copy in which this file is missing.** Whoever has an older copy needs `git pull` first.

## Found afterwards

An automatic security check of the finished repairs found one more. The page has one key in its address and another one for the buttons (number 34 of the [fourth review](REVIEW_4.md)). But the cookie held the same key as the address, and the browser shows a cookie to every program on 127.0.0.1 that it visits. **So such a program could trade the cookie for the button key**, and then press buttons. We repeated it: it worked. The cookie now has a key of its own, which opens nothing else: whoever_sees_the_cookie_gets_no_other_key (web). The pedal, the limits and the lock on real motion were never affected.

## Three claims of ours that were wrong

- The [third review](REVIEW_3.md) said that a winner between two equal models appears in fewer than 5% of all cases. It was 5.8%, see 19.
- The [fourth review](REVIEW_4.md) said that every setting that matters is kept with each trial. The tool was, but the cameras and the gripper were not, see 18.
- The fourth review said that no other port can read the key for the buttons. It could not read it, but it could get it, see above.

## What no software can replace

This program runs on an ordinary computer. Nothing in it is a safety function in the sense of ISO 10218, ISO 13849 or IEC 60204-1: not the pedal, not the stops, not the limits. Before the real FR5 moves, somebody who is responsible for machine safety at your place has to look at these:

- A fence, a light curtain or a marked distance that keeps people out of its reach.
- An enabling switch or stop that is wired directly to the FR5's controller, and works without this computer.
- Both emergency stops, tested.
- The stopping distance at the speed that will be used, measured on the real FR5.

They are now at the top of the list in [First motion](FIRST_MOTION.md#what-must-be-ready). The lock on real motion stays until Phase 4 is approved.
