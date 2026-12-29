# Sixth review, by another AI model, 27 December 2026

After the [fifth review](REVIEW_5.md), the same AI model of another maker (OpenAI Codex, GPT-6) got the new text in [REVIEW_PROMPT.md](REVIEW_PROMPT.md). Its task was to find out whether the repairs of the fifth review hold. It worked in a copy, with made-up robots only, and changed nothing. It reported 19 points.

We repeated the experiment for every point before we changed anything. **13 were right as written. 5 were partly right** (4, 6, 8, 13 and 14, explained below). **One does not hold for the copy on GitHub** (19). The other 18 are repaired.

**Ten repairs of the fifth review did not hold completely.** They are listed at the [end](#claims-of-the-fifth-review-that-were-wrong).

After the repairs, all 1262 tests of the main program and all 111 of the training part pass. So do all 48 tests on the makers' simulated controllers, with FR5 firmware 3.7.8 and with 3.8.3. They were run in parts, and the parts that a late change concerned were run again. Then 53 rules from these repairs were taken out of a copy, one at a time. The tests did not notice four of them at first. They have tests now, and every one is noticed. Nothing was tried on real robots.

**This program is not ready to move a real FR5 near people, and software alone cannot make it so.** See [what no software can replace](REVIEW_5.md#what-no-software-can-replace), and the stricter list in [First motion](FIRST_MOTION.md#what-must-be-ready).

"Test" names a test without `test_`. Its file is in brackets, also without `test_`.

## What could move an arm

| | What was wrong | What it does now | Test |
|---|---|---|---|
| 1 | **A late click for one test could start the next one.** The checklist of the first test was confirmed, but the connection was slow. Meanwhile, the first test had ended, and somebody had started one that makes the UR3 loose. Both count their questions from 1, so the old answer fitted | Every test has a number of its own, and an answer has to name it, together with the question that is open now. Everything else is refused, and does not make the old tab the one that keeps the test going. **Stop the test** works from everywhere, as before | a_late_answer_to_the_test_before_starts_nothing (web) |
| 2 | **A short release of the pedal could be missed.** The program noticed only whether the pedal was up when it looked. A release between two looks did not stop the FR5, and after a long gap in the answers an old press could count again | Every release is counted, however short. It stops the FR5, and only a new press starts it. After a gap, the pedal has to be seen released once more | no_release_is_ever_missed, a_new_press_after_a_short_release_goes_on (loop), the tests of the pedal (process) |
| 3 | **The FR5 could start although a joint was 12 degrees away.** At most 3 are allowed. But while the FR5 enters servo mode, the hand can go on. The fifth review had us look at the pedal and the data once more after that, but not at the angle | The angles, the limits and the way are checked once more after servo mode has begun. If something does not fit, servo mode is left without any command | the_hand_goes_on_while_the_fr5_enters_servo_mode (loop) |
| 4 | **Ctrl+C, Ctrl+Z or `kill` did not stop the FR5 if the terminal was blocked,** for example paused with Ctrl+S. The program waited until it could write. *Partly right: a typed Ctrl+C worked in our repetition, because the terminal lets go then. `kill` did not* | The signal stops the control process directly. And the control process stops the FR5 by itself if the rest of the program has not looked at it for 1 s | a_terminal_that_hangs_keeps_no_fr5_moving, a_thread_that_looks_does_not_count (process), a_program_that_no_longer_looks_stops_the_fr5 (loop) |
| 6 | **A late answer of the model could close the gripper after the pedal had been released.** *Partly right: LeRobot's own connection answers in less than 1 ms, so the gap is tiny there. With a slow model of your own, it is not* | The thread of the gripper looks at the newest state. Without a held pedal and a running trial, the gripper stays as it is | an_answer_that_comes_after_the_pedal_was_released_moves_no_gripper, the_gripper_stays_as_it_is_once_the_pedal_is_released (run_model) |
| 11 | **The program could say that the UR3 is stiff without knowing it.** If the line broke at the last moment, "no connection" counted as "not loose" | Only a new packet counts, in which the UR3 itself says that it is stiff. Everything else tells you to keep holding it. An error of the library alone does not, if the UR3 confirms it afterwards | only_a_new_word_of_the_ur3_proves_that_it_is_stiff, a_failed_call_does_not_matter_once_the_ur3_says_that_it_is_stiff (ur3_driver) |
| 12 | If the question for the weight failed, it looked like an old UR3 that does not know its weight, and the UR3 could become loose | Only the UR3's own answer "I do not have this value" counts as unknown. Every other failure is an error, before the UR3 becomes loose | a_ur3_that_cannot_be_asked_for_its_weight_does_not_become_loose, an_old_ur3_without_this_value_says_so (ur3_lines) |

## Which test has to be passed before what

| | What was wrong | What it does now | Test |
|---|---|---|---|
| 5 | **With a stand-in for the FR5, a real UR3 became loose without any test, and a real gripper moved without `--enable-motion`.** The rules looked only at the FR5 | Each real device keeps its own rules. The program says which devices are only made up, and asks you to take your fingers out of a real gripper | a_stand_in_for_the_fr5_makes_no_real_ur3_loose_too_early, no_real_gripper_moves_without_the_word_for_motion, settings_that_are_partly_made_up_say_so (gate) |
| 7 | **A. Somebody pressed Stop because something was wrong, and the older pass went on counting. B. A test that had begun before the hardware was exchanged counted for the new hardware** | A. If an arm was moving already, the test has to be done again. For the stops, this holds for everything that was not finished. B. Such a test counts for nothing | a_test_that_was_stopped_while_the_fr5_moved_has_to_be_done_again, a_rehearsal_that_was_stopped_opens_no_motion, stops_that_were_stopped_early_count_only_as_far_as_they_got, a_test_that_began_before_an_exchange_says_nothing_about_the_new_one (gate) |
| 9 | **Every way to stop was tried at 5 degrees per second, and then 60 was allowed.** The page did not even accept more than 10 for this test, although the guide asked for it. Nor did it look at how fast the joint really was | Following needs every way to stop at the same speed. What counts is the slowest of the five stops, measured at the FR5. All joints follow together only after each one did by itself | what_follows_the_ur3_is_no_faster_than_the_stops_that_were_tried, all_joints_follow_only_after_each_one_did_by_itself (gate), a_stop_counts_only_for_the_speed_that_was_really_stopped (bench) |
| 10 | A model at an open address was refused only if its driver had the name `lerobot`. The same driver under its long name was allowed. And the program connected before it looked | The class of the driver counts, also one that is built on it. It is checked before the connection. The training computer no longer shows a command that makes an open server look private | the_address_counts_whatever_the_model_is_called (gate), an_open_address_is_refused_before_anybody_there_is_asked (run_model), a_server_that_others_can_use_never_looks_private_on_the_robot (training: easy) |

## Guides, hardware list and calibration

| | What was wrong | What it does now | Test |
|---|---|---|---|
| 8 | **The guide said to subtract "the length of the tool" from the height of the flange.** For a bent tool, this gives a wrong lowest height, and its tip could go below the table. *Partly right: for a tool that points straight out, the way was correct, and the calculation in the program always was* | The guide says which of the three numbers to subtract, and asks for a second pose. The checklist also says how much lower the program lets the tip go | the_first_movement_asks_to_measure_the_tool (bench) |
| 9 | **The list for the hardware team was too weak.** A line on the floor stood beside a fence as if it were as good. "Enabling switch or stop" are two different things. The stopping distance was needed before the first movement, but measured after it. The pedal could need 0.1 s, which is all the time that it has | The [guide](FIRST_MOTION.md#what-must-be-ready) and page 3 of the [brief overview](overview/FR5_overview_brief.pdf) say it as it is. The guide no longer says that 250 mm per second is right near people, and that a stop comes "within a moment" where nobody has measured it. The first line of the checklist asks for a second person | read by a person |
| 13 | **A. If somebody makes the same mistake in every pose, a wrong calibration is saved. B. The fourth pose could ask for 185 degrees, with a limit of 175.** *Partly right: A cannot be found by eye, whatever the page asks for* | A. The guide says so, and the FR5 follows with one joint at a time before it may follow with all, see 9. B. Every pose can be reached by both arms, whichever way a joint turns. If pose 1 leaves no room for that, the page says so | both_arms_can_reach_every_calibration_pose (bench) |

## Recordings, training and results

| | What was wrong | What it does now | Test |
|---|---|---|---|
| 14 | **Three places could still delete something of yours:** a file with the name of the lock was emptied, a folder like `tmp12345678` with your films was removed after a crash, and so was a folder with the name of an unfinished training copy. *Partly right: a picture that has exactly the name and place of a recorded one is still replaced. The recording itself has to write there* | The lock is opened without emptying it. Only files with LeRobot's own names are removed. An unfinished copy has a mark, and a folder without it is refused | a_file_that_has_the_name_of_the_lock_is_not_emptied, videos_of_a_crash_are_removed (store), only_its_own_unfinished_copy_is_removed (training: prepare) |
| 15 | A tool could grow by 5 mm from session to session, and nobody heard of it. "Nothing is mounted" counted as "not known" | Every session is compared with the first one. No tool is a tool of length 0 | a_tool_cannot_grow_a_little_every_day, another_tool_cannot_continue_a_dataset (store) |
| 16 | A checkpoint that the program itself had set aside as incomplete could be served by its new name. In a copy of a run without links, every incomplete one could | Both are refused. The file of the weights is also checked: it says itself how long it has to be | half_a_checkpoint_is_no_model_wherever_it_lies, weights_that_were_not_copied_to_the_end_are_no_model (training: easy) |
| 17 | If the list of the episodes that you left out was damaged, it counted as empty, and the bad episodes went into the training | It is an error, on the page and in the training. Nothing overwrites the file | ticks_that_cannot_be_read_stop_the_preparation (training: prepare), ticks_that_cannot_be_read_are_not_forgotten (validate) |
| 18 | "At most 5%" was wrong once more. If ten trials with one model and ten with the other take turns, two equal models got a winner in 5.1% of the cases. We found worse: somebody who always chooses the next model by hand could reach 9.5% | The limit for one look is 0.35% in place of 0.8%. That gives at most 5% **for every order,** also a chosen one. It is calculated for one task, without any chance | no_order_of_the_trials_makes_a_winner_out_of_equal_models (results) |

**19. "Old commits hold private e-mail addresses."** This holds only for the folder on the owner's computer, where a backup keeps five old commits. We looked: GitHub has only the branch `main`, and no commit in it holds a private address.

## Claims of the fifth review that were wrong

They are corrected here, and marked there:

- **6 and 13:** a pass was said to count only if nothing newer spoke against it. A test that was stopped, one from before an exchange, and the speed of the stops were missing. See 7 and 9.
- **1:** "everything is looked at once more". The angle was missing. See 3.
- **10:** "it is asked until it says itself that it is stiff". A broken line was enough. See 11.
- **11:** "the weight is compared once more". Not if the question failed, and not beside a stand-in for the FR5. See 5 and 12.
- **16:** "it removes only files with exactly the names that a recording gives them". Not everywhere. See 14.
- **19:** "calculated for every possible course". It was calculated for models that take turns one by one. See 18.
- **20, 21 and 22:** see 17, 16 and 10.
