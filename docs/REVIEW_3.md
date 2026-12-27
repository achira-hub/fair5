# Third review, by another AI model, 24 December 2026

Another AI model read and tried the whole program with [this task](REVIEW_PROMPT.md), after the [first](REVIEW.md) and the [second review](REVIEW_2.md) were fixed. It reported 20 findings. Each one was then tried again before anything was changed: 13 were right as written, and 7 only partly. **All 20 are answered below.** Nothing was tried on real robots.

**It found no way to move the real FR5 past the lock of phase 4.** The worst finding, number 1, was a fault that the second review had called fixed.

After the fixes, all 955 tests of the main program and all 95 of the training part pass. So do all 48 tests on the makers' simulated controllers, with FR5 firmware 3.8.3 and with 3.7.8. 39 of the new rules were also taken back one at a time in a copy. The tests noticed 37 of them. The other two make no difference that anybody could see.

**The simulated controllers also found a mistake in the first version of these fixes:** the new check of the robots (4) refused every movement that comes from the program and not from the UR3, such as "One joint by itself" and `replay`.

"Test" names a test without `test_`. Its file is in brackets, also without `test_`.

## Before the real FR5 moves

| | What was wrong | What it does now | Test |
|---|---|---|---|
| 1 | **`record` stopped the arms only after the last episode was saved.** Until then the FR5 still followed the pedal, and the UR3 stayed loose. Releasing the pedal did stop the FR5 | Both arms stop first, then the cameras. Only then does the program wait for the save, and it says so | the_arms_stop_before_the_program_waits_for_a_save (record) |
| 4 | **Another FR5 could move on the test results of the first one**, if it was exchanged after the daily tests. Lines from another computer could also reset the results of this one | The control process asks both robots for their model and firmware after it has connected, and compares them with those that were tested. Only results from this computer count. **Two robots of the same model and firmware still look the same.** Enter an exchange on the **Settings** page | another_robot_than_the_tested_one_never_moves, a_movement_of_the_program_needs_no_ur3 (process), the_robots_that_answer_must_be_the_tested_ones (gate) |
| 6 | If the FR5 was stopped while it entered servo mode, it still got one position | The FR5 is read again after it has entered servo mode, and before the first position. A fault, a movement, a waiting command or old data ends the start | something_happens_while_the_fr5_enters_servo_mode (loop) |
| 10 | A lowest height that was written by hand below 0, such as -50 mm, became -150 mm when the settings were saved on the page | The page never lowers a height that was written by hand | a_floor_below_the_base_that_was_written_by_hand_is_kept_too, a_height_of_zero_is_a_height (web) |
| 12 | FR5 versions such as `V3.8.3-1` and `V3.8.4-1` were taken for the same | All three numbers are compared. A version that cannot be read is refused | a_version_that_cannot_be_read_is_refused (fr5_status) |
| 15 | "Repeatability" was open after a failed "Follow". A stop at low speed counted for the full speed | It needs "Follow" and "Stopping distance". A stop counts only for the speed that was reached | after_a_failure_no_test_moves_all_joints (gate), a_stop_counts_only_for_the_speed_that_it_was_measured_at (bench) |
| 16 | A camera with a wrong clock could freeze unnoticed. Without a sensor in the gripper, the first step could have a wrong state | Times that lie in the future or are no numbers are an error. The state begins with what the gripper was told before the episode | a_camera_with_the_wrong_clock_is_refused (camera), a_picture_that_is_old_or_from_the_future_makes_the_model_blind (run_model), without_a_sensor_an_episode_begins_with_what_the_gripper_was_told_before_it (recorder) |
| 17 | A gripper without a sensor could open by itself at the start. Old values of its button were used | It gets no command until somebody asks for one. Its button is checked like the pedal | a_gripper_without_a_sensor_never_drops_what_it_holds, a_gripper_button_is_trusted_no_more_than_the_pedal (process) |
| 13 | A time of the UR3 that is no number looked fresh for ever | It is an error. So is a clock that goes back | a_reading_without_a_valid_time_is_never_fresh, after_a_restart_a_silent_ur3_is_not_fresh (ur3_driver) |
| 11 | Partly right. A speed of the FR5 that is no number counted as standing still. The packets that the report called lost were not lost in 38 tries | Such a speed counts as moving. A new packet is now recognised by itself and not by its time | a_speed_that_is_no_number_is_not_standing_still, a_new_packet_counts_also_if_it_has_the_time_of_the_last_one (fr5_driver) |
| 5 | Partly right. After a late command, the program begins again from a standstill. The report called this a jump | **Unchanged.** On the simulated FR5 the arm brakes hard by itself after a single command that is 9 ms late. Going on with the old speed gave about the same jerk in 24 tries each, so neither way is clearly better, and a standstill is the careful one. See [SIMULATION.md](SIMULATION.md). To be measured on the real arm in phase 4 | after_one_late_command_the_fr5_brakes_by_itself (controllers) |

## Setting up, results and guides

| | What was wrong | What it does now | Test |
|---|---|---|---|
| 14 | A calibration whose third pose did not fit had already replaced the old one | It is saved only after the third pose fits | the calibration test (bench) |
| 18 | Looking at the results after every few trials found a winner between two equal models in 6 to 13% of all cases | At most 1 of 100 at each look. Even after a look at every single trial, up to 100 with each model, that stays below 5%. *(This was wrong: it was 5.8%. See number 19 of the [fifth review](REVIEW_5.md))* An unfair comparison, or one without a common task, names no winner | looking_again_and_again_does_not_make_a_winner, an_unfair_comparison_names_no_winner, models_without_a_common_task_have_no_order (results) |
| 2 | Intended, but described wrongly: pressing a button in a second tab makes that tab the one that counts. Settings could also change while a test was starting | The guides say it as it is. Settings and the start of a test wait for each other | nothing_changes_under_a_test_that_is_starting (web) |
| 20 | Some promises in the guides were too strong. A dry repetition of a recording would have had no pedal on the screen after phase 4 | The guides are corrected. The page shows its pedal in every dry run | the_page_knows_that_a_repetition_is_dry (web) |

## Other users of the same computer

| | What was wrong | What it does now | Test |
|---|---|---|---|
| 3 | **Every user of the GPU computer could use the model server or take its place.** An `ssh` command that failed could go unnoticed, and the robot then talked to another program | The server opens a file in a folder that only you can enter, and no port. The `ssh` command ends at once if its port is already taken. **The first version of this did not:** without `127.0.0.1` before the port, `ssh` went on with only half of its connection. This was found later on the same day, and tried with a real `ssh`. A server that claims to predict more than 5 s ahead is refused. **On the robot computer, the port stayed open to its other users** until the [fourth review](REVIEW_4.md), number 33 | the_robot_gets_the_same_answer_as_an_offline_test (training: serve), the_tunnel_command_leads_through_the_login_computer (training: easy), a_model_cannot_make_old_pictures_count_as_new (remote_model) |
| 7 | Partly right. The key that starts the browser worked for a long time, and was looked at before the name of the page. Wrong lengths of a request were accepted. The claim that others can overload the page was not right: with 200 stuck connections it answered in 3 ms | The key works once and for 30 s. If a second program tries it within 30 s, the page closes for both, and the terminal shows a new address. Wrong lengths are refused, and a connection without the key ends after 10 s | the_key_that_starts_the_browser_works_once_and_a_thief_is_noticed, the_key_opens_nothing_under_another_name, a_request_with_a_wrong_length_is_refused_at_once, a_stranger_who_says_nothing_is_sent_away (web) |
| 8 | Partly right. Settings can name programs that run here. That is intended, but nobody checked who can change these files | Settings, calibration, passed tests and the FAIRINO SDK are refused if other users can change them. The message gives the command that repairs it | settings_that_other_users_can_change_are_refused, passed_tests_that_others_can_write_count_as_nothing, an_sdk_that_others_can_change_is_not_loaded (config), a_folder_without_the_sdk_is_not_accepted (web) |
| 9 | Packages with known security holes, among them Pillow 12.3.0 | Pillow, PyTorch, datasets, fsspec and setuptools are updated. The rest is below | the whole test suite |
| 19 | Partly right. The scripts downloaded some files without a fixed version | Models, tokenizers, the FAIRINO SDK for 3.7.8 and 3.8.3, both Docker images from the internet and all Python packages have a fixed version. The Python packages also have checksums. **The tool that builds this package was forgotten here.** It has a fixed version since the [fourth review](REVIEW_4.md), number 38 | setup_and_download_take_only_fixed_versions, the_gpu_computer_gets_the_versions_that_were_tested (training: easy) |

### Known holes that remain

On 24 December 2026, the public list at [osv.dev](https://osv.dev) names these for the versions in use. None has a repaired version that fits.

| Package | Hole | Why it does not matter here |
|---|---|---|
| Pillow 13.0.0 | GHSA-rr9w-vmjp-9cg9: a crash in `ImageMath` | Neither this program nor LeRobot uses `ImageMath` |
| orjson 3.13.0, only for training | GHSA-x24x-6cph-g679, GHSA-gxwc-9pfr-x84p, GHSA-8w9h-qcf8-jg86, GHSA-xx49-6mph-j9xm: damaged memory or swapped names with data made for that purpose | Only Trackio uses it, for the training log, which holds your own numbers. **Do not open a Trackio log from somebody else.** Update it when there is a repaired version |
| transformers 5.22.2, only for training | GHSA-p9cj-vqc4-6qf6: `transformers serve` can be made to load other models | This program never starts `transformers serve`. LeRobot 0.7.1 does not allow the repaired version 5.25.0 |

## What only the real robots can show

- Whether the real FR5 also brakes hard after one late command (5).
- Whether your FR5 tells its version in the way that the simulated ones do (4, 12). If not, the program refuses it, and says so.
- Whether the connection through SSH works at your university (3). It was tried with a relay in place of SSH.
