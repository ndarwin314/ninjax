# Event-history source index

Use the [elimination guide](event-history.md) to decide which changes are safe.
This is a static review list for the current checkout. Follow the function
link, then use the source line numbers in that row. The function names are
the durable identifiers when edits move the lines.

The scan covers Python functions under `ninjax` outside data, enums and team
construction, plus the staged adapters, staged step, optimized step, Phase 6
damage and runner, and event rollout modules. It includes experimental paths.
The function entries are **inspection sites**. Several
operations can belong to one mechanism. Scalar branches, generic tree utilities,
and tests of eligibility often have no history traffic. A caller can also
forward a writer to a listed callee without containing any listed operation.

| Column | How to read it |
| --- | --- |
| Loop | Calls named `scan`, `fori_loop` or `while_loop`. Inspect the carry and captured operands. |
| Branch | Calls named `cond`, `switch` or `select_n`. Check returned leaves under batching. |
| Tree | Tree maps, core or lane selection and compact updates. Verify the actual input tree before counting payloads. |
| Writer | Direct emit, boost append or condition capture calls. Trace nested reactions from the caller. |
| History | Explicit `.events` access or `events=` replacement, plus the observation projection. Includes detach and reattach sites. |
| Boundary | Core snapshots, gates, pending blocks, commit helpers and writer definitions. Some already eliminate history. |

The index groups syntax by its enclosing function, including nested functions
and inline lambdas. It excludes compiler monitoring counters. It cannot infer
dynamic dispatch, JAX dead-code elimination, aliasing, or runtime frequency.
Generated stage functions inherit sites from their source mechanics. Plain
array-level `where`, indexing, and visibility transformations are covered
by the owning function in the guide rather than enumerated as tree operations.

## [ninjax/ability_effects.py](../ninjax/ability_effects.py)

| Function | Loop | Branch | Tree | Writer | History | Boundary |
| --- | --- | --- | --- | --- | --- |
| [`_cure_active_conditions`](../ninjax/ability_effects.py#L39) |  | 47 |  | 46, 55, 56, 57 |  |  |
| [`_update_ability_cures`](../ninjax/ability_effects.py#L61) |  | 78 |  |  |  |  |
| [`update_ability_cures`](../ninjax/ability_effects.py#L83) | 85 |  |  |  |  |  |
| [`frisk`](../ninjax/ability_effects.py#L96) |  |  |  | 105, 106 |  |  |
| [`prepare_type_change`](../ninjax/ability_effects.py#L110) |  |  |  | 129 |  |  |
| [`start_ability`](../ninjax/ability_effects.py#L134) |  |  |  | 215, 218 |  |  |
| [`_shield_blocks`](../ninjax/ability_effects.py#L229) |  |  |  | 234 |  |  |
| [`install_ability`](../ninjax/ability_effects.py#L256) |  |  |  | 264 |  |  |
| [`_start_new_ability`](../ninjax/ability_effects.py#L267) |  | 272 |  |  |  |  |
| [`swap_abilities`](../ninjax/ability_effects.py#L288) |  | 296 |  |  |  |  |
| [`override_ability`](../ninjax/ability_effects.py#L300) |  | 307 |  |  |  |  |
| [`suppress_ability`](../ninjax/ability_effects.py#L312) |  | 320 |  |  |  |  |
| [`ability_move`](../ninjax/ability_effects.py#L327) |  | 340, 344 |  |  |  |  |
| [`refresh_trace_player`](../ninjax/ability_effects.py#L369) |  | 375 |  |  |  |  |
| [`resume_ability`](../ninjax/ability_effects.py#L384) |  | 389 |  |  |  |  |
| [`contact_events`](../ninjax/ability_effects.py#L407) |  | 418 |  |  | 409, 412, 422 | 412, 422 |
| [`contact_events_compact`](../ninjax/ability_effects.py#L436) |  | 476 |  |  | 457, 458, 461, 475, 477, 483 | 458, 475, 479, 482 |
| [`_royal_ability_start`](../ninjax/ability_effects.py#L496) |  |  |  | 507 |  |  |

## [ninjax/battle/actions.py](../ninjax/battle/actions.py)

| Function | Loop | Branch | Tree | Writer | History | Boundary |
| --- | --- | --- | --- | --- | --- |
| [`_prepare_selected_or_continued`](../ninjax/battle/actions.py#L30) |  | 32 |  |  |  |  |
| [`_prepare_selection_or_dance`](../ninjax/battle/actions.py#L38) |  | 40 |  |  |  |  |
| [`_move_before_checkpoint`](../ninjax/battle/actions.py#L114) |  | 117, 129, 134 |  |  |  |  |
| [`_prepare_charge_release`](../ninjax/battle/actions.py#L191) |  |  |  | 209 |  |  |
| [`step_action`](../ninjax/battle/actions.py#L236) |  | 255 |  |  |  |  |
| [`_ordinary_action`](../ninjax/battle/actions.py#L261) |  | 277, 282 |  |  |  |  |
| [`_spend_recharge`](../ninjax/battle/actions.py#L291) |  |  |  | 301 |  |  |

## [ninjax/battle/environment.py](../ninjax/battle/environment.py)

| Function | Loop | Branch | Tree | Writer | History | Boundary |
| --- | --- | --- | --- | --- | --- |
| [`_select_preview_leads`](../ninjax/battle/environment.py#L37) |  |  |  |  | 39 |  |
| [`_preview_timestep`](../ninjax/battle/environment.py#L53) |  | 55 |  |  |  |  |
| [`_advance_accepted_actions`](../ninjax/battle/environment.py#L65) |  |  |  |  | 67 |  |
| [`_decision_masks`](../ninjax/battle/environment.py#L128) |  |  |  |  |  | 130 |
| [`legal_action_mask`](../ninjax/battle/environment.py#L154) |  |  |  |  |  | 156 |
| [`step`](../ninjax/battle/environment.py#L229) |  | 237 |  |  |  |  |
| [`_step_battle_action`](../ninjax/battle/environment.py#L244) |  | 255 |  |  |  |  |

## [ninjax/battle/field.py](../ninjax/battle/field.py)

| Function | Loop | Branch | Tree | Writer | History | Boundary |
| --- | --- | --- | --- | --- | --- |
| [`_perish_residual`](../ninjax/battle/field.py#L41) |  | 49 |  |  |  |  |
| [`_late_residuals`](../ninjax/battle/field.py#L65) |  | 71 |  |  |  |  |
| [`step_field`](../ninjax/battle/field.py#L86) |  | 101, 104, 105, 106, 107, 108 |  |  |  |  |

## [ninjax/battle/interruptions.py](../ninjax/battle/interruptions.py)

| Function | Loop | Branch | Tree | Writer | History | Boundary |
| --- | --- | --- | --- | --- | --- |
| [`_before_move_self_hit`](../ninjax/battle/interruptions.py#L37) |  |  |  | 47, 50 |  |  |
| [`_before_move_roll_hit`](../ninjax/battle/interruptions.py#L64) |  | 75 |  |  |  |  |
| [`_before_move_confusion_check`](../ninjax/battle/interruptions.py#L78) |  | 86 |  | 84 |  |  |
| [`_before_move_attract_check`](../ninjax/battle/interruptions.py#L90) |  |  |  | 94 |  |  |
| [`before_move`](../ninjax/battle/interruptions.py#L98) |  | 119, 136, 142 |  | 131 |  |  |

## [ninjax/battle/residuals.py](../ninjax/battle/residuals.py)

| Function | Loop | Branch | Tree | Writer | History | Boundary |
| --- | --- | --- | --- | --- | --- |
| [`_apply_residual_hp`](../ninjax/battle/residuals.py#L138) |  | 159 |  |  |  |  |
| [`_apply_hp_phase_to_player`](../ninjax/battle/residuals.py#L185) |  | 199 |  |  | 197, 198, 202 | 198, 202 |
| [`_run_two_holder_hp_phase`](../ninjax/battle/residuals.py#L206) | 210 |  |  |  |  |  |
| [`_run_binding_and_salt_hp_phase`](../ninjax/battle/residuals.py#L213) | 216 |  |  |  |  |  |
| [`_run_pending_hp_phase`](../ninjax/battle/residuals.py#L219) |  | 231 |  |  | 228, 229, 240 | 229, 240 |
| [`_run_hp_phase`](../ninjax/battle/residuals.py#L243) |  | 250 |  |  |  |  |
| [`run_hp_residuals`](../ninjax/battle/residuals.py#L270) | 280 |  |  |  | 274, 277, 281 |  |
| [`_run_static_hp_residual_group`](../ninjax/battle/residuals.py#L301) | 315 |  |  |  | 303, 305, 316 |  |
| [`_run_dynamic_hp_residual_group`](../ninjax/battle/residuals.py#L320) | 327 |  |  |  | 323, 325, 328 |  |
| [`step_side_conditions`](../ninjax/battle/residuals.py#L319) |  |  | 326 |  |  |  |
| [`step_moody`](../ninjax/battle/residuals.py#L362) | 370 |  |  |  | 366, 369, 372 | 369, 372 |
| [`_residual_orbs_apply`](../ninjax/battle/residuals.py#L386) |  | 392 |  |  |  |  |
| [`residual_orbs`](../ninjax/battle/residuals.py#L404) | 408 |  |  |  |  |  |
| [`leftovers`](../ninjax/battle/residuals.py#L411) | 420 |  |  |  | 415, 419, 422 | 419, 422 |
| [`_residual_abilities_apply`](../ninjax/battle/residuals.py#L452) |  | 460, 466, 482 |  | 476 | 464, 465, 468, 480, 481, 484 | 465, 468, 481, 484 |
| [`residual_abilities`](../ninjax/battle/residuals.py#L493) | 510 |  |  |  | 502, 506, 512 | 506, 512 |

## [ninjax/battle/rollback.py](../ninjax/battle/rollback.py)

| Function | Loop | Branch | Tree | Writer | History | Boundary |
| --- | --- | --- | --- | --- | --- |
| [`snapshot`](../ninjax/battle/rollback.py#L12) |  |  |  |  |  | 14 |
| [`choose_core`](../ninjax/battle/rollback.py#L17) |  |  | 24 |  | 26 | 25 |
| [`finalize_hit`](../ninjax/battle/rollback.py#L34) |  | 41 | 37, 44, 46 |  | 39, 40, 43 | 40, 43 |

## [ninjax/battle/scheduler.py](../ninjax/battle/scheduler.py)

| Function | Loop | Branch | Tree | Writer | History | Boundary |
| --- | --- | --- | --- | --- | --- |
| [`_queue_actions`](../ninjax/battle/scheduler.py#L44) |  |  |  | 81 |  |  |
| [`_weather_form_update`](../ninjax/battle/scheduler.py#L113) |  | 116 |  |  |  |  |
| [`_tera_player`](../ninjax/battle/scheduler.py#L129) |  | 132 |  |  |  |  |
| [`_resolve_teras`](../ninjax/battle/scheduler.py#L140) | 144 |  |  |  |  |  |
| [`_action_snapshot`](../ninjax/battle/scheduler.py#L148) |  |  |  |  | 150 | 150 |
| [`_prepare_queued_action`](../ninjax/battle/scheduler.py#L153) |  | 168 | 210 | 231 |  |  |
| [`_execute_queued_action`](../ninjax/battle/scheduler.py#L237) |  | 240 |  |  |  |  |
| [`_complete_queued_action`](../ninjax/battle/scheduler.py#L246) |  |  | 253 | 293 | 300 |  |
| [`_resolve_queued_action`](../ninjax/battle/scheduler.py#L333) |  | 337 |  |  |  |  |
| [`_finish_turn`](../ninjax/battle/scheduler.py#L341) |  |  |  | 349 |  |  |
| [`replace_player`](../ninjax/battle/scheduler.py#L375) |  | 380 |  | 390 |  |  |
| [`replace_active`](../ninjax/battle/scheduler.py#L397) | 403 |  |  |  | 399, 402, 404 | 402, 404 |
| [`advance_turn`](../ninjax/battle/scheduler.py#L402) | 417 | 408, 419 |  |  |  |  |

## [ninjax/battle/switching.py](../ninjax/battle/switching.py)

| Function | Loop | Branch | Tree | Writer | History | Boundary |
| --- | --- | --- | --- | --- | --- |
| [`force_switch_target`](../ninjax/battle/switching.py#L96) |  | 99 |  |  |  |  |
| [`_fail_forced_switch`](../ninjax/battle/switching.py#L111) |  | 113 | 126 | 118 |  |  |
| [`_sample_forced_switch`](../ninjax/battle/switching.py#L130) |  |  | 136 |  |  |  |
| [`prepare_forced_switch`](../ninjax/battle/switching.py#L140) |  | 157 |  |  |  |  |
| [`execute_forced_switch`](../ninjax/battle/switching.py#L181) |  | 183 |  |  |  |  |
| [`reset_switch_effects`](../ninjax/battle/switching.py#L202) |  | 212 |  |  |  |  |
| [`swap_out`](../ninjax/battle/switching.py#L258) |  | 305, 334, 337, 385 |  | 294 |  |  |
| [`_apply_entry_recovery`](../ninjax/battle/switching.py#L392) |  | 409 |  |  |  |  |
| [`swap_is_alive`](../ninjax/battle/switching.py#L440) |  |  |  |  | 444, 445, 447 | 445, 447 |

## [ninjax/battle/terastallization.py](../ninjax/battle/terastallization.py)

| Function | Loop | Branch | Tree | Writer | History | Boundary |
| --- | --- | --- | --- | --- | --- |
| [`_ogerpon_tera`](../ninjax/battle/terastallization.py#L34) |  |  |  | 56, 57 |  |  |
| [`terastallize`](../ninjax/battle/terastallization.py#L68) |  | 77, 87 |  | 84, 89 |  |  |

## [ninjax/battle/types.py](../ninjax/battle/types.py)

| Function | Loop | Branch | Tree | Writer | History | Boundary |
| --- | --- | --- | --- | --- | --- |
| [`__getitem__`](../ninjax/battle/types.py#L57) |  |  | 59 |  |  |  |
| [`core`](../ninjax/battle/types.py#L127) |  |  |  |  | 129 | 129 |

## [ninjax/moves/catalogue.py](../ninjax/moves/catalogue.py)

| Function | Loop | Branch | Tree | Writer | History | Boundary |
| --- | --- | --- | --- | --- | --- |
| [`__init__`](../ninjax/moves/catalogue.py#L49) |  |  | 51 |  |  |  |
| [`field`](../ninjax/moves/catalogue.py#L112) |  |  | 116 |  |  |  |
| [`resolve`](../ninjax/moves/catalogue.py#L149) |  |  | 152 |  |  |  |

## [ninjax/moves/delayed.py](../ninjax/moves/delayed.py)

| Function | Loop | Branch | Tree | Writer | History | Boundary |
| --- | --- | --- | --- | --- | --- |
| [`schedule_delayed_attack`](../ninjax/moves/delayed.py#L30) |  |  |  | 42 |  |  |
| [`_substitute_hit`](../ninjax/moves/delayed.py#L57) |  |  |  | 65 |  |  |
| [`_impact`](../ninjax/moves/delayed.py#L80) |  | 149 | 86 | 144, 145 |  |  |
| [`_apply_hit`](../ninjax/moves/delayed.py#L159) |  | 163, 165, 178, 189 |  |  |  |  |
| [`_advance_one`](../ninjax/moves/delayed.py#L201) |  | 213 |  |  |  |  |
| [`_resolve_due`](../ninjax/moves/delayed.py#L217) |  |  |  | 221 |  |  |
| [`resolve_delayed_attacks`](../ninjax/moves/delayed.py#L231) | 233 |  |  |  |  |  |

## [ninjax/moves/effects.py](../ninjax/moves/effects.py)

| Function | Loop | Branch | Tree | Writer | History | Boundary |
| --- | --- | --- | --- | --- | --- |
| [`cotton_down`](../ninjax/moves/effects.py#L36) |  |  |  |  | 43, 46, 50 | 46, 50 |
| [`_after_damage_spin`](../ninjax/moves/effects.py#L84) |  | 88 | 86 |  |  |  |
| [`_toxic_debris`](../ninjax/moves/effects.py#L111) |  |  |  | 120 |  |  |
| [`after_every_hit`](../ninjax/moves/effects.py#L157) |  | 184, 192, 223, 241 |  |  |  |  |
| [`do_contact`](../ninjax/moves/effects.py#L254) |  |  |  | 281, 282 |  |  |
| [`_apply_secondary`](../ninjax/moves/effects.py#L334) |  | 340, 342, 346 |  |  |  |  |
| [`_apply_secondary_condition`](../ninjax/moves/effects.py#L356) |  | 360 |  |  |  |  |
| [`_apply_secondary_slot`](../ninjax/moves/effects.py#L412) |  | 418, 421 |  |  |  |  |
| [`secondary_effects`](../ninjax/moves/effects.py#L427) | 456 | 436 |  |  | 449, 457 | 455, 457 |
| [`after_damage`](../ninjax/moves/effects.py#L454) |  | 464, 472 | 464 |  |  | 467, 475 |

## [ninjax/moves/execution.py](../ninjax/moves/execution.py)

| Function | Loop | Branch | Tree | Writer | History | Boundary |
| --- | --- | --- | --- | --- | --- |
| [`move_interrupted`](../ninjax/moves/execution.py#L66) |  |  |  | 76 |  |  |
| [`_release_charged_move`](../ninjax/moves/execution.py#L79) |  |  |  | 83 |  |  |
| [`_prepare_selected_or_released_move`](../ninjax/moves/execution.py#L86) |  | 88 |  |  |  |  |
| [`_prepare_selected_or_dancer_use`](../ninjax/moves/execution.py#L91) |  | 93 |  |  |  |  |
| [`_prepare_dancer_use`](../ninjax/moves/execution.py#L97) |  |  |  | 107 |  |  |
| [`move_used`](../ninjax/moves/execution.py#L110) |  | 116, 135 |  |  |  |  |
| [`_prepare_struggle_use`](../ninjax/moves/execution.py#L138) |  |  |  | 147 |  |  |
| [`_prepare_move_use`](../ninjax/moves/execution.py#L162) |  | 170, 202 |  | 195 |  |  |
| [`_block_explosion`](../ninjax/moves/execution.py#L227) |  |  |  | 232 |  |  |
| [`_prepare_explosion`](../ninjax/moves/execution.py#L236) |  | 245 |  |  |  |  |
| [`_fail_selected_move`](../ninjax/moves/execution.py#L254) |  |  |  | 257 |  |  |
| [`_apply_selected_move`](../ninjax/moves/execution.py#L260) |  | 262 |  |  |  |  |
| [`dispatch_selected_move`](../ninjax/moves/execution.py#L278) |  | 316, 326, 348, 355, 361 | 352 |  | 342, 368 | 345, 368 |
| [`_fail_sleep_talk`](../ninjax/moves/execution.py#L361) |  |  |  | 364 |  |  |
| [`_select_sleep_talk_move`](../ninjax/moves/execution.py#L367) |  |  |  | 386 |  |  |
| [`_prepare_sleep_talk`](../ninjax/moves/execution.py#L390) |  | 398 |  |  |  |  |
| [`_remember_executed_move`](../ninjax/moves/execution.py#L412) |  |  | 416 |  |  |  |
| [`continuation_move`](../ninjax/moves/execution.py#L466) |  |  | 474 |  |  |  |
| [`_remember_called_continuation`](../ninjax/moves/execution.py#L482) |  |  | 489 |  |  |  |
| [`_install_called_move`](../ninjax/moves/execution.py#L520) |  | 540 | 525 | 542 |  |  |
| [`_restore_copycat`](../ninjax/moves/execution.py#L545) |  |  | 553 |  |  |  |
| [`_execute_selected_or_called_move`](../ninjax/moves/execution.py#L574) |  | 580, 586, 589, 596, 604, 610 | 597, 608 |  |  |  |
| [`_finish_called_move`](../ninjax/moves/execution.py#L627) |  | 634, 636, 643 | 635, 646 |  | 640, 647 | 642, 647 |
| [`_record_call_failure`](../ninjax/moves/execution.py#L650) |  |  |  | 653 |  |  |
| [`_charge_selected_move`](../ninjax/moves/execution.py#L661) |  |  |  | 675 |  |  |
| [`prepare_charge_move`](../ninjax/moves/execution.py#L678) |  | 687, 693 |  |  |  |  |
| [`start_electro_shot`](../ninjax/moves/execution.py#L697) |  | 700 |  |  |  |  |

## [ninjax/moves/finalization.py](../ninjax/moves/finalization.py)

| Function | Loop | Branch | Tree | Writer | History | Boundary |
| --- | --- | --- | --- | --- | --- |
| [`_finish_with_pending`](../ninjax/moves/finalization.py#L130) |  |  |  |  | 132, 136 | 135, 136 |
| [`_finish_attempt`](../ninjax/moves/finalization.py#L152) |  | 166, 169 |  |  |  |  |
| [`_finish_damaging_move`](../ninjax/moves/finalization.py#L73) |  | 96, 110, 111 |  | 93, 94 |  |  |
| [`_apply_move_recoil`](../ninjax/moves/finalization.py#L54) |  | 72 |  |  | 69, 71, 74 | 71, 74 |
| [`finish_damaging_move`](../ninjax/moves/finalization.py#L120) |  |  |  |  |  |  |
| [`finish_attempt`](../ninjax/moves/finalization.py#L178) |  |  |  |  |  |  |
| [`after_move`](../ninjax/moves/finalization.py#L175) |  | 184, 189 |  |  |  |  |
| [`after_move_finished`](../ninjax/moves/finalization.py#L192) |  | 224 |  | 217 | 209, 212, 225 | 212, 225 |

## [ninjax/moves/heal_bell.py](../ninjax/moves/heal_bell.py)

| Function | Loop | Branch | Tree | Writer | History | Boundary |
| --- | --- | --- | --- | --- | --- |
| [`_record_cure`](../ninjax/moves/heal_bell.py#L12) |  |  |  | 23 |  |  |
| [`heal_bell`](../ninjax/moves/heal_bell.py#L38) | 55 | 56 |  |  |  |  |

## [ninjax/moves/hit_resolution.py](../ninjax/moves/hit_resolution.py)

| Function | Loop | Branch | Tree | Writer | History | Boundary |
| --- | --- | --- | --- | --- | --- |
| [`_damage_substitute`](../ninjax/moves/hit_resolution.py#L52) |  |  |  | 62 |  |  |
| [`_early_item_effects`](../ninjax/moves/hit_resolution.py#L132) |  | 138 |  |  |  |  |
| [`resolve_damaging_hit`](../ninjax/moves/hit_resolution.py#L167) |  | 262, 389, 417, 450, 459, 468, 478, 497, 503, 507, 516, 524, 531 |  | 225, 295 | 445, 466, 493, 506 | 448, 466, 496, 506 |

## [ninjax/moves/locked.py](../ninjax/moves/locked.py)

| Function | Loop | Branch | Tree | Writer | History | Boundary |
| --- | --- | --- | --- | --- | --- |
| [`_start_lock`](../ninjax/moves/locked.py#L50) |  | 52 |  |  |  |  |
| [`_advance_lock`](../ninjax/moves/locked.py#L69) |  | 92, 94 | 95 |  | 88, 96 | 91, 96 |
| [`interrupt_lock`](../ninjax/moves/locked.py#L94) |  | 100 |  |  |  |  |
| [`update_lock`](../ninjax/moves/locked.py#L109) |  | 117, 121 |  |  |  |  |

## [ninjax/moves/multi_hit.py](../ninjax/moves/multi_hit.py)

| Function | Loop | Branch | Tree | Writer | History | Boundary |
| --- | --- | --- | --- | --- | --- |
| [`_emit_multi_hit_miss`](../ninjax/moves/multi_hit.py#L102) |  |  |  | 104 |  |  |
| [`_attempt_multi_hit`](../ninjax/moves/multi_hit.py#L112) |  | 117, 123, 137, 138 |  |  |  |  |
| [`_run_hit_loop`](../ninjax/moves/multi_hit.py#L181) | 185 |  |  |  |  |  |
| [`_commit_hit_loop`](../ninjax/moves/multi_hit.py#L195) |  |  |  |  | 198 | 198 |
| [`_replay_hit_loop`](../ninjax/moves/multi_hit.py#L201) |  |  |  |  | 207 |  |
| [`resolve_multi_hit`](../ninjax/moves/multi_hit.py#L225) |  | 244, 266, 284, 293 |  |  | 262, 266, 272, 275, 282, 290 | 263, 273, 275, 283, 290 |

## [ninjax/moves/properties.py](../ninjax/moves/properties.py)

| Function | Loop | Branch | Tree | Writer | History | Boundary |
| --- | --- | --- | --- | --- | --- |
| [`resolve_move_category`](../ninjax/moves/properties.py#L37) |  | 49 |  |  |  |  |

## [ninjax/moves/routing.py](../ninjax/moves/routing.py)

| Function | Loop | Branch | Tree | Writer | History | Boundary |
| --- | --- | --- | --- | --- | --- |
| [`_apply_move_effects`](../ninjax/moves/routing.py#L98) |  | 106 |  |  |  |  |
| [`_resolve_magic_bounce`](../ninjax/moves/routing.py#L122) |  | 145 |  | 142, 144 |  |  |
| [`_apply_immediate_move`](../ninjax/moves/routing.py#L155) |  | 161, 168 |  |  |  |  |
| [`_block_accuracy_target`](../ninjax/moves/routing.py#L182) |  |  |  | 184 |  |  |
| [`_attempt_accuracy`](../ninjax/moves/routing.py#L187) |  | 189 |  |  |  |  |
| [`_prepare_accuracy`](../ninjax/moves/routing.py#L309) |  | 314, 329 |  |  |  |  |
| [`is_immune`](../ninjax/moves/routing.py#L335) |  |  |  | 337 |  |  |
| [`move_hits`](../ninjax/moves/routing.py#L340) |  | 343 |  |  |  |  |
| [`_resolve_and_hit`](../ninjax/moves/routing.py#L348) |  | 357, 360 |  |  |  |  |
| [`prepare_hit_move`](../ninjax/moves/routing.py#L397) |  | 399, 413, 420, 424 |  |  |  |  |
| [`apply_pre_damage_move_effects`](../ninjax/moves/routing.py#L463) |  | 468 |  |  |  |  |
| [`_wake_from_uproar`](../ninjax/moves/routing.py#L471) |  | 475 |  |  |  |  |
| [`_move_hits`](../ninjax/moves/routing.py#L484) |  | 501, 511, 514, 529, 532 |  |  |  |  |
| [`_struggle_move`](../ninjax/moves/routing.py#L552) |  |  | 559 |  |  |  |
| [`_prepare_normal_hit`](../ninjax/moves/routing.py#L614) |  | 670 |  | 690, 708 |  |  |
| [`_record_move_miss`](../ninjax/moves/routing.py#L723) |  |  |  | 727 |  |  |

## [ninjax/moves/status.py](../ninjax/moves/status.py)

| Function | Loop | Branch | Tree | Writer | History | Boundary |
| --- | --- | --- | --- | --- | --- |
| [`_direct_status_move_heal`](../ninjax/moves/status.py#L39) |  |  |  | 44 |  |  |
| [`_direct_status_move_rest`](../ninjax/moves/status.py#L54) |  | 75 | 71 |  |  | 64, 72 |
| [`_direct_status_move_assign`](../ninjax/moves/status.py#L79) |  |  |  | 83 |  |  |
| [`_direct_status_move_split`](../ninjax/moves/status.py#L95) | 104, 105 |  |  |  |  | 101, 106 |
| [`_pay_substitute_cost`](../ninjax/moves/status.py#L109) |  |  |  | 112 |  |  |
| [`create_substitute`](../ninjax/moves/status.py#L131) |  | 137 |  |  | 134, 136, 138 | 136, 138 |
| [`create_shed_tail_substitute`](../ninjax/moves/status.py#L141) |  |  |  | 149 |  |  |
| [`do_status_move`](../ninjax/moves/status.py#L152) |  | 155 |  |  |  |  |
| [`_status_swap_items`](../ninjax/moves/status.py#L171) |  | 175 |  |  |  |  |
| [`_status_memento`](../ninjax/moves/status.py#L195) |  | 203 |  |  | 199, 204 | 202, 204 |
| [`_copy_status`](../ninjax/moves/status.py#L223) |  | 225 |  |  |  |  |
| [`_status_property`](../ninjax/moves/status.py#L239) |  | 246, 248 |  |  |  |  |
| [`_status_persistent_restriction`](../ninjax/moves/status.py#L257) |  | 261 |  |  |  |  |
| [`_status_recovery_request`](../ninjax/moves/status.py#L265) |  | 277, 279 |  |  |  |  |
| [`_stuff_cheeks`](../ninjax/moves/status.py#L282) |  | 290 |  |  |  |  |
| [`_teatime`](../ninjax/moves/status.py#L314) | 326 | 327 |  |  | 322, 328 | 325, 328 |
| [`_recycle`](../ninjax/moves/status.py#L310) |  | 313 |  |  |  |  |
| [`_status_item_use`](../ninjax/moves/status.py#L316) |  | 320 |  |  |  |  |
| [`_status_residual`](../ninjax/moves/status.py#L340) |  | 347 |  |  |  |  |
| [`_special_status`](../ninjax/moves/status.py#L350) |  | 355 |  |  |  |  |
| [`_tidy_up`](../ninjax/moves/status.py#L363) |  | 379 | 370 | 372, 374 |  |  |
| [`_take_heart`](../ninjax/moves/status.py#L382) |  | 391 |  |  |  |  |
| [`_cost_boost`](../ninjax/moves/status.py#L428) |  | 450 | 448 |  | 436, 446, 447 | 440, 449 |
| [`_status_cleanup_or_cost`](../ninjax/moves/status.py#L416) |  | 420 |  |  |  |  |
| [`_timed_condition_status`](../ninjax/moves/status.py#L426) |  | 430 |  |  |  |  |
| [`_instruct_status`](../ninjax/moves/status.py#L433) |  | 453 |  | 452 |  |  |
| [`_status_move_effects`](../ninjax/moves/status.py#L495) |  | 505 |  |  | 498, 529 | 504, 529 |
| [`_activate_destiny_bond`](../ninjax/moves/status.py#L509) |  |  |  | 513 |  |  |
| [`use_destiny_bond`](../ninjax/moves/status.py#L522) |  | 525 |  |  |  |  |
| [`_generic_status_move`](../ninjax/moves/status.py#L554) |  | 577, 594, 638 |  |  |  |  |
| [`direct_status_move`](../ninjax/moves/status.py#L642) |  | 646 |  |  |  |  |

## [ninjax/moves/theft.py](../ninjax/moves/theft.py)

| Function | Loop | Branch | Tree | Writer | History | Boundary |
| --- | --- | --- | --- | --- | --- |
| [`_steal_and_reveal`](../ninjax/moves/theft.py#L20) |  |  |  | 28 |  |  |
| [`pickpocket_after_move`](../ninjax/moves/theft.py#L32) |  | 45 |  |  |  |  |
| [`magician_after_move`](../ninjax/moves/theft.py#L49) |  | 56 |  |  |  |  |

## [ninjax/observations.py](../ninjax/observations.py)

| Function | Loop | Branch | Tree | Writer | History | Boundary |
| --- | --- | --- | --- | --- | --- |
| [`_event_view`](../ninjax/observations.py#L129) |  |  |  |  | 129 |  |
| [`observe`](../ninjax/observations.py#L143) |  |  |  |  | 145 | 146 |

## [ninjax/pokemon.py](../ninjax/pokemon.py)

| Function | Loop | Branch | Tree | Writer | History | Boundary |
| --- | --- | --- | --- | --- | --- |
| [`replace_row`](../ninjax/pokemon.py#L61) |  |  | 62 |  |  |  |

## [ninjax/records/events.py](../ninjax/records/events.py)

| Function | Loop | Branch | Tree | Writer | History | Boundary |
| --- | --- | --- | --- | --- | --- |
| [`empty`](../ninjax/records/events.py#L82) |  |  |  |  |  | 82 |
| [`empty`](../ninjax/records/events.py#L129) |  |  |  |  |  | 129 |
| [`unpack`](../ninjax/records/events.py#L135) |  |  |  |  |  | 135 |
| [`history`](../ninjax/records/events.py#L201) |  |  |  |  |  | 201 |
| [`gate_events`](../ninjax/records/events.py#L207) |  |  |  |  | 209, 210 | 207 |
| [`emit`](../ninjax/records/events.py#L215) |  |  |  | 218 | 218, 222 | 215 |
| [`_append_event`](../ninjax/records/events.py#L225) |  |  |  |  |  | 225 |
| [`emit_boost_changes`](../ninjax/records/events.py#L268) |  |  |  | 274 | 274, 275 | 268 |
| [`_append_boost_changes`](../ninjax/records/events.py#L279) |  |  |  |  |  | 279 |
| [`capture_conditions`](../ninjax/records/events.py#L317) |  |  |  | 319 |  |  |
| [`capture_conditions_from_values`](../ninjax/records/events.py#L322) | 334 |  |  |  | 334, 335 |  |
| [`_record_condition`](../ninjax/records/events.py#L338) |  |  |  | 341 |  | 338 |

## [ninjax/records/pending.py](../ninjax/records/pending.py)

| Function | Loop | Branch | Tree | Writer | History | Boundary |
| --- | --- | --- | --- | --- | --- |
| [`empty_pending`](../ninjax/records/pending.py#L14) |  |  |  |  |  | 14 |
| [`commit_pending`](../ninjax/records/pending.py#L22) |  |  |  |  |  | 22 |

## [ninjax/restrictions.py](../ninjax/restrictions.py)

| Function | Loop | Branch | Tree | Writer | History | Boundary |
| --- | --- | --- | --- | --- | --- |
| [`apply_disable`](../ninjax/restrictions.py#L127) |  |  |  | 150 |  |  |
| [`attempt_restriction`](../ninjax/restrictions.py#L154) |  |  |  | 184 |  |  |
| [`_check_expired_heal_block`](../ninjax/restrictions.py#L225) |  | 228 |  |  |  |  |
| [`tick_hit_restrictions`](../ninjax/restrictions.py#L236) | 243 |  |  |  |  |  |

## [ninjax/side/electric_charge.py](../ninjax/side/electric_charge.py)

| Function | Loop | Branch | Tree | Writer | History | Boundary |
| --- | --- | --- | --- | --- | --- |
| [`set_electric_charge`](../ninjax/side/electric_charge.py#L10) |  |  |  | 17 |  |  |
| [`consume_electric_charge`](../ninjax/side/electric_charge.py#L21) |  |  |  | 29 |  |  |

## [ninjax/side/faint_effects.py](../ninjax/side/faint_effects.py)

| Function | Loop | Branch | Tree | Writer | History | Boundary |
| --- | --- | --- | --- | --- | --- |
| [`_end_fainted_effects`](../ninjax/side/faint_effects.py#L16) |  |  | 22 |  |  |  |
| [`_apply_ko_ability`](../ninjax/side/faint_effects.py#L48) |  |  |  | 78 |  |  |
| [`_announce_boost`](../ninjax/side/faint_effects.py#L96) |  |  |  | 101 |  |  |
| [`_resolve_next_faint`](../ninjax/side/faint_effects.py#L122) |  | 132 |  |  |  |  |
| [`_resolve_faint`](../ninjax/side/faint_effects.py#L141) |  | 156, 157, 159 |  |  |  |  |
| [`commit_hp_change`](../ninjax/side/faint_effects.py#L203) |  |  |  | 230, 233 |  |  |
| [`clear_destiny_bond`](../ninjax/side/faint_effects.py#L253) |  |  |  | 258 |  |  |
| [`resolve_faints`](../ninjax/side/faint_effects.py#L262) | 273 | 279 |  |  |  |  |

## [ninjax/side/field_conditions.py](../ninjax/side/field_conditions.py)

| Function | Loop | Branch | Tree | Writer | History | Boundary |
| --- | --- | --- | --- | --- | --- |
| [`_field_status_update_field`](../ninjax/side/field_conditions.py#L120) |  |  | 122 |  |  |  |
| [`field_status`](../ninjax/side/field_conditions.py#L151) |  | 165, 170 |  |  |  |  |

## [ninjax/side/form_effects.py](../ninjax/side/form_effects.py)

| Function | Loop | Branch | Tree | Writer | History | Boundary |
| --- | --- | --- | --- | --- | --- |
| [`_set_party_form`](../ninjax/side/form_effects.py#L35) |  |  |  | 44 |  |  |
| [`reactive_form_update`](../ninjax/side/form_effects.py#L48) |  | 64 |  |  |  |  |
| [`palafin_departure`](../ninjax/side/form_effects.py#L67) |  | 72 |  |  |  |  |
| [`_bust_disguise`](../ninjax/side/form_effects.py#L76) |  |  |  | 80 |  |  |
| [`break_form_shield`](../ninjax/side/form_effects.py#L99) |  | 102 |  |  |  |  |
| [`_change_meloetta`](../ninjax/side/form_effects.py#L105) |  |  |  | 120 |  |  |
| [`relic_song_form`](../ninjax/side/form_effects.py#L123) |  | 127 |  |  |  |  |
| [`_set_gulp_form`](../ninjax/side/form_effects.py#L130) |  |  |  | 136 |  |  |
| [`catch_gulp_missile`](../ninjax/side/form_effects.py#L139) |  | 146 |  |  |  |  |
| [`_launch_prey`](../ninjax/side/form_effects.py#L154) |  | 162 |  |  |  |  |
| [`gulp_missile_hit`](../ninjax/side/form_effects.py#L173) |  | 180 |  |  |  |  |
| [`_enter_terastal_form`](../ninjax/side/form_effects.py#L183) |  |  |  | 194 |  |  |
| [`enter_stellar_form`](../ninjax/side/form_effects.py#L197) |  |  |  | 213 |  |  |
| [`tera_shift`](../ninjax/side/form_effects.py#L223) |  | 228 |  |  |  |  |
| [`held_origin_form`](../ninjax/side/form_effects.py#L240) |  | 254 |  |  |  |  |
| [`_crown_held_form`](../ninjax/side/form_effects.py#L257) |  |  | 269 |  |  |  |
| [`held_crowned_form`](../ninjax/side/form_effects.py#L287) |  | 294 |  |  |  |  |

## [ninjax/side/hp_effects.py](../ninjax/side/hp_effects.py)

| Function | Loop | Branch | Tree | Writer | History | Boundary |
| --- | --- | --- | --- | --- | --- |
| [`apply_indirect_hp_change`](../ninjax/side/hp_effects.py#L62) |  | 67 |  |  |  |  |
| [`_apply_attack_hp_change`](../ninjax/side/hp_effects.py#L99) |  | 124 |  |  |  |  |
| [`take_damage_percent`](../ninjax/side/hp_effects.py#L139) | 153 | 158 |  |  |  |  |

## [ninjax/side/illusion.py](../ninjax/side/illusion.py)

| Function | Loop | Branch | Tree | Writer | History | Boundary |
| --- | --- | --- | --- | --- | --- |
| [`break_illusion`](../ninjax/side/illusion.py#L41) |  |  |  | 55 |  |  |

## [ninjax/side/infatuation.py](../ninjax/side/infatuation.py)

| Function | Loop | Branch | Tree | Writer | History | Boundary |
| --- | --- | --- | --- | --- | --- |
| [`apply_infatuation`](../ninjax/side/infatuation.py#L13) |  |  |  | 31 |  |  |
| [`apply_cute_charm`](../ninjax/side/infatuation.py#L48) |  | 54 |  |  |  |  |

## [ninjax/side/item_effects.py](../ninjax/side/item_effects.py)

| Function | Loop | Branch | Tree | Writer | History | Boundary |
| --- | --- | --- | --- | --- | --- |
| [`_cure_with_berry`](../ninjax/side/item_effects.py#L36) |  |  |  | 42 |  |  |
| [`apply_flung_item`](../ninjax/side/item_effects.py#L62) |  | 71 |  |  |  |  |
| [`_emit_hp_change`](../ninjax/side/item_effects.py#L142) |  |  |  | 144 |  |  |
| [`status_berry`](../ninjax/side/item_effects.py#L151) |  | 164 |  |  |  |  |
| [`white_herb`](../ninjax/side/item_effects.py#L168) |  | 175 |  |  |  |  |
| [`update_items`](../ninjax/side/item_effects.py#L179) | 182 |  |  |  |  |  |
| [`kings_rock_flinch`](../ninjax/side/item_effects.py#L185) |  | 199 |  |  |  |  |
| [`_custap_player`](../ninjax/side/item_effects.py#L224) |  | 236 |  |  |  |  |
| [`custap_priorities`](../ninjax/side/item_effects.py#L245) | 250 |  |  |  |  |  |
| [`leppa_berry`](../ninjax/side/item_effects.py#L255) |  | 262 |  |  |  |  |
| [`_consume_held_item`](../ninjax/side/item_effects.py#L322) |  |  |  | 325 |  |  |
| [`_assign_item`](../ninjax/side/item_effects.py#L367) |  |  |  | 381, 382 |  |  |
| [`remove_item`](../ninjax/side/item_effects.py#L420) |  | 427 |  |  |  |  |
| [`swap_items`](../ninjax/side/item_effects.py#L431) |  | 455 |  |  | 451, 456 | 454, 456 |
| [`steal_item`](../ninjax/side/item_effects.py#L465) |  | 478 |  |  | 473, 480 | 477, 480 |
| [`_apply_berry`](../ninjax/side/item_effects.py#L472) |  | 485 |  |  |  |  |
| [`apply_eaten_berry`](../ninjax/side/item_effects.py#L490) |  | 494 |  |  |  |  |
| [`recycle_item`](../ninjax/side/item_effects.py#L543) |  | 548 |  |  |  |  |
| [`_reveal_berry_ability`](../ninjax/side/item_effects.py#L552) |  |  |  | 556 |  |  |
| [`_harvest_residual`](../ninjax/side/item_effects.py#L582) |  | 585, 589 |  |  |  |  |
| [`_replay_cud_chew`](../ninjax/side/item_effects.py#L592) |  |  |  | 595 |  |  |
| [`_cud_chew_residual`](../ninjax/side/item_effects.py#L605) |  | 615 |  |  |  |  |
| [`_berry_residual_player`](../ninjax/side/item_effects.py#L623) |  | 630 |  |  |  |  |
| [`run_berry_abilities`](../ninjax/side/item_effects.py#L634) | 636 |  |  |  |  |  |
| [`refresh_paradox`](../ninjax/side/item_effects.py#L640) |  |  |  | 664 |  |  |
| [`_apply_hit_item_once`](../ninjax/side/item_effects.py#L697) |  | 705, 709 |  |  |  |  |
| [`after_hit`](../ninjax/side/item_effects.py#L714) | 730 |  |  |  | 728, 729, 736 | 729, 736 |

## [ninjax/side/property_effects.py](../ninjax/side/property_effects.py)

| Function | Loop | Branch | Tree | Writer | History | Boundary |
| --- | --- | --- | --- | --- | --- |
| [`set_types`](../ninjax/side/property_effects.py#L30) |  |  |  | 39, 40, 41 |  |  |
| [`type_move`](../ninjax/side/property_effects.py#L56) |  | 71 |  |  |  |  |
| [`color_change`](../ninjax/side/property_effects.py#L95) |  |  |  | 101 |  |  |
| [`_stage_move`](../ninjax/side/property_effects.py#L132) |  | 144 |  |  |  |  |
| [`stat_move`](../ninjax/side/property_effects.py#L155) |  | 157 |  |  |  |  |
| [`_write_move_bank`](../ninjax/side/property_effects.py#L166) |  |  | 170 |  |  |  |
| [`_save_and_write_bank`](../ninjax/side/property_effects.py#L206) |  |  | 213, 214 |  |  |  |
| [`restore_move_bank`](../ninjax/side/property_effects.py#L228) |  | 231 |  |  |  |  |
| [`_restore_copied`](../ninjax/side/property_effects.py#L234) |  |  | 239 |  |  |  |
| [`_copy_single_move`](../ninjax/side/property_effects.py#L256) |  | 262 | 260 | 263 |  |  |
| [`copy_move`](../ninjax/side/property_effects.py#L275) |  | 287 |  |  |  |  |
| [`_apply_transform`](../ninjax/side/property_effects.py#L292) |  | 314 |  | 315 |  |  |
| [`transform`](../ninjax/side/property_effects.py#L319) |  | 325 |  |  |  |  |
| [`toggle_hunger_form`](../ninjax/side/property_effects.py#L328) |  |  |  | 339 |  |  |

## [ninjax/side/residual_conditions.py](../ninjax/side/residual_conditions.py)

| Function | Loop | Branch | Tree | Writer | History | Boundary |
| --- | --- | --- | --- | --- | --- |
| [`clear_leech_seed`](../ninjax/side/residual_conditions.py#L43) |  |  |  | 47 |  |  |
| [`_curse`](../ninjax/side/residual_conditions.py#L115) |  | 122 |  |  |  |  |
| [`apply_residual_status`](../ninjax/side/residual_conditions.py#L151) |  | 157 |  | 161 |  |  |
| [`apply_residual_secondary`](../ninjax/side/residual_conditions.py#L165) |  |  |  | 176 |  |  |
| [`_syrup_tick`](../ninjax/side/residual_conditions.py#L179) |  |  |  | 193 |  |  |
| [`tick_syrup_bomb`](../ninjax/side/residual_conditions.py#L198) | 200 |  |  |  |  |  |
| [`_expire_yawn`](../ninjax/side/residual_conditions.py#L203) |  |  |  | 207 |  |  |
| [`_yawn_tick`](../ninjax/side/residual_conditions.py#L212) |  | 219 |  |  |  |  |
| [`tick_yawn`](../ninjax/side/residual_conditions.py#L223) | 225 |  |  |  |  |  |

## [ninjax/side/stat_effects.py](../ninjax/side/stat_effects.py)

| Function | Loop | Branch | Tree | Writer | History | Boundary |
| --- | --- | --- | --- | --- | --- |
| [`opposing_drop_response`](../ninjax/side/stat_effects.py#L27) |  | 33 |  |  |  |  |
| [`conditional_reduce_boosts`](../ninjax/side/stat_effects.py#L43) |  | 46 |  |  |  |  |
| [`_valid_stage`](../ninjax/side/stat_effects.py#L88) |  | 105 |  | 99 |  |  |
| [`stages`](../ninjax/side/stat_effects.py#L110) |  | 114 |  |  |  |  |
| [`stat_changes`](../ninjax/side/stat_effects.py#L120) | 133 |  |  |  | 126, 134 | 131, 134 |

## [ninjax/side/stat_healing.py](../ninjax/side/stat_healing.py)

| Function | Loop | Branch | Tree | Writer | History | Boundary |
| --- | --- | --- | --- | --- | --- |
| [`belly_drum`](../ninjax/side/stat_healing.py#L34) |  | 39 |  |  |  |  |
| [`stockpile`](../ninjax/side/stat_healing.py#L55) |  | 57 |  |  |  |  |
| [`swallow`](../ninjax/side/stat_healing.py#L80) |  | 83 |  |  |  |  |
| [`weather_heal`](../ninjax/side/stat_healing.py#L87) |  | 98 |  |  |  |  |
| [`strength_sap`](../ninjax/side/stat_healing.py#L102) |  | 109 |  |  |  |  |
| [`_strength_sap_apply`](../ninjax/side/stat_healing.py#L114) |  | 126 |  |  |  |  |

## [ninjax/side/state.py](../ninjax/side/state.py)

| Function | Loop | Branch | Tree | Writer | History | Boundary |
| --- | --- | --- | --- | --- | --- |
| [`__getitem__`](../ninjax/side/state.py#L312) |  |  | 315 |  |  |  |
| [`replace_row`](../ninjax/side/state.py#L317) |  |  | 320 |  |  |  |
| [`core`](../ninjax/side/state.py#L470) |  |  |  |  | 476 |  |
| [`__getitem__`](../ninjax/side/state.py#L500) |  |  | 510, 511, 512, 515 |  |  |  |
| [`replace_row`](../ninjax/side/state.py#L518) |  |  | 528, 529, 530, 533 |  |  |  |

## [ninjax/side/status_effects.py](../ninjax/side/status_effects.py)

| Function | Loop | Branch | Tree | Writer | History | Boundary |
| --- | --- | --- | --- | --- | --- |
| [`_apply_confusion_apply`](../ninjax/side/status_effects.py#L21) |  |  |  | 29 |  |  |
| [`apply_confusion`](../ninjax/side/status_effects.py#L68) |  | 75 |  |  |  |  |
| [`_write_status`](../ninjax/side/status_effects.py#L130) |  | 136 |  |  |  |  |
| [`_reveal_status_ability`](../ninjax/side/status_effects.py#L151) |  |  |  | 155 |  |  |
| [`_synchronize`](../ninjax/side/status_effects.py#L160) |  | 171 |  |  |  |  |
| [`_status_reaction_step`](../ninjax/side/status_effects.py#L193) |  | 196 |  |  |  |  |
| [`_after_status`](../ninjax/side/status_effects.py#L212) | 227 | 218 |  |  | 223, 229 | 226, 229 |
| [`set_status`](../ninjax/side/status_effects.py#L226) |  | 255, 260, 262 |  |  |  |  |

## [ninjax/side/trapping.py](../ninjax/side/trapping.py)

| Function | Loop | Branch | Tree | Writer | History | Boundary |
| --- | --- | --- | --- | --- | --- |
| [`apply_binding`](../ninjax/side/trapping.py#L69) |  | 87 |  |  |  |  |
| [`clear_source_linked`](../ninjax/side/trapping.py#L105) |  |  |  | 111, 113 |  |  |

## [ninjax/side/updates.py](../ninjax/side/updates.py)

| Function | Loop | Branch | Tree | Writer | History | Boundary |
| --- | --- | --- | --- | --- | --- |
| [`set_boosts`](../ninjax/side/updates.py#L24) |  |  |  | 30 |  |  |
| [`conditional_set_boosts`](../ninjax/side/updates.py#L80) |  | 82 |  |  |  |  |
| [`conditional_add_boosts`](../ninjax/side/updates.py#L87) |  | 89 |  |  |  |  |
| [`update_active`](../ninjax/side/updates.py#L95) |  |  |  | 103 |  |  |
| [`update_active_fields`](../ninjax/side/updates.py#L107) |  |  |  | 122 |  |  |
| [`clear_volatile_status`](../ninjax/side/updates.py#L127) |  |  | 129 |  |  |  |

## [ninjax/tree.py](../ninjax/tree.py)

| Function | Loop | Branch | Tree | Writer | History | Boundary |
| --- | --- | --- | --- | --- | --- |
| [`_index_tree`](../ninjax/tree.py#L20) |  |  | 26 |  |  |  |
| [`__getitem__`](../ninjax/tree.py#L30) |  |  | 36 |  |  |  |
| [`stack`](../ninjax/tree.py#L40) |  |  | 41 |  |  |  |
| [`broadcast_tree`](../ninjax/tree.py#L44) |  |  | 46 |  |  |  |

## [tools/staged/staged_action_gate_candidates.py](../tools/staged/staged_action_gate_candidates.py)

| Function | Loop | Branch | Tree | Writer | History | Boundary |
| --- | --- | --- | --- | --- | --- |
| [`_dispatch_live`](../tools/staged/staged_action_gate_candidates.py#L34) |  | 37, 39, 41 |  |  |  |  |

## [tools/staged/staged_condition_event_candidate.py](../tools/staged/staged_condition_event_candidate.py)

| Function | Loop | Branch | Tree | Writer | History | Boundary |
| --- | --- | --- | --- | --- | --- |
| [`capture_conditions_from_values`](../tools/staged/staged_condition_event_candidate.py#L40) |  |  |  |  | 42, 44 |  |

## [tools/staged/staged_damage_gate_candidate.py](../tools/staged/staged_damage_gate_candidate.py)

| Function | Loop | Branch | Tree | Writer | History | Boundary |
| --- | --- | --- | --- | --- | --- |
| [`_flat_damage`](../tools/staged/staged_damage_gate_candidate.py#L23) |  | 27 |  |  |  |  |

## [tools/staged/staged_event_donation.py](../tools/staged/staged_event_donation.py)

| Function | Loop | Branch | Tree | Writer | History | Boundary |
| --- | --- | --- | --- | --- | --- |
| [`copy_episode`](../tools/staged/staged_event_donation.py#L52) |  |  |  |  | 61, 63 |  |

## [tools/staged/staged_field_gate_candidate.py](../tools/staged/staged_field_gate_candidate.py)

| Function | Loop | Branch | Tree | Writer | History | Boundary |
| --- | --- | --- | --- | --- | --- |
| [`_finish_batch`](../tools/staged/staged_field_gate_candidate.py#L53) |  | 56 |  |  |  |  |

## [tools/staged/staged_forced_switch_gate_candidate.py](../tools/staged/staged_forced_switch_gate_candidate.py)

| Function | Loop | Branch | Tree | Writer | History | Boundary |
| --- | --- | --- | --- | --- | --- |
| [`_prepare_lane`](../tools/staged/staged_forced_switch_gate_candidate.py#L39) |  | 45, 52 |  |  |  |  |
| [`_finish_lane`](../tools/staged/staged_forced_switch_gate_candidate.py#L80) |  | 85 |  |  |  |  |
| [`_finish_batch`](../tools/staged/staged_forced_switch_gate_candidate.py#L93) |  | 98 |  |  |  |  |

## [tools/staged/staged_hp_residual_candidate.py](../tools/staged/staged_hp_residual_candidate.py)

| Function | Loop | Branch | Tree | Writer | History | Boundary |
| --- | --- | --- | --- | --- | --- |
| [`_flat_after_cures`](../tools/staged/staged_hp_residual_candidate.py#L43) |  | 46 |  |  |  |  |
| [`_after_cures_batch`](../tools/staged/staged_hp_residual_candidate.py#L50) |  | 56 |  |  |  |  |

## [tools/staged/staged_prepare_gate_candidate.py](../tools/staged/staged_prepare_gate_candidate.py)

| Function | Loop | Branch | Tree | Writer | History | Boundary |
| --- | --- | --- | --- | --- | --- |
| [`_clear_events`](../tools/staged/staged_prepare_gate_candidate.py#L21) |  |  | 25 |  | 23, 26 |  |
| [`_queue_lane`](../tools/staged/staged_prepare_gate_candidate.py#L34) |  | 36 |  |  |  |  |
| [`_replacement_lane`](../tools/staged/staged_prepare_gate_candidate.py#L39) |  | 41 |  |  |  |  |
| [`_finish_lane`](../tools/staged/staged_prepare_gate_candidate.py#L72) |  | 74 |  |  |  |  |
| [`_prepare_batch`](../tools/staged/staged_prepare_gate_candidate.py#L77) |  | 84, 86 |  |  |  |  |

## [tools/staged/staged_rare_gates.py](../tools/staged/staged_rare_gates.py)

| Function | Loop | Branch | Tree | Writer | History | Boundary |
| --- | --- | --- | --- | --- | --- |
| [`_gated_finish`](../tools/staged/staged_rare_gates.py#L57) |  | 61 |  |  |  |  |
| [`_switch_lane`](../tools/staged/staged_rare_gates.py#L64) |  | 68 |  |  |  |  |
| [`_recharge_lane`](../tools/staged/staged_rare_gates.py#L71) |  | 74 |  |  |  |  |
| [`_checkpoint_lane`](../tools/staged/staged_rare_gates.py#L94) |  | 96 |  |  |  |  |
| [`_gated_dispatch_other`](../tools/staged/staged_rare_gates.py#L100) |  | 106, 108 |  |  |  |  |

## [tools/staged/staged_pending_events.py](../tools/staged/staged_pending_events.py)

| Function | Loop | Branch | Tree | Writer | History | Boundary |
| --- | --- | --- | --- | --- | --- | --- |
| [`_commit_hit_recipient`](../ninjax/moves/hit_resolution.py#L72) |  | 79, 93 |  |  | 75, 78, 95 | 78, 95 |
| [`_replay_failed`](../tools/staged/staged_pending_events.py#L23) |  |  | 28, 30 |  | 31 |  |
| [`run_pending_route`](../tools/staged/staged_pending_events.py#L40) |  | 47 |  |  |  |  |
| [`_run_pending_route`](../tools/staged/staged_pending_events.py#L56) |  | 74 | 61 |  | 59, 62–65, 80 | 63, 80 |

## [tools/staged/staged_route_experiments.py](../tools/staged/staged_route_experiments.py)

| Function | Loop | Branch | Tree | Writer | History | Boundary |
| --- | --- | --- | --- | --- | --- |
| [`_gated_full`](../tools/staged/staged_route_experiments.py#L45) |  | 50 |  |  |  |  |
| [`_lane`](../tools/staged/staged_route_experiments.py#L54) |  | 58 |  |  |  |  |
| [`_gather_masked_status`](../tools/staged/staged_route_experiments.py#L81) |  |  | 86, 90 |  |  |  |
| [`_execute_masked_status`](../tools/staged/staged_route_experiments.py#L94) |  | 97 |  |  |  |  |
| [`_gather_status`](../tools/staged/staged_route_experiments.py#L101) |  |  | 108, 111 |  |  |  |
| [`compact_status`](../tools/staged/staged_route_experiments.py#L115) |  | 123 |  |  |  | 120 |
| [`_gated_compact`](../tools/staged/staged_route_experiments.py#L128) |  | 142 |  |  |  |  |

## [tools/staged/staged_secondary_candidates.py](../tools/staged/staged_secondary_candidates.py)

| Function | Loop | Branch | Tree | Writer | History | Boundary |
| --- | --- | --- | --- | --- | --- |
| [`_secondary_gated_damage`](../tools/staged/staged_secondary_candidates.py#L101) |  | 112 |  |  |  |  |

## [tools/benchmark_staged_step.py](../tools/benchmark_staged_step.py)

| Function | Loop | Branch | Tree | Writer | History | Boundary |
| --- | --- | --- | --- | --- | --- |
| [`start_turn`](../tools/benchmark_staged_step.py#L101) |  |  |  |  | 103 |  |
| [`prepare`](../tools/benchmark_staged_step.py#L112) |  | 115 |  |  |  |  |
| [`setup_action`](../tools/benchmark_staged_step.py#L119) |  | 127 |  |  |  | 131 |
| [`_snapshot`](../tools/benchmark_staged_step.py#L188) |  |  |  |  |  | 190 |
| [`_write_if`](../tools/benchmark_staged_step.py#L193) |  |  |  |  |  | 195 |
| [`_public_history`](../tools/benchmark_staged_step.py#L198) |  |  |  |  | 200 |  |
| [`attempt`](../tools/benchmark_staged_step.py#L203) |  |  |  |  |  | 208, 209 |
| [`select_move`](../tools/benchmark_staged_step.py#L216) |  | 222, 234 |  |  |  | 225, 226, 229, 230 |
| [`route_hit`](../tools/benchmark_staged_step.py#L240) |  | 247 |  |  |  | 244, 245, 248, 249, 251, 252, 256 |
| [`damage`](../tools/benchmark_staged_step.py#L259) |  | 266 |  |  |  |  |
| [`status`](../tools/benchmark_staged_step.py#L271) |  | 277 |  |  |  |  |
| [`_choose_pair`](../tools/benchmark_staged_step.py#L282) |  |  | 284 |  |  |  |
| [`_select_hit_history`](../tools/benchmark_staged_step.py#L287) |  |  | 290 |  |  |  |
| [`_finalize_hit_deferred_history`](../tools/benchmark_staged_step.py#L293) |  | 304 | 302, 308, 310 |  | 301, 303, 306, 307, 311, 312, 314 | 303, 313 |
| [`finalize_hit`](../tools/benchmark_staged_step.py#L317) |  | 325, 328 |  |  |  |  |
| [`_finalize_hit_original`](../tools/benchmark_staged_step.py#L346) |  | 350 |  |  |  |  |
| [`finalize_move`](../tools/benchmark_staged_step.py#L357) |  |  |  |  |  | 367, 370, 375, 378 |
| [`dispatch_other`](../tools/benchmark_staged_step.py#L381) |  | 388, 389, 390 |  |  |  |  |
| [`reject_action`](../tools/benchmark_staged_step.py#L402) |  |  |  |  | 404, 405 |  |
| [`retire_action`](../tools/benchmark_staged_step.py#L408) |  | 411 |  |  |  |  |
| [`finish`](../tools/benchmark_staged_step.py#L420) |  | 423 |  |  |  |  |
| [`to_host`](../tools/benchmark_staged_step.py#L447) |  |  | 453 |  |  |  |
| [`_project_events`](../tools/benchmark_staged_step.py#L485) |  |  | 492 |  |  |  |
| [`check_diagnostic_reference`](../tools/benchmark_staged_step.py#L499) |  |  | 520, 522 |  | 502, 503, 507 |  |
| [`repeat_lanes`](../tools/benchmark_staged_step.py#L526) |  |  | 529 |  |  |  |

## [tools/phase_six_damage.py](../tools/phase_six_damage.py)

| Function | Loop | Branch | Tree | Writer | History | Boundary |
| --- | --- | --- | --- | --- | --- |
| [`do_single_hit`](../tools/phase_six_damage.py#L25) |  | 41 |  |  |  |  |
| [`initialize_hit_sequence`](../tools/phase_six_damage.py#L53) |  | 66 |  |  |  |  |
| [`start_hit_sequence`](../tools/phase_six_damage.py#L77) |  | 85 |  |  |  |  |
| [`continue_hit_sequence`](../tools/phase_six_damage.py#L106) |  | 117 |  |  | 114, 115, 117 | 115 |
| [`_replay_continuation`](../tools/phase_six_damage.py#L122) |  |  |  |  | 126 |  |
| [`_commit_continuation`](../tools/phase_six_damage.py#L131) |  |  |  |  | 134 | 134 |
| [`_continue_hit_sequence_plain`](../tools/phase_six_damage.py#L138) | 145 |  |  |  |  |  |
| [`finish_hit_sequence`](../tools/phase_six_damage.py#L176) |  | 181, 187 |  |  |  |  |

## [tools/phase_six_runner.py](../tools/phase_six_runner.py)

| Function | Loop | Branch | Tree | Writer | History | Boundary |
| --- | --- | --- | --- | --- | --- |
| [`compact_update`](../tools/phase_six_runner.py#L68) |  |  | 71, 78 |  |  |  |
| [`gated_reduced_loop`](../tools/phase_six_runner.py#L128) |  | 130 |  |  |  |  |
| [`select_lanes`](../tools/phase_six_runner.py#L138) |  |  | 140 |  |  |  |
| [`finish_hits`](../tools/phase_six_runner.py#L145) |  |  | 148 |  |  |  |
| [`single_group`](../tools/phase_six_runner.py#L162) |  |  | 164 |  |  |  |
| [`device_continuation`](../tools/phase_six_runner.py#L227) |  |  |  |  | 236 | 236 |
| [`_device_continuation`](../tools/phase_six_runner.py#L199) |  | 224 |  |  |  |  |
| [`execute`](../tools/phase_six_runner.py#L204) |  | 222 |  |  |  |  |
| [`full`](../tools/phase_six_runner.py#L209) |  |  | 210 |  |  |  |
| [`compact`](../tools/phase_six_runner.py#L212) |  | 213 | 215 |  |  |  |

## [tools/event_rollout_common.py](../tools/event_rollout_common.py)

| Function | Loop | Branch | Tree | Writer | History | Boundary |
| --- | --- | --- | --- | --- | --- |
| [`lane`](../tools/event_rollout_common.py#L112) |  |  | 114 |  |  |  |
| [`check_first`](../tools/event_rollout_common.py#L117) |  |  | 149 |  |  |  |

## [tools/event_rollout.py](../tools/event_rollout.py)

| Function | Loop | Branch | Tree | Writer | History | Boundary |
| --- | --- | --- | --- | --- | --- |
| [`collect`](../tools/event_rollout.py#L22) |  |  |  |  | 56 |  |
