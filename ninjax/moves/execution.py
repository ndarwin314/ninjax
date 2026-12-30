"""Move selection bookkeeping, called moves and special execution setup.

State and PRNG keys remain explicit; callbacks are module-level pure functions.
"""

from functools import lru_cache, partial
from typing import Tuple

import chex
import jax
import jax.numpy as jnp
import jax.random as random

from ninjax.ability_effects import prepare_type_change
from ninjax.ability_rules import counts_as_asleep
from ninjax.enums.abilities import AbilityEnum
from ninjax.enums.field import WeatherEnum
from ninjax.enums.items import ItemEnum
from ninjax.enums.moves import MoveFlags, MoveType, SemiInvulnerability
from ninjax.enums.pokemon import StatEnum, Status
from ninjax.moves.catalogue import MoveSlots
from ninjax.moves.finalization import _struggle_recoil, finish_attempt
from ninjax.moves.locked import update_lock
from ninjax.moves.properties import effective_move
from ninjax.moves.routing import _apply_move_effects, ignore_target_ability, move_misses
from ninjax.records.pending import commit_pending, empty_pending
from ninjax.records.events import Cause, EventKind, emit
from ninjax.records.hits import HitOutcome, HitResults, record_hit
from ninjax.restrictions import gravity_blocks_move, move_blocked_at_execution
from ninjax.side.faint_effects import clear_destiny_bond, direct_faint
from ninjax.side.electric_charge import consume_electric_charge
from ninjax.side.form_effects import catch_gulp_missile
from ninjax.side.item_effects import consume, held_item_active, leppa_berry
from ninjax.side.property_effects import _pack_bank, _unpack_bank
from ninjax.side.queries import ability_against_move, effective_weather, is_choice_item
from ninjax.side.state import BattleState
from ninjax.side.updates import add_boosts, update_active_fields
from ninjax.teams.construction import CATALOGUE, make_move
from ninjax.moves.support import SUPPORTED_MOVES


def _successful_check(k):
    """Return success without consuming a random key."""
    return (k, jnp.bool_(True))


def _identity(x):
    """Preserve the operand when a conditional effect is skipped."""
    return x


def _unchanged_key_state(k, s):
    """Skip an effect without advancing the key or changing state."""
    return (k, s)


def _ready_selected_move(k, s, p, i):
    """Allow hit resolution without further selection preparation."""
    return (k, s, jnp.bool_(True))


def _unchanged_selected_move(k, s, p, i):
    """Skip a selected move while accepting its player and slot operands."""
    return (k, s)


def move_interrupted(key: chex.PRNGKey, state: BattleState, attacker_index: int, move_index: int,
                     *, move=None, struggle=False) -> Tuple[chex.PRNGKey, BattleState]:
    """End action-scoped volatiles and report a before-move interruption."""

    state = clear_destiny_bond(state, attacker_index)
    if move is None:
        move = state.active_moves(attacker_index, move_index)
    move = effective_move(state, attacker_index, move)
    state = consume_electric_charge(state, attacker_index, move, enabled=~jnp.asarray(struggle))
    # TODO: eventually we will need to figure out we handle observations and include it here
    return key, emit(state, EventKind.INTERRUPTED, attacker_index)


def _release_charged_move(k, s, p, i):
    """Announce a released charge without consuming PP or changing type."""

    s = clear_destiny_bond(s, p)
    return k, emit(s, EventKind.MOVE, p, detail=s.event_context.move_id)


def _prepare_selected_or_released_move(k, s, p, i, *, continued):
    """Choose ordinary PP bookkeeping or charged-move release bookkeeping."""
    return jax.lax.cond(continued, _release_charged_move, _prepare_selected_or_dancer_use, k, s, p, i)


def _prepare_selected_or_dancer_use(key, state, player, index):
    """Select the ordinary paid action or Dancer's external execution."""
    return jax.lax.cond(state.volatile_status.queued_move.dancer_execution[player, 0],
                        _prepare_dancer_use, _prepare_move_use, key, state, player, index)


def _prepare_dancer_use(key, state, player, index):
    """Prepare an external dance without changing a move slot's PP or history."""
    move = state.active_moves(player, index)
    state = clear_destiny_bond(state, player)
    state = state.replace(hit_results=HitResults.empty(), event_context=state.event_context.replace(
        source=jnp.asarray(player, jnp.int32), move_id=move.identifier[0], cause=jnp.int32(Cause.MOVE)))
    v = state.volatile_status
    state = state.replace(volatile_status=v.replace(called_move=v.called_move.replace(
        sleep_talk_succeeded=v.called_move.sleep_talk_succeeded.at[player, 0].set(False))))
    state = _prepare_move_type_change(state, attacker_index=player, move=move)
    return key, emit(state, EventKind.MOVE, player, detail=move.identifier[0])


def move_used(key, state: BattleState, attacker_index, move_index, continued=False, struggle=False):
    """Prepare a selection, release or forced Struggle for one hit pipeline.

    A charge release has already paid PP and established its move context in
    the action scheduler. It skips selection bookkeeping and charge setup.
    """
    key, state = jax.lax.cond(
        struggle,
        _prepare_struggle_use,
        partial(_prepare_selected_or_released_move, continued=continued),
        key,
        state,
        attacker_index,
        move_index,
    )
    move = state.active_move_slots(attacker_index, move_index)
    key, state = _execute_selected_or_called_move(key, state, attacker_index, move_index,
        ~jnp.asarray(struggle) & ~jnp.asarray(continued) & (move.identifier[0] == 214) & move.implemented[0], continued)
    # Release keeps concealment during its own execution, then ends it even
    # when called directly instead of through the battle action scheduler.
    v = state.volatile_status
    state = state.replace(volatile_status=v.replace(continuation=v.continuation.replace(semi_invulnerability=
        v.continuation.semi_invulnerability.at[attacker_index, 0].set(jnp.where(
            continued, SemiInvulnerability.NONE, v.continuation.semi_invulnerability[attacker_index, 0])))))
    hit = state.hit_results[0].outcome == HitOutcome.HIT
    history = state.events
    # Direct Struggle recoil can emit HP and a faint or Sitrus healing.
    state = state.replace(events=empty_pending(4))
    state = jax.lax.cond(struggle & hit, partial(_struggle_recoil, player=attacker_index), _identity, state)
    return key, state.replace(events=commit_pending(history, state.events))


def _prepare_struggle_use(key, state, player, unused_index):
    """Announce forced Struggle and invalidate Encore/Disable move history."""

    state = clear_destiny_bond(state, player)
    v = state.volatile_status
    state = state.replace(
        hit_results=HitResults.empty(),
        event_context=state.event_context.replace(move_id=jnp.int32(-1)),
        volatile_status=v.replace(move_history=v.move_history.replace(last_move_id=v.move_history.last_move_id.at[player, 0].set(0))))
    return key, emit(state, EventKind.MOVE, player, detail=-1)


def _clear_move_destiny_bond(s, *, attacker_index):
    """End the previous Destiny Bond before another move is attempted."""

    return clear_destiny_bond(s, attacker_index)


def _prepare_move_type_change(s, *, attacker_index, move):
    """Apply Protean or Libero using the effective selected move."""

    return prepare_type_change(s, attacker_index, effective_move(s, attacker_index, move))


def _prepare_move_use(key, state: BattleState, attacker_index, move_index):
    """Consume one PP and establish ordinary selected-move bookkeeping.

    Unsupported moves consume PP but otherwise take the no-effect branch. The
    caller is responsible for ensuring the selected move has PP remaining.
    """
    move = state.active_moves(attacker_index, move_index)

    state = jax.lax.cond(
        move.identifier[0] != 194,
        partial(_clear_move_destiny_bond, attacker_index=attacker_index),
        _identity,
        state,
    )

    # Defrost-flagged moves thaw the user only when the move actually executes.
    mon = state.active[attacker_index]
    thaw = move.defrost & (mon.status == Status.FREEZE)
    state = update_active_fields(state, attacker_index, status=jnp.where(thaw, Status.NONE, mon.status))

    v = state.volatile_status
    state = state.replace(volatile_status=v.replace(
        move_history=v.move_history.replace(last_move_id=v.move_history.last_move_id.at[attacker_index, 0].set(move.identifier[0])),
        called_move=v.called_move.replace(
            called_move_id=v.called_move.called_move_id.at[attacker_index, 0].set(0),
            continuation_slot=v.called_move.continuation_slot.at[attacker_index, 0].set(-1))))

    state = state.replace(
        hit_results=HitResults.empty(),
        event_context=state.event_context.replace(
            source=jnp.asarray(attacker_index, jnp.int32),
            move_id=move.identifier[0],
            cause=jnp.int32(Cause.MOVE)))
    state = emit(state, EventKind.MOVE, attacker_index, detail=move.identifier[0])

    choice = is_choice_item(state.active.item[attacker_index, 0]) & held_item_active(state, attacker_index)
    lock = state.volatile_status.restrictions.choice_lock
    state = state.replace(volatile_status=state.volatile_status.replace(restrictions=state.volatile_status.restrictions.replace(choice_lock=lock.at[attacker_index, 0].set(
        jnp.where(choice & (lock[attacker_index, 0] < 0), move_index, lock[attacker_index, 0])))))
    # Moves that call other moves do not themselves activate Protean/Libero.
    state = jax.lax.cond(
        (move.identifier[0] == 214) | (move.identifier[0] == 383) | (move.identifier[0] == 118),
        _identity,
        partial(_prepare_move_type_change, attacker_index=attacker_index, move=move),
        state,
    )
    # PP is the only modified move leaf; avoid writing the other metadata back.
    slot = state.active_index[attacker_index, 0]
    moves = state.team.moves
    pp = moves.current_pp[attacker_index, slot, move_index]
    state = state.replace(team=state.team.replace(moves=moves.replace(
        current_pp=moves.current_pp.at[attacker_index, slot, move_index].set(jnp.maximum(0, pp - 1)))),
        used_move_ids=state.used_move_ids.at[attacker_index, slot, move_index].set(move.identifier[0]))
    return key, state


def _detonate_explosion(k, s, *, p):
    """Save source HP for damage calculation and commit its faint."""

    v = s.volatile_status
    s = s.replace(volatile_status=v.replace(explosion_hp=v.explosion_hp.at[p, 0].set(s.active.current_hp[p, 0])))
    s = direct_faint(s, p, p, Cause.SELF_KO)
    return k, s, jnp.bool_(True)


def _block_explosion(k, s, *, damp_users, p):
    """Reveal the Damp ability that prevented the explosion."""
    owner = jnp.argmax(damp_users)
    slot = s.active_index[owner, 0]
    s = s.replace(known_abilities=s.known_abilities.at[owner, slot].set(AbilityEnum.DAMP))
    s = emit(s, EventKind.ABILITY, owner, detail=AbilityEnum.DAMP)
    return k, record_hit(s, 0, 1-p, HitOutcome.BLOCKED), jnp.bool_(False)


def _prepare_explosion(k, s, p, i, *, move=None):
    """Damp prevents execution; otherwise commit self-faint before the hit."""
    target = 1 - p
    if move is None:
        move = s.active_moves(p, i)
    move = ignore_target_ability(s, p, move)
    abilities = s.ability[:, 0].at[target].set(ability_against_move(s, target, move)[0])
    damp_users = (abilities == AbilityEnum.DAMP) & (s.active.current_hp[:, 0] > 0)
    damp = jnp.any(damp_users)
    return jax.lax.cond(
        damp,
        partial(_block_explosion, damp_users=damp_users, p=p),
        partial(_detonate_explosion, p=p),
        k,
        s,
    )


def _fail_selected_move(k, s, p, i, *, move):
    """Record an explicit move failure after PP has been consumed."""
    s = record_hit(s, 0, 1-p, HitOutcome.FAILED)
    return k, emit(s, EventKind.MOVE_FAILED, p, detail=move.identifier[0]), jnp.bool_(False)


def _apply_selected_move(k, s, *, move, struggle, attacker_index, move_index):
    """Keep accuracy, immunity, status and damage resolution in one branch."""
    return jax.lax.cond(move.implemented[0] | struggle, partial(_apply_move_effects, move=move), move_misses,
                        k, s, attacker_index, move_index)


def _clear_explosion_hp(s, *, attacker_index):
    """Discard the pre-faint HP after the shared hit pipeline returns."""
    v = s.volatile_status
    return s.replace(volatile_status=v.replace(explosion_hp=v.explosion_hp.at[attacker_index, 0].set(0)))


@jax.jit
def dispatch_selected_move(key, state, attacker_index, move_index, continued=False, *, caller_bypass=False):
    """Prepare a paid-for/called move or release, then share one hit path.

    The scalar ``continued`` flag bypasses initial charge setup and ordinary
    attempt finalization; release bookkeeping was handled by the scheduler.
    """
    struggle = state.event_context.move_id == -1
    move = state.active_moves(attacker_index, move_index)
    attempted_move = effective_move(state, attacker_index, move)
    explosion = move.detonates[0] & move.implemented[0]
    charge_move = jnp.isin(move.identifier[0], jnp.array([19, 76, 91, 143, 291, 340, 467, 553, 554, 566, 669, 800, 905])) & move.implemented[0]

    v = state.volatile_status
    target = 1-attacker_index
    first_turn_only = (move.identifier[0] == 252) | (move.identifier[0] == 660)
    fake_fails = first_turn_only & (v.move_history.active_move_actions[attacker_index, 0] > 1)
    needs_pending_attack = (move.identifier[0] == 389) | (move.identifier[0] == 909) | (move.identifier[0] == 918)
    sucker_fails = needs_pending_attack & (~v.queued_move.pending_move[target, 0] |
        (v.queued_move.pending_move_type[target, 0] == MoveType.STATUS) |
        (v.queued_move.pending_actor_slot[target, 0] != state.active_index[target, 0]))
    # Upper Hand also requires the queued opposing attack to have positive priority.
    sucker_fails |= (move.identifier[0] == 918) & (v.queued_move.queued_priority[target, 0] <= 0)


    # Releases and Struggle bypass initial failure/charge checks. Preserve
    # that priority before selecting Explosion or Electro Shot preparation.
    called = ~v.queued_move.dancer_execution[attacker_index, 0] & (v.called_move.called_move_id[attacker_index, 0] != 0) & (
        v.called_move.called_move_id[attacker_index, 0] == move.identifier[0])
    # A called execution starts with the caller's ignoreAbility setting.
    # Its own effective attack ability can then set the flag during preparation.
    caller_flags = (move.move_flags & ~int(MoveFlags.IGNORE_ABILITY)) | jnp.where(
        caller_bypass, int(MoveFlags.IGNORE_ABILITY), 0)
    move = move.replace(move_flags=jnp.where(called & ~jnp.asarray(continued), caller_flags, move.move_flags))
    called_blocked = called & (move_blocked_at_execution(state, attacker_index, move, called=True) |
                               gravity_blocks_move(move.identifier[0], state.gravity_duration))
    branch = jnp.select(
        (continued | struggle, fake_fails | sucker_fails | called_blocked, explosion, charge_move),
        (0, 1, 2, 3), default=0)
    key, state, ready = jax.lax.switch(
        branch,
        (_ready_selected_move, partial(_fail_selected_move, move=move),
         partial(_prepare_explosion, move=move), prepare_charge_move),
        key,
        state,
        attacker_index,
        move_index,
    )

    key, state = jax.lax.cond(
        ready,
        partial(
            _apply_selected_move,
            move=move,
            struggle=struggle,
            attacker_index=attacker_index,
            move_index=move_index,
        ),
        _unchanged_key_state,
        key,
        state,
    )
    # A copied Petal Dance may sample a rampage duration, but Dancer does
    # not acquire a new repeat lock or overwrite an existing one.
    lock = state.volatile_status.continuation.locked
    history = state.events
    # Lock cleanup can confuse and trigger Lum. Failed-attempt cleanup has
    # a 24-row bound, and consuming Charge contributes one more row.
    state = state.replace(events=empty_pending(min(30, history.data.shape[0])))
    dancing = state.volatile_status.queued_move.dancer_execution[attacker_index, 0]
    existing = lock.move_id[attacker_index, 0] != 0
    key, state = jax.lax.cond(
        dancing & existing, _unchanged_key_state,
        partial(update_lock, player=attacker_index, move=move, continued=continued), key, state)
    v = state.volatile_status
    preserved = jax.tree.map(partial(jnp.where, dancing), lock, v.continuation.locked)
    state = state.replace(volatile_status=v.replace(continuation=v.continuation.replace(locked=preserved)))
    # Explosion's saved HP is action-local, even when the target was unaffected.
    state = jax.lax.cond(
        explosion & ready & ~struggle,
        partial(_clear_explosion_hp, attacker_index=attacker_index),
        _identity,
        state,
    )
    state = jax.lax.cond(
        continued | struggle,
        _identity,
        partial(finish_attempt, player=attacker_index, move=move),
        state,
    )
    state = consume_electric_charge(state, attacker_index, attempted_move, enabled=~struggle)
    return key, state.replace(events=commit_pending(history, state.events))


def _fail_sleep_talk(k, s, *, player, move_index):
    """Sleep Talk fails awake or without any callable moves."""
    s = record_hit(s, 0, player, HitOutcome.FAILED)
    return k, emit(s, EventKind.MOVE_FAILED, player, detail=214), jnp.asarray(move_index, jnp.int32), jnp.bool_(False)


def _select_sleep_talk_move(k, s, *, eligible, player):
    """Select a move and establish its priority, sleep and public context."""
    k, select_key = random.split(k)
    # Keep the selected slot aligned with the action's int32 index, also
    # when a caller enables JAX's 64-bit default integer mode.
    selected = random.categorical(select_key, jnp.where(eligible, 0., -jnp.inf)).astype(jnp.int32)
    called = s.active_moves(player, selected)
    v = s.volatile_status
    s = s.replace(
        event_context=s.event_context.replace(move_id=called.identifier[0]),
        volatile_status=v.replace(
            called_move=v.called_move.replace(
                sleep_talk_active=v.called_move.sleep_talk_active.at[player, 0].set(True),
                sleep_talk_succeeded=v.called_move.sleep_talk_succeeded.at[player, 0].set(True),
                called_move_id=v.called_move.called_move_id.at[player, 0].set(called.identifier[0])),
            queued_move=v.queued_move.replace(
                encore_overridden=v.queued_move.encore_overridden.at[player, 0].set(True))))

    s = prepare_type_change(s, player, effective_move(s, player, called))
    s = emit(s, EventKind.MOVE, player, detail=called.identifier[0])
    return k, s, selected, jnp.bool_(True)


def _prepare_sleep_talk(key, state, player, move_index):
    """Return a called slot and execution flag without entering the hit pipeline."""
    moves = state.active_move_slots(player)
    asleep = counts_as_asleep(state.active.status[player, 0], state.ability[player, 0])
    eligible = moves.sleep_talk_eligible[:, 0] & moves.implemented[:, 0] & (moves.identifier[:, 0] != 0) & (moves.identifier[:, 0] != 214)
    eligible &= jnp.arange(4) != move_index
    v = state.volatile_status
    state = state.replace(volatile_status=v.replace(called_move=v.called_move.replace(sleep_talk_succeeded=v.called_move.sleep_talk_succeeded.at[player, 0].set(False))))
    return jax.lax.cond(
        asleep & jnp.any(eligible),
        partial(_select_sleep_talk_move, eligible=eligible, player=player),
        partial(_fail_sleep_talk, player=player, move_index=move_index),
        key,
        state,
    )


def _use_selected_slot(k, s, p, i):
    """Retain the selected int32 slot when Sleep Talk is not being used."""
    return (k, s, jnp.asarray(i, jnp.int32), jnp.bool_(True))


def _remember_executed_move(state, move):
    """Retain the most recently attempted move independently of the move bank."""
    if isinstance(move, MoveSlots):
        empty = move.zeros(())
        saved = jax.tree.map(lambda value, zero: jnp.where(state.event_context.move_id == -1, zero, value),
                             move, empty)
        return state.replace(last_executed_move=saved)
    packed = _pack_bank(move)
    return state.replace(last_executed_move=jnp.where(state.event_context.move_id == -1, 0, packed))


@lru_cache(maxsize=1)
def _metronome_candidates():
    """Return reviewed Metronome choices in stable numeric move order."""
    return tuple(sorted((entry['num'], name) for name, entry in CATALOGUE.items()
                        if name in SUPPORTED_MOVES and entry.get('flags', {}).get('metronome')))


@lru_cache(maxsize=1)
def _metronome_pool():
    """Pack the reviewed singles moves that the catalogue lets Metronome call."""
    return jnp.stack(tuple(_pack_bank(make_move(name)) for _, name in _metronome_candidates()))


def _sample_called_move(key, state, *, reference):
    """Draw a single packed Metronome choice with the battle key."""
    # The catalogue is immutable host data. Its projection must happen outside
    # the trace so JAX sees one constant array rather than hundreds of builders.
    if isinstance(reference, MoveSlots):
        choices = jnp.asarray(tuple(identifier for identifier, _ in _metronome_candidates()), jnp.int32)
    else:
        with jax.ensure_compile_time_eval():
            choices = _metronome_pool()
    key, sample = random.split(key)
    index = random.randint(sample, (), 0, choices.shape[0])
    if isinstance(reference, MoveSlots):
        return key, reference.from_id(jnp.reshape(choices[index], (1,)))
    return key, _unpack_bank(choices[index], reference)


def _previous_called_move(key, state, *, reference):
    """Read the previous move for Copycat without advancing the key."""
    if isinstance(reference, MoveSlots):
        return key, state.last_executed_move
    return key, _unpack_bank(state.last_executed_move, reference)


def continuation_slot(state, player, identifier):
    """Find a release in the user's own slot or its original caller slot."""
    caller = state.volatile_status.called_move.continuation_slot[player, 0]
    slots = state.active_move_field('identifier', player)[:, 0]
    return jnp.where(caller >= 0, caller, jnp.argmax(slots == identifier)).astype(jnp.int32)


def continuation_move(state, player, identifier, index):
    """Read the retained called move for charging or repeating outside the bank."""
    original = state.active_move_slots(player, index)
    called = state.called_continuations[player]
    if not isinstance(called, MoveSlots):
        called = _unpack_bank(called, original)
    eligible = ((state.volatile_status.called_move.continuation_slot[player, 0] >= 0) &
                (identifier != 0) & (called.identifier[0] == identifier))
    return state.resolve_move(jax.tree.map(partial(_choose_move_leaf, match=eligible), called, original))


def _choose_move_leaf(called, original, *, match):
    """Select a retained called-move leaf or the corresponding bank leaf."""
    return jnp.where(match, called, original)


def _remember_called_continuation(state, *, player, index, called):
    """Keep a called move only while its charge or repeat remains active."""
    v = state.volatile_status
    c = v.continuation
    ident = called.identifier[0]
    active = (c.charging_move_id[player, 0] == ident) | (c.locked.move_id[player, 0] == ident)
    if isinstance(called, MoveSlots):
        retained = jax.tree.map(lambda table, value: table.at[player].set(value),
                                state.called_continuations, called)
    else:
        retained = state.called_continuations.at[player].set(_pack_bank(called))
    return state.replace(called_continuations=retained,
        volatile_status=v.replace(called_move=v.called_move.replace(
            continuation_slot=v.called_move.continuation_slot.at[player, 0].set(jnp.where(active, index, -1)))))


def _replace_move_slot(bank, move, *, player, slot, index):
    """Temporarily write one called move into an active Pokémon's move bank."""
    return bank.at[player, slot, index].set(move)


def _restore_called_slot(bank, original, *, player, slot, index, unchanged):
    """Restore the caller's move unless the called move replaced that slot."""
    return bank.at[player, slot, index].set(
        jnp.where(unchanged, original, bank[player, slot, index]))


def _restore_sleep_talk_context(s, *, old_move, player, old_override):
    """Restore Sleep Talk's event and Encore context after success or failure."""
    v = s.volatile_status
    return s.replace(
        event_context=s.event_context.replace(move_id=old_move),
        volatile_status=v.replace(
            called_move=v.called_move.replace(sleep_talk_active=v.called_move.sleep_talk_active.at[player, 0].set(False)),
            queued_move=v.queued_move.replace(
                encore_overridden=v.queued_move.encore_overridden.at[player, 0].set(old_override))))


def _install_called_move(state, *, player, index, called, continued):
    """Temporarily install the selected previous move for the shared dispatch."""
    slot = state.active_index[player, 0]
    original = state.active_move_slots(player, index)
    resolved_called = state.resolve_move(called)
    moves = jax.tree.map(partial(_replace_move_slot, player=player, slot=slot, index=index),
                         state.team.moves, called)
    state = state.replace(team=state.team.replace(moves=moves),
        event_context=state.event_context.replace(move_id=called.identifier[0]))
    v = state.volatile_status
    state = state.replace(volatile_status=v.replace(
        called_move=v.called_move.replace(
            called_move_id=v.called_move.called_move_id.at[player, 0].set(called.identifier[0]),
            temporary_slot=v.called_move.temporary_slot.at[player, 0].set(index),
            caller_id=v.called_move.caller_id.at[player, 0].set(original.identifier[0]),
            caller_implemented=v.called_move.caller_implemented.at[player, 0].set(original.implemented[0]),
            caller_pp=v.called_move.caller_pp.at[player, 0].set(original.current_pp[0]),
            caller_max_pp=v.called_move.caller_max_pp.at[player, 0].set(original.max_pp[0])),
        queued_move=v.queued_move.replace(encore_overridden=v.queued_move.encore_overridden.at[player, 0].set(True))))
    # The release has already announced the move and must not run Protean twice.
    state = jax.lax.cond(continued, _identity,
        partial(_prepare_move_type_change, attacker_index=player, move=resolved_called), state)
    return emit(state, EventKind.MOVE, player, detail=called.identifier[0], enabled=~jnp.asarray(continued))


def _restore_copycat(state, *, player, slot, index, original, identifier, old_move):
    """Restore the caller's slot unless the called move replaced its identity."""
    moves = state.team.moves
    installed_id = (moves[player, slot, index].identifier[0] if isinstance(moves, MoveSlots)
                    else moves.identifier[player, slot, index, 0])
    unchanged = installed_id == identifier
    v = state.volatile_status
    original = original.replace(current_pp=jnp.reshape(v.called_move.caller_pp[player, 0], (1,)))
    moves = jax.tree.map(partial(_restore_called_slot, player=player, slot=slot,
                                 index=index, unchanged=unchanged), state.team.moves, original)
    return state.replace(team=state.team.replace(moves=moves), volatile_status=v.replace(
                             called_move=v.called_move.replace(
                                 temporary_slot=v.called_move.temporary_slot.at[player, 0].set(-1))),
                         event_context=state.event_context.replace(move_id=old_move))


def _charge_pressure(state, player, move_index, move, enabled):
    """Deduct the opposing Pressure holder's extra PP from the caller's slot."""
    target = 1 - player
    applies = (enabled & move.pressure_target[0] &
               (state.ability[target, 0] == AbilityEnum.PRESSURE) &
               (state.active_field('current_hp', target)[0] > 0))
    slot = state.active_index[player, 0]
    moves = state.team.moves
    pp = moves.current_pp[player, slot, move_index]
    current_pp = moves.current_pp.at[player, slot, move_index].set(jnp.maximum(0, pp - applies))
    return state.replace(team=state.team.replace(moves=moves.replace(current_pp=current_pp)))


def _execute_selected_or_called_move(key, state, player, move_index, sleep_talk, continued=False):
    """Select a move, dispatch once, and restore any temporary caller slot."""
    old_move = state.event_context.move_id
    old_override = state.volatile_status.queued_move.encore_overridden[player, 0]
    caller = state.active_moves(player, move_index)
    caller_bypass = ignore_target_ability(state, player, caller).ignore_ability[0]
    key, state, selected, ready = jax.lax.cond(sleep_talk, _prepare_sleep_talk,
        _use_selected_slot, key, state, player, move_index)
    original = state.active_move_slots(player, selected)
    selected_now = ~jnp.asarray(continued) & (old_move != -1) & original.implemented[0]
    copycat = selected_now & (original.identifier[0] == 383)
    metronome = selected_now & (original.identifier[0] == 118)
    key, candidate = jax.lax.cond(metronome & ready, partial(_sample_called_move, reference=original),
        partial(_previous_called_move, reference=original), key, state)
    bound = jnp.asarray(continued) & (state.volatile_status.called_move.continuation_slot[player, 0] >= 0)
    called = jax.lax.cond(bound, partial(_unpack_bound_move, reference=original), _identity_move,
                          state.called_continuations[player], candidate)
    allowed = ((called.identifier[0] > 0) & called.implemented[0] &
               (metronome | ((called.move_flags[0] & MoveFlags.FAIL_COPYCAT) == 0)))
    install = ready & (bound | ((copycat | metronome) & allowed))
    failed = ready & (copycat | metronome) & ~allowed
    slot = state.active_index[player, 0]
    state = jax.lax.cond(failed, partial(_record_call_failure, player=player, identifier=original.identifier[0]), _identity, state)
    pressure_move = jax.tree.map(partial(_choose_move_leaf, match=install), called, original)
    pressure_enabled = (ready & ~failed & ~jnp.asarray(continued) & (old_move != -1) &
                        ~state.volatile_status.queued_move.dancer_execution[player, 0])
    state = _charge_pressure(state, player, move_index, pressure_move, pressure_enabled)
    # Copycat and Metronome overwrite their own slot temporarily. Preserve the
    # caller's post-Pressure PP in the snapshot that will be restored.
    original = state.active_move_slots(player, selected)
    state = jax.lax.cond(install,
        partial(_install_called_move, player=player, index=selected, called=called, continued=continued), _identity, state)
    active_move = state.active_move_slots(player, selected)
    fallback = state.active_move_slots(player, move_index)
    remembered = jax.tree.map(partial(_choose_move_leaf, match=ready), active_move, fallback)
    state = _remember_executed_move(state, move=remembered)
    key, state = jax.lax.cond(ready & ~failed,
        partial(dispatch_selected_move, continued=continued, caller_bypass=caller_bypass), _unchanged_selected_move,
        key, state, player, selected)
    return _finish_called_move(key, state, player, selected, ready, install, called, slot,
                               original, old_move, old_override, sleep_talk)


def _finish_called_move(key, state, player, selected, ready, install, called, slot,
                        original, old_move, old_override, sleep_talk):
    """Restore caller bookkeeping without selecting the event history.

    Leppa runs on the restored caller slot. Commit its buffered rows after
    restoring context, using the original writer and any speculative gate.
    """
    core = jax.lax.cond(install, partial(_remember_called_continuation, player=player,
        index=selected, called=called), _identity, state.core())
    core = jax.lax.cond(install,
        partial(_restore_copycat, player=player, slot=slot, index=selected,
                original=original, identifier=called.identifier[0], old_move=old_move),
        _identity, core)
    history = state.events
    # Leppa consumption and optional Cheek Pouch healing precede context restoration.
    state = leppa_berry(core.replace(events=empty_pending(2)), player)
    core = jax.lax.cond(
        (sleep_talk & ready) | install,
        partial(_restore_sleep_talk_context, old_move=old_move, player=player, old_override=old_override),
        _identity, state.core())
    return key, core.replace(events=commit_pending(history, state.events))


def _identity_move(data, candidate):
    """Keep the freshly chosen move when no forced call remains."""
    return candidate


def _unpack_bound_move(data, candidate, *, reference):
    """Decode the stored move in the caller slot's leaf layout."""
    if isinstance(data, MoveSlots):
        return data
    return _unpack_bank(data, reference)


def _record_call_failure(state, *, player, identifier):
    """Mark an attempt that has no eligible move in global history."""
    state = record_hit(state, 0, player, HitOutcome.FAILED)
    return emit(state, EventKind.MOVE_FAILED, player, detail=identifier)


def execute_sleep_talk(key, state, player, move_index):
    """Call an eligible move without spending its PP, using the shared executor."""
    return _execute_selected_or_called_move(key, state, player, move_index, jnp.bool_(True))


def _charge_selected_move(k, s, *, player, identifier):
    """Remember the move and original target without attempting a hit."""
    v = s.volatile_status
    location = jnp.select(((identifier == 19) | (identifier == 340), identifier == 91,
                           identifier == 291, (identifier == 467) | (identifier == 566)),
                          (SemiInvulnerability.AIRBORNE, SemiInvulnerability.UNDERGROUND,
                           SemiInvulnerability.UNDERWATER, SemiInvulnerability.VANISHED),
                          default=SemiInvulnerability.NONE)
    s = s.replace(volatile_status=v.replace(
        continuation=v.continuation.replace(
            charging_move_id=v.continuation.charging_move_id.at[player, 0].set(identifier),
            semi_invulnerability=v.continuation.semi_invulnerability.at[player, 0].set(location),
            charge_target_side=v.continuation.charge_target_side.at[player, 0].set(1-player),
            charge_target_position=v.continuation.charge_target_position.at[player, 0].set(0))))
    return k, emit(s, EventKind.CONDITION, player, detail=14, before=0, after=identifier)


def prepare_charge_move(key, state, player, index):
    """Apply first-turn effects, then charge or attack immediately.

    Weather shortcuts precede Power Herb so favorable weather preserves it.
    The forced continuation skips this helper and therefore never repeats boosts.
    """
    identifier = state.active_move_slots(player, index).identifier[0]
    state = catch_gulp_missile(state, player, identifier == 291)
    boost = (identifier == 905) | (identifier == 800)
    state = jax.lax.cond(boost, partial(add_boosts, side_idx=player, idx=StatEnum.SPECIAL_ATTACK, val=1), _identity, state)
    weather = effective_weather(state.weather.weather, state.ability, state.active.current_hp)
    weather_ready = ((identifier == 905) & (weather == WeatherEnum.RAIN)) | (((identifier == 76) | (identifier == 669)) & (weather == WeatherEnum.SUN))
    herb = (state.active.item[player, 0] == ItemEnum.POWER_HERB) & ~weather_ready
    state = consume(state, player, herb)
    ready = weather_ready | herb
    key, state = jax.lax.cond(ready, _unchanged_key_state, partial(_charge_selected_move, player=player, identifier=identifier), key, state)
    return key, state, ready


def start_electro_shot(key, state, player, index):
    """Charge or immediately execute Electro Shot without another PP payment."""
    key, state, ready = prepare_charge_move(key, state, player, index)
    return jax.lax.cond(ready, _apply_move_effects, _unchanged_selected_move,
                        key, state, player, index)

