"""Major status and confusion application with explicit keys and item reactions."""
from functools import partial
from typing import Tuple

import chex
import jax
import jax.numpy as jnp
import jax.random as random

from ninjax.enums.abilities import AbilityEnum
from ninjax.enums.field import TerrainEnum
from ninjax.enums.pokemon import Status
from ninjax.knowledge import remember_ability
from ninjax.records.events import Cause, EventKind, emit
from ninjax.records.pending import commit_pending, empty_pending
from ninjax.side.item_effects import status_berry
from ninjax.side.queries import flower_veil_protects
from ninjax.side.state import BattleState
from ninjax.side.updates import update_active_fields


def _apply_confusion_apply(args, *, player, activate_items):
    """Sample the volatile duration and publish its start."""
    key, state = args
    key, subkey = random.split(key)
    duration = random.randint(subkey, (), 2, 6)
    v = state.volatile_status
    state = state.replace(volatile_status=v.replace(confusion_turns=v.confusion_turns.at[player, 0].set(duration)))

    state = emit(state, EventKind.CONDITION, player, detail=12, before=0, after=1)
    return key, status_berry(state, player) if activate_items else state


def _identity(x):
    """Preserve the operand when a conditional effect is skipped."""
    return x


def _activate_status_berry(s, *, side_idx):
    """Activate status berry."""
    return status_berry(s, side_idx)


def safeguard_blocks(state, target, *, source=None, cause=None):
    """Block opposing status effects while Safeguard is active.

    Infiltrator bypasses the shield for an opposing move. A delayed Yawn
    resolves as a field effect after its application was checked separately.
    """
    if source is None:
        source = state.event_context.source
    if cause is None:
        cause = state.event_context.cause
    opposing = (source >= 0) & (source < 2) & (source != target)
    infiltrator = ((cause == Cause.MOVE) &
                   (state.ability[jnp.clip(source, 0, 1), 0] == AbilityEnum.INFILTRATOR))
    return (state.side_conditions.safeguard[target, 0] > 0) & opposing & ~infiltrator


def confusion_blocked(state, player, target_ability):
    """Check confusion eligibility before rolling the duration or updating items."""
    return ((state.volatile_status.confusion_turns[player, 0] > 0) |
            (state.active_field('current_hp', player)[0] <= 0) |
            (target_ability == AbilityEnum.OWN_TEMPO) |
            ((state.terrain.terrain == TerrainEnum.MISTY) & state.is_grounded(player, ability=target_ability)[0]) |
            safeguard_blocks(state, player))


def apply_confusion(key, state, player, *, target_ability=None, activate_items=True):
    """Apply a 2–5 counter confusion volatile when the target is eligible.

    Only the presence of confusion is public; its sampled duration is private.
    """
    ability = state.ability[player, 0] if target_ability is None else target_ability
    apply = partial(_apply_confusion_apply, player=player, activate_items=activate_items)
    return jax.lax.cond(confusion_blocked(state, player, ability), _identity, apply, (key, state))


def status_helper(key, active, status: Status):
    """Set an active Pokémon's status and initialize its sleep counter.

    The counter is sampled from 2 through 4 inclusive for sleep and set to zero
    for other statuses. The returned key has been advanced once.
    """
    key, sleep_counter = _roll_sleep_counter(key, status)
    return key, active.replace(status=status, sleep_counter=sleep_counter)


def _roll_sleep_counter(key, status):
    """Advance the status key and sample a counter only used for sleep."""
    key, sub_key = random.split(key, 2)
    # The move transition decrements this counter before checking sleep.
    turns = random.randint(sub_key, (1,), minval=2, maxval=5)[0]
    return key, turns * (status == Status.SLEEP)


def _apply_status_fields(key, old_status, old_sleep, status):
    """Return only the status and sleep counter that the caller writes back."""
    key, sleep = _roll_sleep_counter(key, status)
    new_status = jnp.asarray(status, old_status.dtype).reshape(old_status.shape)
    new_sleep = jnp.asarray(sleep, old_sleep.dtype).reshape(old_sleep.shape)
    return key, new_status, new_sleep


def _unchanged_status(key, old_status, old_sleep, status):
    """Preserve the status fields and key when a status attempt is blocked."""
    return key, old_status, old_sleep


def status_blocked(state, player, status, *, target_ability=None, source=None, cause=None):
    """Share the major-status gate, including optional Sleep Clause."""
    ability = state.ability[player] if target_ability is None else target_ability
    corrosion = False
    flower_veil = False
    allied = False if source is None else source == player
    if source is not None:
        valid_source = (source >= 0) & (source < 2)
        corrosion = valid_source & (state.ability[jnp.clip(source, 0, 1), 0] == AbilityEnum.CORROSION)
        flower_veil = valid_source & (source != player) & flower_veil_protects(
            ability, state.effective_types(player, include_added=True))
    sleeping = (state.team.status[player, :, 0] == Status.SLEEP)
    living = (state.team.current_hp[player, :, 0] > 0) & state.roster[player]
    clause = state.sleep_clause & (status == Status.SLEEP) & ~jnp.asarray(allied) & jnp.any(
        sleeping & living & ~state.sleep_from_self[player])
    return ((state.active_field('status', player) != Status.NONE) |
            (state.active_field('current_hp', player) <= 0) |
            (status == Status.NONE) | safeguard_blocks(state, player, source=source, cause=cause) | flower_veil |
            clause | state.is_status_immune(player, status, ability=ability, ignore_poison_typing=corrosion))


def _write_status(key, state, side_idx, status, *, target_ability=None, source=None, cause=None):
    """Write one eligible status and its sleep provenance before reactions."""
    old_status = state.active_field('status', side_idx)
    old_sleep = state.active_field('sleep_counter', side_idx)
    blocked = status_blocked(state, side_idx, status, target_ability=target_ability, source=source, cause=cause)[0]
    # Keep the conditional operands limited to the fields changed by status.
    key, new_status, new_sleep = jax.lax.cond(
        blocked,
        _unchanged_status,
        _apply_status_fields,
        key, old_status, old_sleep, status)
    state = update_active_fields(state, side_idx, status=new_status, sleep_counter=new_sleep)
    slot = state.active_index[side_idx, 0]
    allied = False if source is None else source == side_idx
    self_sleep = state.sleep_clause & allied & (new_status[0] == Status.SLEEP)
    provenance = state.sleep_from_self
    state = state.replace(sleep_from_self=provenance.at[side_idx, slot].set(
        jnp.where(blocked, provenance[side_idx, slot], self_sleep)))
    return key, state, ~blocked


def _reveal_status_ability(state, player, ability, enabled=True):
    """Record an activation against the actual holder's active party slot."""
    previous = state.event_context
    state = state.replace(event_context=previous.replace(source=jnp.asarray(player, jnp.int32)))
    state = emit(remember_ability(state, player, ability, enabled), EventKind.ABILITY, player,
                 detail=ability, enabled=enabled)
    return state.replace(event_context=previous)


def _synchronize(key, state, recipient, source, status, target_ability):
    """Reply once and let the reflected recipient's berry react first."""
    original_context = state.event_context
    state = state.replace(event_context=original_context.replace(source=jnp.asarray(recipient, jnp.int32),
                                                                cause=jnp.int32(Cause.OTHER), move_id=jnp.int32(0)))
    state = _reveal_status_ability(state, recipient, AbilityEnum.SYNCHRONIZE)
    key, state, reflected = _write_status(key, state, source, status, source=recipient, cause=Cause.OTHER)
    # A second Synchronize announces its attempt. The original recipient
    # still has the status, so the return attempt cannot change it.
    state = _reveal_status_ability(state, source, AbilityEnum.SYNCHRONIZE,
        reflected & (state.ability[source, 0] == AbilityEnum.SYNCHRONIZE))
    state = jax.lax.cond(reflected, status_berry, _keep_player_state, state, source)
    return key, state.replace(event_context=original_context)


def _keep_player_state(state, player):
    """Keep state when there is no newly affected holder to update."""
    return state


def _poison_puppeteer(key, state, recipient, source, status, target_ability):
    """Apply the confusion before the poisoned target checks Lum Berry."""
    key, out = apply_confusion(key, state, recipient, target_ability=target_ability, activate_items=False)
    confused = (out.volatile_status.confusion_turns[recipient, 0] > 0) & (
        state.volatile_status.confusion_turns[recipient, 0] == 0)
    return key, _reveal_status_ability(out, source, AbilityEnum.POISON_PUPPETEER, confused)


def _skip_reaction(key, state, *unused):
    """Preserve key and state when a status reaction is absent."""
    return key, state


def _status_reaction_step(index, carry, *, order, recipient, source, status, target_ability):
    """Run one of the two possible AfterSetStatus callbacks."""
    key, state = carry
    return jax.lax.switch(order[index], (_skip_reaction, _synchronize, _poison_puppeteer),
                          key, state, recipient, source, status, target_ability)


def _roll_reaction_tie(key):
    """Break a Speed tie when both abilities have a callback."""
    key, subkey = random.split(key)
    return key, random.bernoulli(subkey)


def _keep_reaction_tie(key):
    """Keep the key when callback order is already known."""
    return key, jnp.bool_(False)


def _after_status(key, state, *, recipient, source, status, target_ability, synchronize, puppeteer):
    """Order the eligible status callbacks by Speed ahead of the target's berry."""
    speeds = state.effective_speeds.reshape(2)
    speeds = jnp.where(state.trick_room_duration > 0, -speeds, speeds)
    sync_first = speeds[recipient] > speeds[source]
    tied = synchronize & puppeteer & (speeds[recipient] == speeds[source])
    key, sync_tie = jax.lax.cond(tied, _roll_reaction_tie, _keep_reaction_tie, key)
    sync_first |= sync_tie
    reply = jnp.where(synchronize, 1, 0)
    confuse = jnp.where(puppeteer, 2, 0)
    order = jnp.where(sync_first, jnp.array([reply, confuse]), jnp.array([confuse, reply]))
    history = state.events
    # Synchronize can emit two reveals, one status row and four berry rows.
    # Poison Puppeteer can add a confusion row and one ability reveal.
    state = state.replace(events=empty_pending(9))
    key, state = jax.lax.fori_loop(0, 2, partial(_status_reaction_step, order=order,
        recipient=recipient, source=source, status=status, target_ability=target_ability), (key, state))
    return key, state.replace(events=commit_pending(history, state.events))


def set_status(key: chex.PRNGKey, state: BattleState, side_idx, status: Status, activate_items=True,
               *, target_ability=None, source=None, cause=None, move_id=None) -> Tuple[chex.PRNGKey, BattleState]:
    """Apply eligible status, then run its source-bound reactions before items.

    The caller supplies the active source when there is one and an explicit
    cause for reactive eligibility. Rest delays its item update until healing.
    """
    original_context = state.event_context
    if source is not None:
        state = state.replace(event_context=original_context.replace(
            source=jnp.asarray(source, jnp.int32),
            cause=original_context.cause if cause is None else jnp.int32(cause),
            move_id=original_context.move_id if move_id is None else jnp.asarray(move_id, jnp.int32)))
    key, state, applied = _write_status(key, state, side_idx, status,
        target_ability=target_ability, source=source, cause=cause)
    # Toxic Spikes skips reactions, and held status orbs affect their own holder.
    if source is not None and cause not in (Cause.SWITCH, Cause.STATUS):
        applied_status = jnp.asarray(status).reshape(())
        opposing = applied & (source >= 0) & (source < 2) & (source != side_idx)
        actor = jnp.clip(source, 0, 1)
        poison = (applied_status == Status.POISON) | (applied_status == Status.TOXIC)
        synchronize = opposing & (state.ability[side_idx, 0] == AbilityEnum.SYNCHRONIZE) & (
            poison | (applied_status == Status.PARALYZE) | (applied_status == Status.BURN))
        if cause == Cause.MOVE:
            # The stored species belongs to the actual actor, including under Transform.
            puppeteer = opposing & poison & (
                (state.ability[actor, 0] == AbilityEnum.POISON_PUPPETEER) &
                (state.active_field('species', actor)[0] == 1025))
            ability = state.ability[side_idx, 0] if target_ability is None else jnp.asarray(target_ability).reshape(())
            key, state = jax.lax.cond(synchronize | puppeteer,
                partial(_after_status, recipient=side_idx, source=actor, status=applied_status,
                        target_ability=ability, synchronize=synchronize, puppeteer=puppeteer),
                _skip_reaction, key, state)
        else:
            key, state = jax.lax.cond(synchronize, _synchronize, _skip_reaction,
                                      key, state, side_idx, actor, applied_status, None)
    state = jax.lax.cond(jnp.asarray(activate_items), partial(_activate_status_berry, side_idx=side_idx), _identity, state)
    return key, state.replace(event_context=original_context)
