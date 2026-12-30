"""Explicit ownership and donation of stage event payload arrays."""
import os

import jax
import jax.numpy as jnp


FIELDS = ("data", "hp_fraction_change", "apparent_slot", "apparent_switch_to")
ENVIRON = {"damage": "NINJAX_DONATE_DAMAGE_EVENTS", "finish": "NINJAX_DONATE_FINISH_EVENTS"}


def mode(stage):
    """Return a validated per-stage event donation mode."""
    value = os.environ.get(ENVIRON[stage], "off").lower()
    if value not in ("off", "data", "all"):
        raise ValueError(f"{ENVIRON[stage]} must be off, data or all")
    return value


def selected_fields(setting):
    """Translate a donation mode to the exact payload leaves it owns."""
    if setting == "off":
        return ()
    if setting == "data":
        return FIELDS[:1]
    if setting == "all":
        return FIELDS
    raise ValueError("Donation mode must be off, data or all")


def indices(example, setting):
    """Find one live history's payload in a flattened stage input tree.

    State metadata and speculative snapshots can also contain event records.
    Require a unique field for every requested payload rather than donating
    an ambiguous snapshot or a conditionally reused buffer.
    """
    fields = selected_fields(setting)
    if not fields:
        return ()
    paths, _ = jax.tree_util.tree_flatten_with_path(example)
    result = []
    for field in fields:
        suffixes = (f".events.{field}", f".transition_events.{field}")
        matches = [i for i, (path, _) in enumerate(paths)
                   if jax.tree_util.keystr(path).endswith(suffixes)]
        if len(matches) != 1:
            raise ValueError(f"Expected one live event {field} leaf, found {len(matches)}")
        result.append(matches[0])
    return tuple(result)


def copy_episode(state, setting):
    """Give the staged step private payloads while caller keeps replay inputs.

    Counters, visibility, PRNG keys and all non-event leaves stay untouched.
    Copying is part of the experiment's timed end-to-end execution.
    """
    fields = selected_fields(setting)
    if not fields:
        return state
    events = state.event_history
    values = {name: jnp.array(getattr(events, name), copy=True) for name in fields}
    return state.store_battle(state.battle_with_writer().replace(events=events.replace(**values)))


def combined_mode():
    """Find the private payload set required by either donated stage."""
    modes = (mode("damage"), mode("finish"))
    return "all" if "all" in modes else "data" if "data" in modes else "off"


def stage_key(key, stage):
    """Disambiguate a pooled stage when its donation contract changes."""
    setting = mode(stage)
    return key if setting == "off" else f"{key}.donate-{setting}"


def assert_context_is_core(tree, example):
    """Reject routing when retained context holds historical event payloads."""
    context = tree.unflatten(example)[0]
    paths, _ = jax.tree_util.tree_flatten_with_path(context)
    for path, _ in paths:
        if any(jax.tree_util.keystr(path).endswith((f".events.{name}", f".transition_events.{name}"))
               for name in FIELDS):
            raise ValueError("Damage donation requires core-only retained context")


def unique_inputs(values, donated):
    """Copy repeated donated array objects to protect other flat arguments.

    This catches repeated Python objects. The compiled-stage parity tests must
    also check backend-level aliasing, which object identity cannot establish.
    """
    if not donated:
        return values
    seen = {}
    for index, value in enumerate(values):
        seen.setdefault(id(value), []).append(index)
    result = list(values)
    for members in seen.values():
        if len(members) > 1:
            for index in members:
                if index in donated:
                    result[index] = jnp.array(values[index], copy=True)
    return tuple(result)
