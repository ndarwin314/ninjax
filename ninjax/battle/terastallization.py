"""Gen 9 singles Terastallization eligibility and activation."""
import jax
import jax.numpy as jnp

from ninjax.enums.abilities import AbilityEnum as A
from ninjax.enums.items import ItemEnum as I
from ninjax.enums.pokemon import FormEnum as F, StatEnum, Type
from ninjax.records.events import Cause, EventKind, capture_conditions_from_values, condition_values, emit
from ninjax.side.form_effects import enter_stellar_form
from ninjax.side.illusion import break_illusion
from ninjax.side.updates import conditional_add_boosts, update_active_fields


def tera_eligible(battle):
    """Return per-player eligibility for represented singles Tera types."""
    tera_type = battle.active_field('tera_type')[:, 0]
    species = battle.active_identity('species')[:, 0]
    form = battle.active_identity('form')[:, 0]
    item = battle.active_field('item')[:, 0]
    required = jnp.select(
        ((form == F.OGERPON_WELLSPRING) & (item == I.WELLSPRING_MASK),
         (form == F.OGERPON_HEARTHFLAME) & (item == I.HEARTHFLAME_MASK),
         (form == F.OGERPON_CORNERSTONE) & (item == I.CORNERSTONE_MASK),
         (form == F.DEFAULT) & (item != I.WELLSPRING_MASK) &
         (item != I.HEARTHFLAME_MASK) & (item != I.CORNERSTONE_MASK)),
        (Type.WATER, Type.FIRE, Type.ROCK, Type.GRASS), default=Type.NONE)
    ordinary_species = ((species != 1017) | (tera_type == required)) & (
        (species != 1024) | ((form == F.TERAPAGOS_TERASTAL) & (tera_type == Type.STELLAR)))
    return (battle.can_tera[:, 0] & (battle.active_field('current_hp')[:, 0] > 0) &
            ~jnp.any(battle.team.is_terastallized[..., 0], axis=1) &
            (tera_type >= Type.NORMAL) & (tera_type <= Type.STELLAR) & ordinary_species)


def _ogerpon_tera(state, player):
    """Install the mask-specific Tera form and activate Embody Aspect."""
    form = state.active_identity('form', player)[0]
    tera_form = jnp.select((form == F.OGERPON_WELLSPRING, form == F.OGERPON_HEARTHFLAME,
                            form == F.OGERPON_CORNERSTONE),
                           (F.OGERPON_WELLSPRING_TERA, F.OGERPON_HEARTHFLAME_TERA,
                            F.OGERPON_CORNERSTONE_TERA), default=F.OGERPON_TEAL_TERA)
    ability = jnp.select((form == F.OGERPON_WELLSPRING, form == F.OGERPON_HEARTHFLAME,
                          form == F.OGERPON_CORNERSTONE),
                         (A.EMBODY_ASPECT_WELLSPRING, A.EMBODY_ASPECT_HEARTHFLAME,
                          A.EMBODY_ASPECT_CORNERSTONE), default=A.EMBODY_ASPECT_TEAL)
    stat = jnp.select((form == F.OGERPON_WELLSPRING, form == F.OGERPON_HEARTHFLAME,
                       form == F.OGERPON_CORNERSTONE),
                      (StatEnum.SPECIAL_DEFENSE, StatEnum.ATTACK, StatEnum.DEFENSE),
                      default=StatEnum.SPEED)
    state = update_active_fields(state, player, form=jnp.reshape(tera_form, (1,)),
                                 ability=jnp.reshape(ability, (1,)))
    v = state.volatile_status
    state = state.replace(volatile_status=v.replace(ability_state=v.ability_state.replace(
        ability_override=v.ability_state.ability_override.at[player, 0].set(-1))))
    slot = state.active_index[player, 0]
    state = state.replace(known_abilities=state.known_abilities.at[player, slot].set(ability))
    state = emit(state, EventKind.FORM, player, detail=1017, before=form, after=tera_form)
    state = emit(state, EventKind.ABILITY, player, detail=ability)
    # Ability suppression prevents its switch-in effect, while the identity
    # remains installed and can start later when suppression ends.
    return conditional_add_boosts(state, player, state.ability[player, 0] == ability, stat, 1)


def _keep_form(state, player):
    """Leave other species' forms intact."""
    return state


def terastallize(battle, player):
    """Transform one eligible active Pokémon and record its public type."""
    tera_type = battle.active_field('tera_type', player)[0]
    old_context = battle.event_context
    battle = battle.replace(event_context=old_context.replace(
        source=jnp.asarray(player, jnp.int32), move_id=jnp.int32(0), cause=jnp.int32(Cause.OTHER)))
    disguise = battle.illusion_slot[player]
    species = battle.team.species[player, jnp.maximum(disguise, 0), 0]
    incompatible = (disguise >= 0) & ((species == 1017) | (species == 1024))
    battle = jax.lax.cond(incompatible, break_illusion, _keep_form, battle, player)
    battle = update_active_fields(battle, player, is_terastallized=jnp.array([True]))
    v = battle.volatile_status
    battle = battle.replace(
        can_tera=battle.can_tera.at[player, 0].set(False),
        volatile_status=v.replace(properties=v.properties.replace(
            added_type=v.properties.added_type.at[player, 0].set(Type.NONE))))
    battle = emit(battle, EventKind.TYPE, player, detail=tera_type, after=tera_type)
    old_conditions = condition_values(battle)
    species = battle.active_identity('species', player)[0]
    battle = jax.lax.switch(jnp.select((species == 1017, species == 1024), (1, 2), default=0),
                            (_keep_form, _ogerpon_tera, enter_stellar_form), battle, player)
    return capture_conditions_from_values(old_conditions, battle).replace(event_context=old_context)
