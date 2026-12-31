"""Jumanji battle environment, observations, legal masks and episode outcomes."""
from functools import cached_property, partial
from typing import Any

import chex
import jax.lax
import jax.numpy as jnp
from jax import lax
from jumanji import specs
from jumanji.env import Environment
from jumanji.types import StepType, TimeStep, restart, transition

from ninjax.ability_rules import mycelium_might_applies
from ninjax.battle.actions import decode_action, step_action
from ninjax.battle.field import step_field
from ninjax.battle.ordering import action_order
from ninjax.battle.scheduler import advance_turn
from ninjax.battle.switching import swap_is_alive
from ninjax.battle.types import BattleAction, BattleParams, EpisodeState, Phase, Transformation
from ninjax.battle.terastallization import tera_eligible
from ninjax.calculations.logic import triple_and
from ninjax.enums.abilities import AbilityEnum
from ninjax.enums.items import ItemEnum
from ninjax.enums.moves import MoveType
from ninjax.enums.pokemon import Type
from ninjax.observations import Observation, observation_spec, observe
from ninjax.pokemon import Pokemon
from ninjax.records.events import EventBuffer
from ninjax.restrictions import active_restriction_mask
from ninjax.side.item_effects import custap_priorities, refresh_paradox
from ninjax.side.illusion import start_illusion, switch_party_order
from ninjax.side.queries import is_choice_item
from ninjax.side.state import BattleState
from ninjax.side.trapping import voluntary_switch_blocked


def _select_preview_leads(current, *, selection, self):
    """Start a selected battle with a fresh transition event buffer."""
    current = current.with_transition_events(EventBuffer.empty())
    indices = jnp.argmax(selection, axis=1).astype(jnp.int32)
    battle = current.battle.replace(active_index=indices[:, None], roster=selection)
    revealed = jnp.zeros((2, 6), bool).at[jnp.arange(2), indices].set(True)
    current = current.replace(battle=battle, selected=selection, revealed=revealed,
                              phase=jnp.int32(Phase.TURN))
    return self._activate_entry_abilities(current)


def _keep_episode(x):
    """Preserve the episode when a conditional scheduler branch is skipped."""
    return x


def _preview_timestep(*, valid_selection, choose, state, self):
    """Build the preview transition and report an invalid lead selection."""
    state = lax.cond(valid_selection, choose, _keep_episode, state)
    observation, extras = self._observation_and_extras(state, invalid_action=~valid_selection)
    return state, transition(jnp.zeros(2), observation, shape=(2,), extras=extras)


def _step_encoded_actions(*, self, state, action):
    """Dispatch typed actions after team preview has finished."""
    return self._step_battle_action(state, action)


def _advance_accepted_actions(current, chosen, *, self):
    """Clear previous transition events only when an action is accepted."""
    current = current.with_transition_events(EventBuffer.empty())
    return self._advance(current, chosen)


def _keep_rejected_episode(current, _):
    """Preserve the episode and its events when an action is rejected."""
    return current


class Battle(Environment):

    """Battle."""
    def __init__(self, teams: Pokemon | None = None, params: BattleParams | None = None):
        # Legacy adapter: moves 0–3, Struggle 4, reserved 5–7,
        # switches 8–13, inactive no-op 14. New callers can use BattleAction.
        """Init."""
        self.action_set = jnp.array(range(15))
        self.teams = teams
        self.params = params or BattleParams()
        super().__init__()
        # idk
        #self.obs_shape = (1, 1)

    @property
    def name(self) -> str:
        """Name."""
        return "Pokemon"

    @property
    def num_actions(self) -> int:
        """Number of actions possible in environment."""
        return len(self.action_set)

    @cached_property
    def action_spec(self):
        """Describe indexed action leaves and the team-preview selection payload."""
        return specs.Spec(BattleAction, "action",
            index=specs.BoundedArray((2,), jnp.dtype("int32"), 0, 5),
            move_type=specs.BoundedArray((2,), jnp.dtype("int32"), 0, 3),
            transformation=specs.BoundedArray((2,), jnp.dtype("int32"), 0, 4),
            selection=specs.BoundedArray((2, 6), jnp.dtype("bool"), False, True))

    @cached_property
    def observation_spec(self):
        """Observation spec."""
        return observation_spec()

    def observe(self, state):
        """Build the current player-relative observation."""
        return observe(self, state)

    @cached_property
    def reward_spec(self):
        """Reward spec."""
        return specs.Array((2,), jnp.dtype("float32"), "reward")

    @cached_property
    def discount_spec(self):
        """Discount spec."""
        return specs.BoundedArray((2,), jnp.dtype("float32"), 0., 1., "discount")

    def _decision_masks(self, state):
        """Share restrictions and action masks for one decision."""
        state = state.core()
        restrictions = active_restriction_mask(state.battle)
        legal = self._legal_action_mask(state, restrictions)
        return legal, self._tera_action_mask(state, legal), restrictions

    def _observation_and_extras(self, state, *, invalid_action=False):
        """Build observation and extras from the same decision masks."""
        observation = self.observe(state)
        extras = {"acting_player_mask": state.acting_player_mask,
                  "legal_action_mask": observation.decision.legal_actions, "phase": state.phase,
                  "tera_action_mask": observation.decision.tera_actions,
                  "invalid_action": jnp.asarray(invalid_action)}
        return observation, extras

    def tera_action_mask(self, state):
        """Return (2, 15) legal attack columns that can request Tera."""
        return self._tera_action_mask(state, self.legal_action_mask(state))

    @staticmethod
    def _tera_action_mask(state, legal):
        """Apply Tera eligibility to an existing legal-action mask."""
        attack = jnp.arange(15)[None, :] < 5
        return legal & attack & tera_eligible(state.battle)[:, None] & (state.phase == Phase.TURN)

    def legal_action_mask(self, state):
        """Mask moves and switches for the phase, including represented trapping."""
        state = state.core()
        return self._legal_action_mask(state, active_restriction_mask(state.battle))

    @staticmethod
    def _legal_action_mask(state, restrictions):
        """Build the legal-action mask using the current active restrictions."""
        battle = state.battle
        alive = (battle.team.current_hp[..., 0] > 0) & state.selected
        switches = alive & (jnp.arange(6)[None, :] != battle.active_index)
        revive = (battle.team.current_hp[..., 0] == 0) & state.selected
        hp = battle.active_field('current_hp')
        items = battle.effective_item()[:, 0]
        categories = battle.active_move_field('move_type')[..., 0]
        moves = (battle.active_move_field('current_pp')[..., 0] > 0) & ~battle.active_move_field('disabled')[..., 0]

        moves &= restrictions

        choice = is_choice_item(items)
        lock = battle.volatile_status.restrictions.choice_lock[:, 0]
        moves &= ~choice[:, None] | (lock[:, None] < 0) | (jnp.arange(4)[None, :] == lock[:, None])
        moves &= (items[:, None] != ItemEnum.ASSAULT_VEST) | (categories != MoveType.STATUS)
        trapped = voluntary_switch_blocked(battle)
        switches &= ~trapped[:, None] | (state.phase != Phase.TURN)
        switches = jnp.where(state.phase == Phase.REVIVAL, revive, switches)
        forced = ~jnp.any(moves, axis=1) & (state.phase == Phase.TURN)
        moves &= state.phase == Phase.TURN
        mask = jnp.concatenate((moves, jnp.concatenate((forced[:, None], jnp.zeros((2, 3), bool)), axis=1), switches,
                                jnp.zeros((2, 1), bool)), axis=1)
        v = battle.volatile_status
        continuing = ((v.continuation.charging_move_id[:, 0] != 0) | v.continuation.recharging[:, 0] |
                      (v.continuation.locked.move_id[:, 0] != 0)) & (state.phase == Phase.TURN) & (hp[:, 0] > 0)
        mask = jnp.where(continuing[:, None], jnp.arange(15)[None, :] == 5, mask)
        # Inactive players supply a no-op; their actual input is ignored.
        return jnp.where(state.acting_player_mask[:, None], mask,
                         jnp.arange(15)[None, :] == 14)

    def reset(self, key: jax.Array) -> tuple[EpisodeState, TimeStep[Observation]]:
        """Initialize caller-provided teams and battle rules before entry abilities."""
        if self.teams is None:
            raise ValueError("Battle requires caller-provided teams for reset")
        battle = BattleState(team=self.teams, sleep_clause=jnp.asarray(self.params.sleep_clause, dtype=bool))
        state = EpisodeState(key=key, battle=battle, turn=jnp.int32(0), transition_events=EventBuffer.empty(),
                             phase=jnp.int32(Phase.TURN), acting_player_mask=jnp.ones(2, bool),
                             pending_actions=BattleAction.from_legacy(jnp.full((2,), 14, jnp.int32)),
                             queued_actor_slot=jnp.zeros((2,), jnp.int32),
                             order=jnp.arange(2, dtype=jnp.int32), cursor=jnp.int32(2), field_pending=jnp.bool_(False), selected=jnp.ones((2, 6), bool),
                             revealed=jnp.zeros((2, 6), bool).at[:, 0].set(not self.params.team_preview),
                             revealed_moves=jnp.zeros((2, 6, 4), bool))
        # Initial leads entered before turn zero. Ordinary switches record the
        # current turn instead, so Speed Boost can distinguish their timing.
        state = state.replace(battle=state.battle.replace(volatile_status=state.battle.volatile_status.replace(
            entry_turn=-jnp.ones((2, 1), jnp.int32))))
        state = state.replace(phase=jnp.int32(Phase.TEAM_SELECTION if self.params.team_preview else Phase.TURN))
        if not self.params.team_preview:
            state = self._activate_entry_abilities(state)
        observation, extras = self._observation_and_extras(state)
        return state, restart(observation, shape=(2,), extras=extras)

    def _activate_entry_abilities(self, state):
        """Resolve initial abilities in speed order, including team preview starts."""


        battle = state.battle_with_writer()
        for player in (0, 1):
            battle = switch_party_order(battle, player, battle.active_index[player, 0])
            battle = start_illusion(battle, player)
        shown = jnp.where(battle.illusion_slot >= 0, battle.illusion_slot, battle.active_index[:, 0])
        revealed = jnp.zeros_like(state.revealed).at[jnp.arange(2), shown].set(True)
        first, second = action_order(state.key, battle, jnp.zeros(2, jnp.int32))
        battle = swap_is_alive(battle, first)
        battle = swap_is_alive(battle, second)
        return state.store_battle(refresh_paradox(battle)).replace(revealed=revealed)

    def step(self, state: EpisodeState, action: chex.Array | BattleAction) -> tuple[EpisodeState, TimeStep[Observation]]:
        """Validate indexed actions and advance the symmetric battle scheduler."""
        state = state.separate_history()
        if state.transition_events.announcements is None:
            state = state.with_transition_events(state.transition_events.with_move_announcements())
        if isinstance(action, BattleAction):
            selection = action.selection.astype(bool)
            selecting = state.phase == Phase.TEAM_SELECTION
            valid_selection = jnp.all(jnp.any(selection, axis=1)) & jnp.all(action.transformation == Transformation.NONE)
            choose = partial(_select_preview_leads, selection=selection, self=self)
            if self.params.team_preview:
                return lax.cond(selecting,
                    partial(_preview_timestep, valid_selection=valid_selection, choose=choose, state=state, self=self),
                    partial(_step_encoded_actions, self=self, state=state, action=action))
        else:
            action = BattleAction.from_legacy(action)
        return self._step_battle_action(state, action)

    def _step_battle_action(self, state, action):
        """Validate typed actions and execute an ordinary battle decision."""
        encoded = action.encode()
        legal, tera, _ = self._decision_masks(state)
        chosen = (jnp.arange(2), jnp.clip(encoded, 0, 14))
        valid = (state.phase != Phase.TEAM_SELECTION) & (encoded >= 0) & (encoded < 15)
        valid &= legal[chosen]
        tera_requested = action.transformation == Transformation.TERA
        valid &= ~tera_requested | tera[chosen]
        valid = jnp.all(valid | ~state.acting_player_mask)
        advance = partial(_advance_accepted_actions, self=self)
        state = lax.cond(valid & (state.phase != Phase.TERMINAL), advance,
                         _keep_rejected_episode, state, action)
        alive = jnp.any((state.battle.team.current_hp[..., 0] > 0) & state.selected, axis=1)
        defeated = ~jnp.all(alive)
        timeout = state.turn >= self.params.max_steps_in_episode
        defeated = defeated & ~timeout  # The configured turn limit always gives a draw.
        done = defeated | timeout
        state = state.replace(phase=jnp.where(done, Phase.TERMINAL, state.phase),
                              acting_player_mask=state.acting_player_mask & ~done)
        reward = jnp.where(defeated, alive.astype(jnp.float32) - alive[::-1].astype(jnp.float32), 0.)
        reward = jnp.where(defeated & ~jnp.any(alive) & (state.battle.winner >= 0),
                           jnp.where(jnp.arange(2) == state.battle.winner, 1., -1.), reward)
        observation, extras = self._observation_and_extras(state, invalid_action=~valid)
        # Only the step type and discount depend on the termination reason.
        timestep = TimeStep(step_type=jnp.where(done, StepType.LAST, StepType.MID),
                            reward=reward, discount=jnp.full((2,), ~defeated, dtype=float),
                            observation=observation, extras=extras)
        return state, timestep

    def _advance(self, state, actions):
        """Advance the pure simultaneous-action scheduler."""
        return advance_turn(state, actions)


    def step_env(
        self,
        key: chex.PRNGKey,
        state: BattleState,
        actions: jax.Array,
        params: BattleParams,
        *,
        writer: EventBuffer | None = None,
    ) -> tuple[jax.Array, BattleState, jax.Array, jax.Array, dict[str, Any]]:
        """Validate switches and resolve both choices with a standalone writer."""
        if writer is not None:
            state = state.with_writer(writer)
        elif not hasattr(state, 'events'):
            state = state.with_writer(EventBuffer.empty())
        switches = (actions >= 8) & (actions < 14)
        actions = jnp.where(switches & voluntary_switch_blocked(state), 14, actions)
        is_move, index, is_tera, is_no_op = decode_action(actions)
        active = state.combat_active
        moves = state.resolve_move(active.moves[(0, 1), index])
        fractional = jnp.where(is_move & mycelium_might_applies(active.ability[:, 0], moves.move_type[:, 0]), -1, 0)
        state, fractional = custap_priorities(state, moves.move_type[:, 0], fractional, is_move)
        is_gale_wings = triple_and(
            moves.type[:, 0]==Type.FLYING,
            active.ability[:, 0]==AbilityEnum.GALE_WINGS,
            active.hp_percent==1
        )
        is_prankster = jnp.logical_and(
            moves.move_type[:, 0]==MoveType.STATUS,
            active.ability[:, 0]==AbilityEnum.PRANKSTER
        )
        is_triage = jnp.logical_and(
            moves.healing[:, 0],
            active.ability[:, 0]==AbilityEnum.TRIAGE
        )
        priorities = moves.priority[:, 0] + is_triage + is_prankster + is_gale_wings
        priorities = priorities * is_move + (1-is_move) * 7
        first, second = action_order(key, state, priorities, fractional_priority=fractional)
        volatile = state.volatile_status
        last_action = volatile.queued_move.last_action.at[first, 0].set(is_no_op[second]).at[second, 0].set(True)
        state = state.replace(volatile_status=volatile.replace(
            queued_move=volatile.queued_move.replace(last_action=last_action)))
        key, state = step_action(key, state, actions[first], first, switch_committed=True)
        key, state = step_action(key, state, actions[second], second, switch_committed=True)

        key, state = step_field(key, state)
        # should return obs, state, reward, done, info
        return jnp.array([0]), state, jnp.array([0]), jnp.array([0]), {}


    def reset_env(
        self, key: chex.PRNGKey, params: BattleParams
    ) -> tuple[jax.Array, BattleState]:
        """Reset env."""
        raise NotImplementedError("Use the Jumanji reset method")
