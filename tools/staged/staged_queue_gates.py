"""Optional early queued-pass exits for saved GPU schedules."""
from contextlib import nullcontext

import jax

from tools import benchmark_staged_optimizations as optim
from tools.staged import staged_move_gate as moves
from tools.staged.staged_setup_mask_candidate import split_move_flag


def _read(operand, gate, annotate, label):
    """Read one batch predicate with an optional native trace marker."""
    with annotate(label) if annotate else nullcontext():
        return bool(jax.device_get(gate(*operand)))


def invoke(values, stages, setup_tree, continuation, *, variant,
           move_gate=True, setup_mask=False, setup_idle=False, release_carry=False, annotate=None, audit=None):
    """Run the staged scheduler with the selected continuation policy."""
    entry, queued, ending = stages
    names = tuple(name for name, _ in queued)
    if names[-1:] == ("dispatch_retire",):
        stop = len(queued) - 1
    elif names[-2:] == ("dispatch_other", "retire_action"):
        stop = len(queued) - 2
    else:
        raise ValueError("Unexpected queued schedule tail")
    if names[0] != "setup_action":
        raise ValueError("Unexpected queued schedule")
    branch_index = moves.setup_branch_index(setup_tree)
    values = optim.invoke_flat(values, entry, annotation=annotate)
    if variant == "early" and not _read(values, continuation, annotate, "ninjax.queue_entry_check"):
        return optim.invoke_flat(values, ending, annotation=annotate)
    for index in range(6):
        eligible_move_lanes = None
        if variant == "hybrid" and index < 2:
            # Run the normal masked stages without transferring the move flag to
            # the host. The setup-mask candidate adds an auxiliary flag leaf.
            values = optim.invoke_flat(values, queued[:1], annotation=annotate)
            if setup_mask:
                values, _ = split_move_flag(values)
            values = optim.invoke_flat(values, queued[1:], annotation=annotate)
            active = None
        elif move_gate:
            carry = values
            values = optim.invoke_flat(values, queued[:1], annotation=annotate)
            if setup_mask:
                values, flag = split_move_flag(values)
                with annotate("ninjax.move_check") if annotate else nullcontext():
                    flags = int(jax.device_get(flag))
                active = bool(flags & 1)
                if setup_idle and not (flags & 2):
                    if audit is not None:
                        audit.append({"idle_setup": index + 1})
                    values = carry
                    break
            else:
                branch = values[branch_index]
                active = _read((branch,), moves._has_move, annotate, "ninjax.move_check")
            if audit is not None:
                with annotate("ninjax.diagnostic_move_lanes") if annotate else nullcontext():
                    eligible_move_lanes = int((jax.device_get(values[branch_index]) == 0).sum())
            # The idle path above is the last possible consumer of the old carry.
            if release_carry:
                del carry
            if active:
                values = optim.invoke_flat(values, queued[1:stop], annotation=annotate)
            values = optim.invoke_flat(values, queued[stop:], annotation=annotate)
        else:
            active = None
            values = optim.invoke_flat(values, queued, annotation=annotate)
        check = index == 1 or (variant == "early" and index == 0) or (
            variant in ("tail", "early", "hybrid") and 2 <= index < 5)
        needs_more = _read(values, continuation, annotate, "ninjax.continuation_check") if check else None
        if audit is not None:
            audit.append({"pass": index + 1, "has_move": active, "needs_more": needs_more,
                          "eligible_move_lanes": eligible_move_lanes})
        if needs_more is False:
            break
    return optim.invoke_flat(values, ending, annotation=annotate)
