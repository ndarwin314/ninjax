# Ninjax documentation

Start with the [project examples](../README.md) and [contributor instructions](../AGENTS.md).

## Engine and validation

| Goal | Guide |
| --- | --- |
| Understand supported behavior and formats | [Requirements](requirements.md) |
| Find the owner of a mechanic | [Architecture and component guides](architecture.md#component-ownership) |
| Choose implementation or validation work | [Tasks](tasks.md) and [mechanics progress](mechanics/curated-mechanics-progress.md) |
| Run focused tests or replay reference fixtures | [Test guide](../unit_tests/README.md), [pinned Showdown reference](mechanics/showdown-reference.md) and [fixture corpus](../unit_tests/fixtures/showdown/README.md) |
| Check catalogue projection | [Gen 9 coverage](mechanics/gen9-random-coverage.json) |
| Review remaining mechanics | [Moves](mechanics/remaining-move-design.md), [abilities](mechanics/remaining-ability-design.md) and [held items](mechanics/remaining-item-design.md) |
| Understand early scope choices | [Prototype decisions](decisions/prototype-decisions.md) |

## Performance and tooling

| Goal | Guide |
| --- | --- |
| Continue the event-history refactor | [Agent handoff](event-refactor-handoff.md) |
| Resume GPU work | [GPU handoff](gpu-handoff.md) and [optimization plan](optimization-plans.md) |
| Reduce event-history traffic | [Elimination guide](event-history.md) and [source index](event-history-sites.md) |
| Find a command or prepare a run | [Tools](../tools/README.md), [Runpod preparation](runpod-test-preparation.md) and [ROCm access](rocm-gpu-access.md) |
| Look up measurements | [Experiment index](experiments/README.md), [local compilation archive](compilation/README.md) and [execution measurements](compilation/execution.md) |
