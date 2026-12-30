"""Convert Gen 9 pairing JSONL into indexed projected Pokémon and move banks."""
import argparse
import hashlib
import json
import pickle
from pathlib import Path

import jax
import numpy as np

from ninjax.teams.construction import CATALOGUE, is_move_supported, make_move
from ninjax.teams.curated import make_item_pool, parse_sets
from ninjax.teams.move_catalogue import build_catalogue
from ninjax.tree import stack


def load_bank(path):
    """Load trusted local templates and memory-mapped game indices."""
    path = Path(path)
    with (path / 'templates.pickle').open('rb') as stream:
        pokemon, moves = pickle.load(stream)
    return pokemon, moves, np.load(path / 'pokemon.npy', mmap_mode='r'), np.load(path / 'moves.npy', mmap_mode='r')


def catalogue_bank(bank):
    """Encode unique move templates once and reuse their catalogue for every refill."""
    pokemon, moves, pokemon_ids, move_ids = bank
    catalogue = build_catalogue(moves)
    # Template Pokémon contain placeholder moves that gather_teams overwrites.
    # Drop them before indexing so they are never expanded across the batch.
    return pokemon.replace(moves=None), catalogue.encode(moves), pokemon_ids, move_ids


def gather_teams(bank, game_ids):
    """Select complete Pokémon trees in game, side and party order."""
    pokemon, moves, pokemon_ids, move_ids = bank
    selected = np.asarray(game_ids)
    result = jax.tree.map(lambda x: x[pokemon_ids[selected]], pokemon)
    selected_moves = jax.tree.map(lambda x: x[move_ids[selected]], moves)
    return result.replace(moves=selected_moves)


def create(source, destination):
    """Index metadata and move IDs independently, then project unique templates."""
    destination.mkdir(parents=True, exist_ok=False)
    base_ids, base_sets = {}, []
    move_ids, move_names = {'': 0}, ['']
    pokemon_rows, move_rows = [], []
    lookup = {entry['id']: name for name, entry in CATALOGUE.items()}
    digest = hashlib.sha256()
    with source.open('rb') as stream:
        for expected, line in enumerate(stream):
            digest.update(line)
            record = json.loads(line)
            if record['game'] != expected or record['format'] != 'gen9randombattle':
                raise ValueError('Input games must be ordered Gen 9 random battles')
            if len(record['teams']) != 2:
                raise ValueError('Expected two sides')
            game_pokemon, game_moves = [], []
            for team in record['teams']:
                blocks = team.strip().split('\n\n')
                if len(blocks) != 6:
                    raise ValueError('Expected six Pokémon per side')
                side_pokemon, side_moves = [], []
                for block in blocks:
                    lines = block.splitlines()
                    base = '\n'.join(line for line in lines if not line.startswith('- '))
                    if base not in base_ids:
                        base_ids[base] = len(base_sets)
                        base_sets.append(base)
                    side_pokemon.append(base_ids[base])
                    names = [line[2:].strip() for line in lines if line.startswith('- ')]
                    if not 1 <= len(names) <= 4:
                        raise ValueError('Invalid move count')
                    row = []
                    for name in names:
                        display = lookup.get(name, name)
                        if not is_move_supported(display):
                            raise ValueError(f'Unsupported move {name}')
                        if display not in move_ids:
                            move_ids[display] = len(move_names)
                            move_names.append(display)
                        row.append(move_ids[display])
                    side_moves.append(row + [0] * (4 - len(row)))
                game_pokemon.append(side_pokemon)
                game_moves.append(side_moves)
            pokemon_rows.append(game_pokemon)
            move_rows.append(game_moves)
    np.save(destination / 'pokemon.npy', np.asarray(pokemon_rows, np.uint16))
    np.save(destination / 'moves.npy', np.asarray(move_rows, np.uint16))
    del pokemon_rows, move_rows, base_ids, move_ids
    chunks = []
    for start in range(0, len(base_sets), 256):
        configs = [parse_sets(base + '\n- tackle')[0] for base in base_sets[start:start + 256]]
        size = len(configs)
        if size < 6:
            configs.extend(configs[:1] * (6 - size))
        pool, omissions = make_item_pool(configs, abilities=True)
        if any(report['moves'] or report['ability'] or report['item'] for report in omissions):
            raise ValueError(f'Unsupported projection at set {start}')
        chunks.append(jax.tree.map(lambda leaf: np.asarray(leaf[:size]), pool))
        print(f'{start + size}/{len(base_sets)} projected', flush=True)
    pokemon = jax.tree.map(lambda *x: np.concatenate(x, axis=0), *chunks)
    moves = jax.tree.map(np.asarray, stack([make_move(name) for name in move_names]))
    with (destination / 'templates.pickle').open('wb') as stream:
        pickle.dump((pokemon, moves), stream, protocol=5)
    (destination / 'manifest.json').write_text(json.dumps({
        'source_sha256': digest.hexdigest(), 'games': expected + 1,
        'seed': record['seed'], 'revision': record['revision'],
        'pokemon_templates': len(base_sets), 'move_templates': len(move_names)}, indent=2) + '\n')


def main():
    """Build indexed templates from an ordered suite."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('destination', type=Path)
    options = parser.parse_args()
    create(options.source, options.destination)


if __name__ == '__main__':
    main()
