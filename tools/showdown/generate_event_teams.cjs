// Write one independent, reproducible Gen 9 Random Battle pairing per line.
const path = require('node:path');
const [root, countText, seedText = '0', startText = '0'] = process.argv.slice(2);
const count = Number(countText);
const seed = Number(seedText);
const start = Number(startText);
if (!root || !Number.isInteger(count) || count < 1 || !Number.isInteger(start) || start < 0 || start + count > 2 ** 31 ||
    !Number.isInteger(seed) || seed < 0 || seed >= 2 ** 32) {
  throw Error('Usage: node tools/showdown/generate_event_teams.cjs SHOWDOWN_ROOT GAMES [UINT32_SEED] [START_GAME]');
}
const revision = process.env.SHOWDOWN_REVISION;
if (!revision) throw Error("Set SHOWDOWN_REVISION to the checkout commit");
const {Teams} = require(path.resolve(root, 'dist/sim'));
const format = 'gen9randombattle';
for (let game = start; game < start + count; game++) {
  const teams = [0, 1].map(side => {
    const id = 2 * game + side;
    const key = [seed >>> 16, seed & 65535, id >>> 16, id & 65535];
    return Teams.export(Teams.generate(format, {seed: key}));
  });
  console.log(JSON.stringify({format, revision, seed, game, teams}));
}
