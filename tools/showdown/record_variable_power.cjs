/* Evaluate the pinned simulator's actual intrinsic-power callbacks.
 * SHOWDOWN_REVISION=<commit> node tools/showdown/record_variable_power.cjs <showdown-root>
 */
const fs = require('node:fs');
const revision = process.env.SHOWDOWN_REVISION;
if (!revision) throw new Error('Set SHOWDOWN_REVISION to the simulator checkout commit');
const {Battle, Dex} = require((process.argv[2] || '/home/mathy/pokemon-showdown') + '/dist/sim');
const context = {debug() {}};
const simulator = new Battle({formatid:'gen9customgame', seed:[1,2,3,4]});
const probes = [];
function record(helper, name, args, user, target, power) {
  const move = {...Dex.moves.get(name), ...(power === undefined ? {} : {basePower:power})};
  const raw = move.basePowerCallback.call(context, user, target, move);
  const expected = simulator.clampIntRange(raw, 1);
  probes.push({helper, name, args, expected});
}
for (const status of ['', 'brn', 'psn', 'tox', 'par', 'slp', 'frz']) {
  for (const comatose of [false, true]) {
    record('status', 'Hex', [65, status, comatose], {},
      {status, hasAbility(name) { return name === 'comatose' && comatose; }}, 65);
  }
}
for (const hp of [1, 2, 33, 50, 99, 100]) {
  record('user_hp', 'Eruption', [150, hp, 100], {hp, maxhp:100}, {}, 150);
  record('target_hp', 'Crush Grip', [120, hp, 100], {}, {hp, maxhp:100});
  record('target_hp', 'Hard Press', [100, hp, 100], {}, {hp, maxhp:100});
}
for (const [userSpeed, targetSpeed] of [[0,100], [100,0], [0,0], [49,100], [99,100],
    [100,100], [199,100], [200,100], [299,100], [300,100], [399,100], [400,100]]) {
  const user = {getStat() { return userSpeed; }};
  const target = {getStat() { return targetSpeed; }};
  record('electro', 'Electro Ball', [userSpeed,targetSpeed], user, target);
  record('gyro', 'Gyro Ball', [userSpeed,targetSpeed], user, target);
}
fs.writeFileSync('unit_tests/fixtures/showdown/variable-power.json',
  JSON.stringify({revision, scope:'Intrinsic callbacks followed by simulator clampIntRange; positive HP and explicit speed edge cases.', probes}, null, 2)+'\n');
console.log(`Recorded ${probes.length} intrinsic-power reference results`);
