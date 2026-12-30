/* Capture the actual Showdown BasePower event result, not a copied formula.
 * SHOWDOWN_REVISION=<commit> node tools/showdown/record_power_modifiers.cjs /home/mathy/pokemon-showdown
 */
const fs = require('node:fs');
const revision = process.env.SHOWDOWN_REVISION;
if (!revision) throw new Error('Set SHOWDOWN_REVISION to the simulator checkout commit');
const root = process.argv[2] || '/home/mathy/pokemon-showdown';
const {Battle, Dex, Teams} = require(root + '/dist/sim');
const cases = [
  ['Tackle', 41, 'Technician', 'Silk Scarf'],
  ['Fire Punch', 55, 'Technician', '', 'Dry Skin'],
  ['Fire Punch', 55, 'Iron Fist', '', 'Dry Skin'],
  ['Hyper Voice', 61, 'Punk Rock', 'Silk Scarf'],
  ['Expanding Force', 40, 'Technician', '', '', 'Psychic Terrain'],
  ['Expanding Force', 81, '', '', '', 'Psychic Terrain'],
  ['Rising Voltage', 40, 'Technician', 'Magnet', '', 'Electric Terrain'],
  ['Rising Voltage', 71, '', 'Magnet', '', 'Electric Terrain'],
  ['Knock Off', 40, 'Technician', '', '', '', 'Leftovers'],
  ['Knock Off', 65, '', '', 'Sticky Hold', '', 'Leftovers'],
  ['Moonblast', 61, 'Fairy Aura', '', 'Aura Break'],
  ['Moonblast', 61, 'Fairy Aura', '', 'Fairy Aura'],
  ['Leaf Blade', 61, 'Sharpness'],
  ['Dragon Pulse', 61, 'Mega Launcher'],
  ['Tackle', 55, 'Pixilate', '', 'Fairy Aura'],
  ['Facade', 41, 'Technician', 'Silk Scarf', '', '', '', 'brn'],
  ['Venoshock', 41, 'Technician', '', '', '', '', '', 'psn'],
  ['Barb Barrage', 41, 'Technician', '', '', '', '', '', 'tox'],
  ['Brine', 41, 'Technician', '', '', '', '', '', '', true],
  ['Psyblade', 41, 'Technician', '', '', 'Electric Terrain'],
  ['Collision Course', 61, 'Technician', '', '', '', '', '', '', false, 'Normal'],
];
const probes = [];
for (const [name, power, ability='', item='', defenderAbility='', terrain='', defenderItem='', userStatus='', targetStatus='', halfHp=false, targetType=''] of cases) {
  const battle = new Battle({formatid:'gen9customgame', seed:[1,2,3,4]});
  const set = {species:'Mew', ability:ability || 'No Ability', item, moves:[name]};
  battle.setPlayer('p1', {team:Teams.pack([set])});
  battle.setPlayer('p2', {team:Teams.pack([{...set, ability:defenderAbility || 'No Ability', item:defenderItem, moves:['Splash']}])});
  battle.makeChoices('team 1', 'team 1');
  const user = battle.p1.active[0], target = battle.p2.active[0];
  if (terrain) battle.field.setTerrain(terrain, user);
  user.status = userStatus; target.status = targetStatus;
  if (halfHp) target.hp = Math.floor(target.maxhp / 2);
  if (targetType) target.setType(targetType);
  const move = {...Dex.moves.get(name), basePower:power, willCrit:false};
  if (ability === 'Pixilate') {
    move.type = 'Fairy';
    move.typeChangerBoosted = user.getAbility();
  }
  // Aura Break marks the move during TryPrimaryHit, before damage calculation.
  battle.runEvent('TryPrimaryHit', target, user, move);
  const run = battle.runEvent.bind(battle);
  let expected;
  battle.runEvent = function(event, ...args) {
    const result = run(event, ...args);
    if (event === 'BasePower') expected = result;
    return result;
  };
  battle.actions.getDamage(user, target, move);
  if (expected === undefined) throw new Error(name);
  probes.push({name,power,ability,item,defenderAbility,terrain,defenderItem,userStatus,targetStatus,halfHp,targetType,expected});
}
const reference = {
  revision,
  format: 'gen9customgame',
  scope: 'BasePower event results after TryPrimaryHit; synthetic powers isolate modifier ordering and rounding.',
  probes,
};
fs.writeFileSync('unit_tests/fixtures/showdown/power-modifiers.json', JSON.stringify(reference,null,2)+'\n');
console.log(`Recorded ${probes.length} Showdown BasePower event results`);
