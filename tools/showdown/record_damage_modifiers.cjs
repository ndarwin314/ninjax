/* Capture final damage directly from the pinned Showdown simulator.
 * SHOWDOWN_REVISION=<commit> node tools/showdown/record_damage_modifiers.cjs /home/mathy/pokemon-showdown
 */
const fs = require('node:fs');
const root = process.argv[2] || '/home/mathy/pokemon-showdown';
const {Battle, Dex, Teams} = require(root + '/dist/sim');
const revision = process.env.SHOWDOWN_REVISION;
if (!revision) throw new Error('Set SHOWDOWN_REVISION to the simulator checkout commit');
const cases = [
  {},
  {weather:'sunnyday', name:'Flamethrower'},
  {weather:'raindance', name:'Flamethrower'},
  {weather:'raindance', name:'Surf'},
  {roll:85, userType:'Normal'},
  {userType:'Normal', ability:'Adaptability'},
  {userType:'Normal', teraType:'Normal'},
  {userType:'Normal', teraType:'Normal', ability:'Adaptability'},
  {teraType:'Normal', ability:'Adaptability'},
  {status:'brn'},
  {status:'brn', name:'Facade'},
  {status:'brn', ability:'Guts'},
  {ability:'Sniper', crit:true, item:'Life Orb', targetAbility:'Filter', targetType:'Rock'},
  {ability:'Sniper', crit:true, item:'Expert Belt', targetAbility:'Filter', name:'Surf', targetType:'Fire'},
  {ability:'Sniper', crit:true, item:'Expert Belt', targetAbility:'Filter', name:'Surf', targetType:'Fire', userSpeed:50},
  {ability:'Sniper', crit:true, item:'Expert Belt', targetAbility:'Filter', name:'Surf', targetType:'Fire', userSpeed:100},
  {ability:'Neuroforce', item:'Life Orb', targetAbility:'Filter', name:'Surf', targetType:'Fire', screen:true},
  {ability:'Tinted Lens', item:'Life Orb', targetAbility:'Fluffy', targetType:'Rock', screen:true},
  {targetAbility:'Fluffy'},
  {targetAbility:'Fluffy', name:'Flamethrower'},
  {targetAbility:'Fluffy', name:'Fire Punch'},
  {targetAbility:'Ice Scales', name:'Ice Beam', item:'Life Orb', screen:true},
  {targetAbility:'Punk Rock', name:'Hyper Voice', item:'Life Orb', screen:true},
  {targetAbility:'Multiscale', item:'Life Orb', screen:true},
  {targetAbility:'Multiscale', fullHp:false, item:'Life Orb', screen:true},
  {screen:true, ability:'Infiltrator'},
  {screen:true, crit:true},
  {targetType:'Ghost'},
];
const probes = [];
for (const overrides of cases) {
  const c = {name:'Tackle', ability:'No Ability', targetAbility:'No Ability', item:'',
    userType:'Psychic', teraType:'', targetType:'Normal', weather:'', status:'', roll:100,
    crit:false, screen:false, fullHp:true, userSpeed:200, targetSpeed:100, ...overrides};
  const battle = new Battle({formatid:'gen9customgame', seed:[1,2,3,4]});
  battle.setPlayer('p1', {team:Teams.pack([{species:'Mew', ability:c.ability, item:c.item, moves:[c.name]}])});
  battle.setPlayer('p2', {team:Teams.pack([{species:'Mew', ability:c.targetAbility, moves:['Splash']}])});
  battle.makeChoices('team 1', 'team 1');
  const user = battle.p1.active[0], target = battle.p2.active[0];
  user.setType(c.userType); target.setType(c.targetType);
  if (c.teraType) user.terastallized = c.teraType;
  user.status = c.status; user.speed = c.userSpeed; target.speed = c.targetSpeed;
  if (!c.fullHp) target.hp--;
  if (c.weather) battle.field.setWeather(c.weather, user);
  const move = {...Dex.moves.get(c.name)};
  // Infiltrator marks the move before the damage calculation begins.
  battle.runEvent('ModifyMove', user, target, move, move);
  if (c.screen) target.side.addSideCondition(move.category === 'Physical' ? 'reflect' : 'lightscreen', target);
  target.getMoveHitData(move).crit = c.crit;
  battle.randomizer = damage => Math.floor(damage * c.roll / 100);
  for (const baseDamage of [1, 3, 41, 101, 16001]) {
    // modifyDamage adds the formula's +2; our pipeline receives it included.
    // getDamage performs the immunity gate that normally precedes modifyDamage.
    const expected = c.targetType === 'Ghost' && move.type === 'Normal' ?
      Number(battle.actions.getDamage(user, target, move, true) || 0) :
      battle.actions.modifyDamage(baseDamage - 2, user, target, move, true);
    probes.push({...c, baseDamage, expected});
  }
  battle.destroy();
}
fs.writeFileSync('unit_tests/fixtures/showdown/damage-modifiers.json', JSON.stringify({revision, probes}, null, 2) + '\n');
