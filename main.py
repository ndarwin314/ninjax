from jax import random
import jax


jax.config.update("jax_traceback_filtering", "off")

i=0
while True:
    key = random.key(i)
    key, one, two = random.split(key, num=3)
    crit_chance = 1/24
    is_crit = random.uniform(one) < crit_chance
    damage_roll = random.randint(two, (), minval=85, maxval=101)
    print(damage_roll, is_crit)
    if damage_roll==100 and not is_crit:
        print(i)
        break
    i += 1

