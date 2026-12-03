"""Python ability identity rules safe to import during a JAX trace."""
from ninjax.enums.abilities import AbilityEnum
from ninjax.enums.moves import MoveType
from ninjax.enums.pokemon import Status


def mycelium_might_applies(ability, category):
    """Check whether Mycelium Might affects the selected move category."""
    return (ability == AbilityEnum.MYCELIUM_MIGHT) & (category == MoveType.STATUS)


def is_mold_breaker(ability):
    """Identify the three abilities that reveal themselves and bypass on any move."""
    return ((ability == AbilityEnum.MOLD_BREAKER) | (ability == AbilityEnum.TERAVOLT) |
            (ability == AbilityEnum.TURBOBLAZE))


def counts_as_asleep(status, ability):
    """Check sleep-like eligibility for effects that recognize Comatose."""
    return (status == Status.SLEEP) | (ability == AbilityEnum.COMATOSE)


UNCHANGEABLE_ABILITIES = (AbilityEnum.AS_ONE_CHILLING, AbilityEnum.AS_ONE_GRIM,
    AbilityEnum.BATTLE_BOND, AbilityEnum.COMATOSE, AbilityEnum.DISGUISE, AbilityEnum.GULP_MISSILE,
    AbilityEnum.ICE_FACE, AbilityEnum.MULTITYPE, AbilityEnum.POWER_CONSTRUCT, AbilityEnum.RKS_SYSTEM,
    AbilityEnum.SCHOOLING, AbilityEnum.SHIELDS_DOWN, AbilityEnum.STANCE_CHANGE, AbilityEnum.TERA_SHIFT,
    AbilityEnum.ZEN_MODE, AbilityEnum.ZERO_TO_HERO)

TRANSFORM_SUPPRESSED_ABILITIES = (
    AbilityEnum.DISGUISE,
    AbilityEnum.GULP_MISSILE,
    AbilityEnum.HUNGER_SWITCH,
    AbilityEnum.ICE_FACE,
    AbilityEnum.NEUTRALIZING_GAS,
    AbilityEnum.PROTOSYNTHESIS,
    AbilityEnum.QUARK_DRIVE,
    AbilityEnum.TERA_SHIFT,
    AbilityEnum.ZERO_TO_HERO,
)

SWAP_BLOCKED_ABILITIES = (
    AbilityEnum.POISON_PUPPETEER,
    AbilityEnum.EMBODY_ASPECT_TEAL, AbilityEnum.EMBODY_ASPECT_WELLSPRING,
    AbilityEnum.EMBODY_ASPECT_HEARTHFLAME, AbilityEnum.EMBODY_ASPECT_CORNERSTONE,
    AbilityEnum.TERAFORM_ZERO,
    AbilityEnum.AS_ONE_CHILLING,
    AbilityEnum.AS_ONE_GRIM,
    AbilityEnum.BATTLE_BOND,
    AbilityEnum.COMATOSE,
    AbilityEnum.COMMANDER,
    AbilityEnum.DISGUISE,
    AbilityEnum.HUNGER_SWITCH,
    AbilityEnum.ICE_FACE,
    AbilityEnum.ILLUSION,
    AbilityEnum.MULTITYPE,
    AbilityEnum.NEUTRALIZING_GAS,
    AbilityEnum.POWER_CONSTRUCT,
    AbilityEnum.PROTOSYNTHESIS,
    AbilityEnum.QUARK_DRIVE,
    AbilityEnum.RKS_SYSTEM,
    AbilityEnum.SCHOOLING,
    AbilityEnum.SHIELDS_DOWN,
    AbilityEnum.STANCE_CHANGE,
    AbilityEnum.TERA_SHIFT,
    AbilityEnum.WONDER_GUARD,
    AbilityEnum.ZEN_MODE,
    AbilityEnum.ZERO_TO_HERO,
)

ROLE_PLAY_BLOCKED_ABILITIES = (
    AbilityEnum.POISON_PUPPETEER,
    AbilityEnum.EMBODY_ASPECT_TEAL, AbilityEnum.EMBODY_ASPECT_WELLSPRING,
    AbilityEnum.EMBODY_ASPECT_HEARTHFLAME, AbilityEnum.EMBODY_ASPECT_CORNERSTONE,
    AbilityEnum.TERAFORM_ZERO,
    AbilityEnum.AS_ONE_CHILLING,
    AbilityEnum.AS_ONE_GRIM,
    AbilityEnum.BATTLE_BOND,
    AbilityEnum.COMATOSE,
    AbilityEnum.COMMANDER,
    AbilityEnum.DISGUISE,
    AbilityEnum.FLOWER_GIFT,
    AbilityEnum.FORECAST,
    AbilityEnum.HUNGER_SWITCH,
    AbilityEnum.ICE_FACE,
    AbilityEnum.ILLUSION,
    AbilityEnum.IMPOSTER,
    AbilityEnum.MULTITYPE,
    AbilityEnum.NEUTRALIZING_GAS,
    AbilityEnum.POWER_CONSTRUCT,
    AbilityEnum.PROTOSYNTHESIS,
    AbilityEnum.QUARK_DRIVE,
    AbilityEnum.RKS_SYSTEM,
    AbilityEnum.SCHOOLING,
    AbilityEnum.SHIELDS_DOWN,
    AbilityEnum.STANCE_CHANGE,
    AbilityEnum.TERA_SHIFT,
    AbilityEnum.TRACE,
    AbilityEnum.WONDER_GUARD,
    AbilityEnum.ZEN_MODE,
    AbilityEnum.ZERO_TO_HERO,
)

TRACE_BLOCKED_ABILITIES = (
    AbilityEnum.POISON_PUPPETEER,
    AbilityEnum.EMBODY_ASPECT_TEAL, AbilityEnum.EMBODY_ASPECT_WELLSPRING,
    AbilityEnum.EMBODY_ASPECT_HEARTHFLAME, AbilityEnum.EMBODY_ASPECT_CORNERSTONE,
    AbilityEnum.TERAFORM_ZERO,
    AbilityEnum.AS_ONE_CHILLING,
    AbilityEnum.AS_ONE_GRIM,
    AbilityEnum.BATTLE_BOND,
    AbilityEnum.COMATOSE,
    AbilityEnum.COMMANDER,
    AbilityEnum.DISGUISE,
    AbilityEnum.FLOWER_GIFT,
    AbilityEnum.FORECAST,
    AbilityEnum.HUNGER_SWITCH,
    AbilityEnum.ICE_FACE,
    AbilityEnum.ILLUSION,
    AbilityEnum.IMPOSTER,
    AbilityEnum.MULTITYPE,
    AbilityEnum.NEUTRALIZING_GAS,
    AbilityEnum.POWER_CONSTRUCT,
    AbilityEnum.PROTOSYNTHESIS,
    AbilityEnum.QUARK_DRIVE,
    AbilityEnum.RKS_SYSTEM,
    AbilityEnum.SCHOOLING,
    AbilityEnum.SHIELDS_DOWN,
    AbilityEnum.STANCE_CHANGE,
    AbilityEnum.TERA_SHIFT,
    AbilityEnum.TRACE,
    AbilityEnum.ZEN_MODE,
    AbilityEnum.ZERO_TO_HERO,
)

ENTRAINMENT_BLOCKED_ABILITIES = (
    AbilityEnum.POISON_PUPPETEER,
    AbilityEnum.AS_ONE_CHILLING,
    AbilityEnum.AS_ONE_GRIM,
    AbilityEnum.BATTLE_BOND,
    AbilityEnum.COMATOSE,
    AbilityEnum.COMMANDER,
    AbilityEnum.DISGUISE,
    AbilityEnum.FLOWER_GIFT,
    AbilityEnum.FORECAST,
    AbilityEnum.HUNGER_SWITCH,
    AbilityEnum.ICE_FACE,
    AbilityEnum.ILLUSION,
    AbilityEnum.IMPOSTER,
    AbilityEnum.MULTITYPE,
    AbilityEnum.NEUTRALIZING_GAS,
    AbilityEnum.POWER_CONSTRUCT,
    AbilityEnum.PROTOSYNTHESIS,
    AbilityEnum.QUARK_DRIVE,
    AbilityEnum.RKS_SYSTEM,
    AbilityEnum.SCHOOLING,
    AbilityEnum.SHIELDS_DOWN,
    AbilityEnum.STANCE_CHANGE,
    AbilityEnum.TERA_SHIFT,
    AbilityEnum.TRACE,
    AbilityEnum.WONDER_GUARD,
    AbilityEnum.ZEN_MODE,
    AbilityEnum.ZERO_TO_HERO,
)
