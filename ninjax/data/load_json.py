import os
import re


import orjson

root = os.path.join(os.path.dirname(os.path.realpath(__file__)), "static")

with open(
        os.path.join(root, "pokedex.json")
) as f:
    dex = orjson.loads(f.read())
# remove CAMOmons
dex = {k: v for k, v in dex.items() if v["num"] > 0}
# remove megas and gmax, currently only targeting gen 9
dex = {k: v for k, v in dex.items() if ("forme" not in v) or ("forme" in v and v["forme"] not in ["Mega", "Gmax"])}

# Showdown omits separate Dex entries for cosmetic forms. Its Random Battle
# generator can still choose them, so give each name the base species' battle
# attributes while preserving any independently defined form entry.
for species in tuple(dex.values()):
    for name in species.get("cosmeticFormes", ()):
        identifier = re.sub(r"[^a-z0-9]", "", name.lower())
        dex.setdefault(identifier, {**species, "name": name, "baseSpecies": species["name"]})
