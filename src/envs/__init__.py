from functools import partial
import sys
import os

from .multiagentenv import MultiAgentEnv
from .lbf import LBF
try:
    from .particle import Particle
except:
    pass


def env_fn(env, **kwargs) -> MultiAgentEnv:
    return env(**kwargs)


def sc2_env(**kwargs):
    from smac.env import StarCraft2Env

    return StarCraft2Env(**kwargs)


def stag_hunt_env(**kwargs):
    from .stag_hunt import StagHunt

    return StagHunt(**kwargs)


REGISTRY = {}
REGISTRY["sc2"] = sc2_env
REGISTRY["lbf"] = partial(env_fn, env=LBF)

try:
    REGISTRY["particle"] = partial(env_fn, env=Particle)
except:
    pass

REGISTRY["stag_hunt"] = stag_hunt_env

if sys.platform == "linux":
    os.environ.setdefault("SC2PATH",
                          os.path.join(os.getcwd(), "3rdparty", "StarCraftII"))
