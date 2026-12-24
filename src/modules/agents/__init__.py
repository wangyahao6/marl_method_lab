REGISTRY = {}

from .macpro_pin import PINAgent
from .population_attention import PopulationAttention
from .single_ff_rnn_agent import SingleFFRNNAgent

REGISTRY["single_ff_rnn"] = SingleFFRNNAgent
REGISTRY["pin"] = PINAgent
REGISTRY["pia"] = PopulationAttention
