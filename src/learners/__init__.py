from .q_learner import QLearner
from .dmaq_qatten_learner import DMAQ_qattenLearner


REGISTRY = {}

REGISTRY["q_learner"] = QLearner
REGISTRY["dmaq_qatten_learner"] = DMAQ_qattenLearner
