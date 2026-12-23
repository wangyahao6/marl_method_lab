REGISTRY = {}

from .basic_controller import BasicMAC
from .multi_controller import MultiMAC
from .risk_controller import RiskMAC #added for riskq
REGISTRY['risk_mac'] = RiskMAC #added for riskq
REGISTRY["basic_mac"] = BasicMAC
REGISTRY["multi_mac"] = MultiMAC

