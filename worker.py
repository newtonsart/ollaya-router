"""Fail-open classifier backed by the local Ollaya daemon."""
import logging
from .ollaya_client import decide
LOG=logging.getLogger(__name__)

def classify(state,model):
    try:
        return decide(state,model)
    except Exception as exc:
        LOG.warning("Ollaya classifier unavailable (%s); keeping Hermes route",type(exc).__name__)
        return None
