"""Fail-open classifier backed by the local Ollaya daemon."""
import logging
from .ollaya_client import decide
LOG=logging.getLogger(__name__)

def classify(state,model,timeout=15):
    try:
        return decide(state,model,timeout=timeout)
    except Exception as exc:
        LOG.warning("Ollaya classifier unavailable (%s); keeping Hermes route",type(exc).__name__)
        return None
