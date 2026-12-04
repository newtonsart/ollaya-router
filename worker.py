"""Fail-open classifier backed by the local Ollaya daemon."""
import logging
from urllib.error import HTTPError
from .ollaya_client import decide
LOG=logging.getLogger(__name__)

def classify(state,model,timeout=15,rubric="legacy"):
    try:
        return decide(state,model,timeout=timeout,rubric=rubric)
    except HTTPError as exc:
        # Keep the HTTP status, not the response body or prompt.
        LOG.warning("Ollaya classifier unavailable (HTTP %s); keeping Hermes route",exc.code)
        return None
    except Exception as exc:
        LOG.warning("Ollaya classifier unavailable (%s); keeping Hermes route",type(exc).__name__)
        return None
