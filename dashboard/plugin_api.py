"""Authenticated, plugin-scoped UI API; no public server or separate service."""
import importlib.util
import sys
from pathlib import Path
from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel
from typing import Literal

root=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("ollaya_dashboard_package",root/"__init__.py",submodule_search_locations=[str(root)])
package=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=package
spec.loader.exec_module(package)
state=sys.modules[spec.name+".ui_state"]
router=APIRouter()

class ModeRequest(BaseModel):
    mode: Literal["off","shadow","auto"]

@router.get("/state")
def get_state(session_id:str=Query(default="",max_length=256), stored_session_id:str=Query(default="",max_length=256)):
    result=state.state(session_id)
    if result["mode"]!="off" and stored_session_id and stored_session_id!=session_id:
        other=state.latest(stored_session_id)
        if other and (not result["latest"] or other["timestamp"]>result["latest"]["timestamp"]):
            result["latest"]=other
    return result

@router.post("/mode")
def set_mode(body:ModeRequest):
    try:
        state.set_mode(body.mode)
    except ValueError as exc:
        raise HTTPException(409,detail=str(exc))
    return state.state()

class DecisionModelRequest(BaseModel):
    model: str

@router.post("/decision-model")
def set_decision_model(body:DecisionModelRequest):
    try:
        state.set_decision_model(body.model)
    except ValueError as exc:
        raise HTTPException(409,detail=str(exc))
    return state.state()
