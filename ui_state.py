"""Small, profile-local UI state. No prompts, credentials or raw session IDs."""
from contextlib import closing
import hashlib
import json
import os
import sqlite3
import tempfile
import time
from pathlib import Path
from .ollaya_client import models

ROOT=Path(__file__).resolve().parent

def data_dir():
    from hermes_constants import get_hermes_home
    path=Path(get_hermes_home())/"plugin-data"/"ollaya-router"
    path.mkdir(mode=0o700,parents=True,exist_ok=True)
    return path

MODES=("off","shadow","auto")

def config():
    cfg=json.loads((ROOT/"router.defaults.json").read_text())
    path=data_dir()/"router.json"
    if path.exists():
        cfg.update(json.loads(path.read_text()))
    if cfg["mode"] not in MODES:
        raise ValueError("Invalid mode")
    return cfg

def runtime_ready(cfg,available=None):
    return cfg.get("decision_model") in (models() if available is None else available)

def auto_ready(cfg,available=None):
    return runtime_ready(cfg,available) and cfg["decision_model"] in cfg.get("verified_decision_models",[]) and any(m.get("verified") and m.get("verified_efforts")
               and m.get("provider")==cfg["provider"]
               and any(e in m.get("efforts",[]) and e in ("none","low","medium","high","xhigh","max")
                       for e in m["verified_efforts"]) for m in cfg["models"])

def save_config(cfg):
    fd,path=tempfile.mkstemp(prefix=".router-",dir=data_dir())
    try:
        with os.fdopen(fd,"w") as f:
            json.dump(cfg,f,indent=2)
            f.write("\n")
        os.replace(path,data_dir()/"router.json")
    finally:
        if os.path.exists(path):
            os.unlink(path)
    return cfg

def set_mode(mode):
    if mode not in MODES:
        raise ValueError("Invalid mode")
    cfg=config()
    if mode=="auto" and not auto_ready(cfg):
        raise ValueError("Automatic routing requires a validated decision model and verified LLM/effort combinations")
    cfg["mode"]=mode
    return save_config(cfg)

def set_decision_model(model):
    if model not in models():
        raise ValueError("Decision model is not installed in Ollaya")
    cfg=config()
    if cfg["decision_model"]!=model:
        cfg["decision_model"]=model
        if cfg["mode"]=="auto":
            cfg["mode"]="shadow"
        save_config(cfg)
    return cfg

def session_key(session_id):
    return hashlib.sha256(session_id.encode()).hexdigest()

def store_latest(session_id,record):
    if not session_id:
        return
    with closing(sqlite3.connect(data_dir()/"ui-state.sqlite",timeout=1)) as db, db:
        db.execute("CREATE TABLE IF NOT EXISTS latest (session TEXT PRIMARY KEY, ts REAL NOT NULL, data TEXT NOT NULL)")
        db.execute("INSERT OR REPLACE INTO latest VALUES (?,?,?)",
                   (session_key(session_id),time.time(),json.dumps(record,separators=(",",":"))))
        db.execute("DELETE FROM latest WHERE session IN (SELECT session FROM latest ORDER BY ts DESC LIMIT -1 OFFSET 128)")

def update_latest(session_id,turn_token,record):
    """Update only the completed turn still on screen; never resurrect an old result."""
    path=data_dir()/"ui-state.sqlite"
    if not session_id or not path.is_file():
        return False
    with closing(sqlite3.connect(path,timeout=1)) as db, db:
        cursor=db.execute("UPDATE latest SET data=? WHERE session=? AND json_extract(data, '$.turn_token')=?",
                          (json.dumps(record,separators=(",",":")),session_key(session_id),turn_token))
        return cursor.rowcount==1

def latest(session_id):
    path=data_dir()/"ui-state.sqlite"
    if not session_id or not path.is_file():
        return None
    with closing(sqlite3.connect(path,timeout=1)) as db:
        row=db.execute("SELECT data FROM latest WHERE session=?",(session_key(session_id),)).fetchone()
    record=json.loads(row[0]) if row else None
    # A restarted gateway cannot finish its previous background job.
    if record and record.get("recommendation_status")=="pending" and time.time()-record.get("timestamp",0)>65:
        record["recommendation_status"]="unavailable"
    return record

def state(session_id=""):
    cfg=config()
    available=models()
    return {"mode":cfg["mode"],"auto_ready":auto_ready(cfg,available),"runtime_ready":runtime_ready(cfg,available),
            "decision_model":cfg["decision_model"],"decision_models":available,
            "provider":cfg["provider"],"latest":latest(session_id) if cfg["mode"]!="off" else None}
