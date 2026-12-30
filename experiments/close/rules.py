"""Selection rules shared by training and the offline checker."""
from __future__ import annotations
import hashlib
import io
import json
import numpy as np

HEADS = ("Background", "Field", "Regional")
FIXED = dict(no2="Background", o3="Field", pm25="Regional")
KEYS = ("station", "time_idx", "array_idx", "true", "prediction", "background", "effect")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def encode(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)+"\n").encode("utf8")


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def read_rows(blob):
    with np.load(io.BytesIO(blob),allow_pickle=False) as pack:
        require(set(pack.files) in (set(KEYS),set(KEYS[:5])),"Inconsistent record fields")
        return {k:pack[k] for k in pack.files}


def validate(rows, head, stations, time_index, *, inner, ablation="Full"):
    """Check exact station-major Cartesian products. Never mix validation and test."""
    require(ablation in ("Full","FixedNeighbors","InputConcat","DirectOutput"),"Unknown ablation")
    keys = KEYS[:5] if ablation=="DirectOutput" else KEYS
    require(set(rows)==set(keys),"Prediction schema does not match head")
    require(head in HEADS and len(stations)>0 and len(set(stations))==len(stations),"Invalid head or station identifiers")
    idx = np.arange(504,612) if inner else np.arange(612,720)
    expected = np.asarray(time_index)
    require(expected.shape==(720,) and (np.diff(expected)>0).all(),"Incomplete time axis")
    require(all(rows[k].shape==(108*len(stations),) and np.isfinite(rows[k]).all()
                for k in keys), "Incorrect shape, coverage or values")
    require(np.array_equal(rows["station"],np.repeat(sorted(stations),108))
            and np.array_equal(rows["time_idx"],np.tile(expected[idx],len(stations)))
            and np.array_equal(rows["array_idx"],np.tile(idx,len(stations))),"Misaligned station-hour pairs")
    if ablation=="DirectOutput":
        return
    require(np.allclose(rows["prediction"],rows["background"]+rows["effect"],atol=4e-5,rtol=1e-5),
            "Reconstructed field differs from its component sum")
    if head=="Background":
        require(not rows["effect"].any(),"Background model produced nonzero local effect")
    if head=="Regional":
        bg=rows["background"].reshape(len(stations),108)
        require(np.all(bg==bg[:1]),"Regional mean should be one scalar per hour")


def rmse(y, p):
    e=np.asarray(p,np.float64)-np.asarray(y,np.float64)
    require(e.ndim==1 and e.size>0 and np.isfinite(e).all(),"Invalid metric inputs")
    return float(np.sqrt(np.mean(e*e)))

