"""Spatially held out comparisons for three pollutants on the Chengdu grid."""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
from pathlib import Path
import tempfile
import platform

for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(k,"1")
import numpy as np
import pandas as pd
import torch

import scipy
import geometry
import raw_data
import reference
import region_plan
import train as hm

HERE=Path(__file__).resolve().parent
SEED=42
LABELS=dict(no2="NO₂",o3="O₃",pm25="PM₂.₅")


def log(msg):
    print(msg,flush=True)


def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True).encode()).hexdigest()[:16]


@contextlib.contextmanager
def exclusive(path):
    with path.open("a+b") as fp:
        if os.name=="nt":
            import msvcrt
            fp.seek(0)
            try:
                msvcrt.locking(fp.fileno(),msvcrt.LK_NBLCK,1)
            except OSError as exc:
                raise RuntimeError("The output directory is in use.") from exc
        else:
            import fcntl
            try:
                fcntl.flock(fp,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError("The output directory is in use.") from exc
        yield


def prepare(args):
    source=args.raw.expanduser().resolve()
    kw=dict(grid_csv=args.grid_csv,stations_csv=args.stations_csv)
    inputs=raw_data.input_hashes(source,args.pollutants,**kw)
    cache=args.out/"cache"/digest([inputs,raw_data._hash(HERE/"raw_data.py"),np.__version__])
    cache.parent.mkdir(parents=True,exist_ok=True)
    if not cache.is_dir():
        tmp=Path(tempfile.mkdtemp(prefix="build_",dir=cache.parent))
        raw_data.prepare(source,tmp,args.pollutants,**kw)
        if raw_data.input_hashes(source,args.pollutants,**kw)!=inputs:
            raise RuntimeError("Input data changed during preprocessing. Restart.")
        tmp.rename(cache)
    audit=json.loads((cache/"audit.json").read_text(encoding="utf-8"))
    if audit["input_hashes"]!=inputs or any(raw_data._hash(cache/k)!=v for k,v in audit["output_hashes"].items()):
        raise ValueError("Cached files changed. Use a new --out.")
    return cache/"grid37",audit



def make_plans(pos, coords, protocol):
    if protocol=="block":
        plans=[region_plan.make_plan(pos,h) for h in geometry.split5(coords)]
    elif protocol=="loso":
        # A singleton cannot use a within-region distance. Match the nearest
        # remaining neighbour distance without looking at any concentrations.
        dist=reference._distance(pos,pos)
        np.fill_diagonal(dist,np.inf)
        plans=[]
        for i in range(len(pos)):
            pool=np.delete(np.arange(len(pos)),i)
            typical=np.min(dist[np.ix_(pool,pool)],axis=1)
            inner=int(pool[np.argmin(np.abs(typical-dist[i].min()))])
            plans.append(dict(outer=[i],inner=[inner]))
    else:
        raise ValueError(protocol)
    if sorted(i for p in plans for i in p["outer"])!=list(range(55)):
        raise RuntimeError("The outer folds do not cover each station exactly once.")
    for p in plans:
        if set(p["outer"]) & set(p["inner"]) or len(p["inner"])!=len(p["outer"]):
            raise RuntimeError("Inner and outer sets must be disjoint and of equal size.")
    return [dict(outer=sorted(map(int,p["outer"])),inner=sorted(map(int,p["inner"]))) for p in plans]


def configure(args,base,pol):
    cfg=hm.D3Config()
    cfg.POLLUTANT=pol
    cfg.METHOD="Field"
    cfg.QUICK=args.smoke
    cfg.BATCH_SIZE=args.batch_size
    cfg.NUM_WORKERS=args.workers
    cfg.IMG_SHAPE=(32,40)
    cfg.DATA_ROOT_DIR=base
    if args.smoke:
        cfg.EPOCHS=2
        cfg.FIRST_SELECTION=1
        cfg.CURRICULUM_EPOCH=1
        cfg.NUM_WORKERS=0
    return cfg


def environment(args):
    import rh4_final_strict_light as core
    requested = getattr(args, "device", "auto")
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("No CUDA device available. Select --device cpu or check your PyTorch installation.")
    hm.DEVICE = core.DEVICE = torch.device(requested)
    hm.USE_AMP = core.USE_AMP = requested == "cuda"
    if not hm.USE_AMP:
        torch.set_num_threads(min(4, os.cpu_count() or 1))
    versions = dict(python=platform.python_version(), torch=str(torch.__version__),
                    numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__,
                    device=str(hm.DEVICE), cuda=torch.version.cuda,
                    hardware=torch.cuda.get_device_name(0) if hm.USE_AMP else "CPU")
    return versions


def code_hashes():
    return {f.name:hashlib.sha256(f.read_text(encoding="utf-8-sig").encode()).hexdigest()
            for f in sorted(HERE.glob("*.py"))}


def data_key(audit,pol):
    prefix="grid37/"+pol+"/"
    hashes={str(k).replace(chr(92),"/"):v for k,v in audit["output_hashes"].items()}
    files={k:v for k,v in hashes.items() if k.startswith(prefix)}
    if any(prefix+n+".npy" not in files for n in ("cov_img_full","conc_img_raw",
            "station_positions","time_splits","valid_grid_mask","coord_img","valid_time_indices","grid_positions")):
        raise ValueError("Missing checksums for preprocessed arrays.")
    return digest([files,audit["station_grid_ids"]])


