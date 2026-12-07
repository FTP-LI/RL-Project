"""Persist and verify a local StandingFork without replacing the live CUDA graph's array addresses."""
import gzip
import hashlib
import io
import os
from pathlib import Path

import torch
import warp as wp
from getup_release_fork_state import digest,signature


def checksum(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def save_fork(fork,path):
    plant=fork.plant
    data=dict(labels=[name for name,_,_ in plant.slots],
        values=[v.numpy() if isinstance(v,wp.array) else v for v in plant.values],
        rng=plant.rng,physical=plant.expected,controller=fork.fields,controller_hash=fork.expected)
    tmp=path.with_suffix('.partial')
    with gzip.open(tmp,'wb',compresslevel=1) as f:torch.save(data,f)
    os.replace(tmp,path)
    return checksum(path)


def load_fork(fork,path,expected_sha256):
    # Only the locally generated archive recorded by the capture job is valid here.
    assert checksum(path)==expected_sha256
    with gzip.open(path,'rb') as f:
        saved=torch.load(io.BytesIO(f.read()),weights_only=False)
    plant=fork.plant
    assert saved['labels']==[name for name,_,_ in plant.slots]
    for i,(ref,v) in enumerate(zip(plant.values,saved['values'],strict=True)):
        if isinstance(ref,wp.array):
            if ref.size:ref.assign(v)
        else:plant.values[i]=v
    plant.rng=saved['rng']
    plant.synchronize()
    observed=plant.signatures(plant.values,plant.rng)
    assert observed==saved['physical']
    plant.expected=observed
    fork.fields=saved['controller']
    fork.expected=digest(signature(fork.fields))
    assert fork.expected==saved['controller_hash']
    return fork.restore()
