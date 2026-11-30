#!/usr/bin/env python3
import argparse,hashlib
from pathlib import Path
import numpy as np

def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""): h.update(chunk)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser();p.add_argument("--basis",type=Path,required=True);p.add_argument("--bank-dir",type=Path,required=True);a=p.parse_args()
    u=np.load(a.basis,allow_pickle=False);assert u.shape==(1024,4) and np.isfinite(u).all()
    print("basis",u.shape,u.dtype,"orth_error",np.max(np.abs(u.T@u-np.eye(4))),sha(a.basis))
    for label in ["arabic","chinese","hindi","korean","spanish","vietnamese"]:
        f=a.bank_dir/f"bank_nat_{label}.npy";b=np.load(f,mmap_mode="r",allow_pickle=False)
        assert b.shape==(50000,1024) and np.isfinite(b).all()
        print(label,b.shape,b.dtype,sha(f))
if __name__=="__main__":main()
