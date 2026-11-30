import sys
from pathlib import Path
import numpy as np
import torch
import pandas as pd
import pytest
from types import SimpleNamespace
from scipy.spatial.distance import cdist

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from pace_ac.transport import selective_uot_align, uot_barycentric
from pace_ac.runner import hard_retrieve_features, maybe_resample_features, parse_args
from pace_ac.retrieval import fast_cosine_dist
from scripts.build_banks import Reservoir, select_frames_for_bank

@pytest.mark.parametrize("gamma", [0.,.7,1.])
def test_legacy_retrieval(gamma):
    g=torch.Generator().manual_seed(71)
    q=torch.randn(7,12,generator=g); b=torch.randn(16,12,generator=g)
    y,_=hard_retrieve_features(q,b,topk=4,gamma=gamma,target_duration=7*320/16000,sr=16000,hop_length=320,device=torch.device("cpu"))
    qr=maybe_resample_features(q,7*320/16000,16000,320)
    idx=fast_cosine_dist(qr,b).topk(4,largest=False).indices
    expected=qr+gamma*(b[idx].mean(1)-qr)
    torch.testing.assert_close(y,expected)

def test_accent_retrieval_fetches_full_vectors():
    # Full-space and accent-space choose different neighbours.
    q=torch.tensor([[1.,0.,100.],[1.,0.,100.]])
    b=torch.tensor([[1.,0.,-100.],[0.2,1.,100.]])
    basis=torch.tensor([[1.,0.],[0.,1.],[0.,0.]])
    kw=dict(topk=1,gamma=1.,target_duration=2*320/16000,sr=16000,hop_length=320,device=torch.device("cpu"))
    legacy,_=hard_retrieve_features(q,b,**kw)
    paper,_=hard_retrieve_features(q,b,basis=basis,**kw)
    torch.testing.assert_close(legacy,b[1].expand_as(q));torch.testing.assert_close(paper,b[0].expand_as(q))

def test_bank_finite_filter_and_reservoir():
    z=np.array([[0,0],[1,1],[2,2],[3,3],[np.nan,1]],dtype=np.float32)
    np.random.seed(1234); selected=select_frames_for_bank(z,2,.25)
    assert selected.shape==(2,2) and np.isfinite(selected).all()
    r=Reservoir(2,2);r.add_many(selected);r.add_many(z[1:4]);assert r.n_seen==5 and r.get_all().shape==(2,2)

def test_uot_cost_modes_with_stub_solver(monkeypatch):
    # This test checks the cost supplied to POT and geometry, NOT the numerical Sinkhorn solver.
    calls=[]
    def sinkhorn(a,b,c,**kwargs):
        calls.append(c.copy());return np.outer(a,b)
    fake=SimpleNamespace(dist=lambda a,b,metric:cdist(a,b,metric=metric).astype(np.float32),unbalanced=SimpleNamespace(sinkhorn_unbalanced=sinkhorn))
    monkeypatch.setitem(sys.modules,"ot",fake)
    q=np.array([[1.,2.,3.],[2.,4.,5.]],np.float32);b=np.array([[3.,5.,8.],[2.,9.,2.]],np.float32)
    basis=np.eye(3,dtype=np.float32)[:,:2]
    y=selective_uot_align(q,b,basis,downsample=1,alpha=.4)
    p=basis@basis.T
    c=cdist(q@p,b@p,metric="sqeuclidean")
    np.testing.assert_allclose(calls[0],c**2)
    np.testing.assert_allclose(y[:,2],q[:,2])
    selective_uot_align(q,b,basis,downsample=1,alpha=1.,cost_mode="squared_euclidean")
    np.testing.assert_allclose(calls[1],c)

def test_actual_pot_solver():
    pytest.importorskip("ot",reason="POT not installed in this test environment")
    q=np.array([[.1,.2,.3],[.2,.1,.4],[.3,.1,.2]],np.float32);b=q+.03;basis=np.eye(3,dtype=np.float32)[:,:2]
    y=selective_uot_align(q,b,basis,reg=.01,reg_m=.1,downsample=1,alpha=.4)
    assert y.shape==q.shape and np.isfinite(y).all();np.testing.assert_allclose(y[:,2],q[:,2])

def test_protocol_exact_partition():
    jobs=pd.read_csv(ROOT/"protocols/jobs_full.csv")
    folds=[pd.read_csv(ROOT/f"protocols/crossfit/fold{i}.csv") for i in range(4)]
    assert len(jobs)==5000 and jobs.utt_id.nunique()==1000 and jobs.src_spk.nunique()==24
    assert (jobs.src_acc!=jobs.tgt_acc).all() and (jobs.groupby("utt_id").size()==5).all()
    assert [len(f) for f in folds]==[1230,1250,1250,1270]
    assert len(set.union(*(set(f.src_spk) for f in folds)))==24
    assert set(jobs.itertuples(index=False,name=None))==set(pd.concat(folds).itertuples(index=False,name=None))
    assert not jobs.src_wav.str.startswith("/").any()

@pytest.mark.parametrize("profile,alpha,space,stride",[("historical-v4",.4,"full",5),("manuscript",1.,"accent",1)])
def test_explicit_profiles(monkeypatch,profile,alpha,space,stride):
    monkeypatch.setattr(sys,"argv",["pace_ac/runner.py","--profile",profile,"--experiment","full","--jobs_csv","a.csv","--bank_dir","b","--out_root","o","--U_nat","u.npy"])
    a=parse_args();assert (a.alpha_n,a.retrieval_space,a.downsample,a.match_stride)==(alpha,space,stride,stride)
