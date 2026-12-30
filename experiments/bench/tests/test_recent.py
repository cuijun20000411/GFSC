"""Tests for station-level transformer neural process adaptations."""
import sys
from pathlib import Path
import unittest
import torch
import numpy as np

BENCH = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(BENCH), str(BENCH.parent / "branch")]
import recent
import train


class TestRecent(unittest.TestCase):
    def test_online_softmax(self):
        torch.manual_seed(12)
        shape=(3,4,55,7)
        q,k,v=[torch.randn(shape,requires_grad=True) for _ in range(3)]
        bias=torch.randn(4,55,55,requires_grad=True)
        keep=torch.rand(3,55)>.4
        keep[0,:32]=False
        keep[1,32:]=False
        keep[2,:]=False
        keep[2,41]=True
        out=recent.scan_attention(q,k,v,bias,keep)
        z=q@k.transpose(-1,-2)/np.sqrt(shape[-1])+bias
        dense=z.masked_fill(~keep[:,None,None,:],-torch.inf).softmax(-1)@v
        torch.testing.assert_close(out,dense,atol=2e-6,rtol=1e-5)
        for a,b in zip(torch.autograd.grad(out.sum(),(q,k,v,bias)),
                       torch.autograd.grad(dense.sum(),(q,k,v,bias))):
            torch.testing.assert_close(a,b,atol=2e-5,rtol=5e-5)

    def test_station_values_never_leak(self):
        torch.manual_seed(42)
        pos=np.column_stack(np.unravel_index(np.arange(55)*18,(27,37)))
        r,c=pos.T
        for pol in ("no2","o3","pm25"):
            cfg=train.D3Config()
            cfg.IMG_SHAPE=(32,40)
            cfg.POLLUTANT=pol
            x=torch.randn(2,7+cfg.EXPECTED_FEATURE_DIMS[pol],32,40)
            y=torch.randn(2,1,32,40)
            obs=torch.zeros_like(y,dtype=torch.bool)
            obs[0,0,r[:35],c[:35]]=True
            obs[1,0,r[35:],c[35:]]=True
            query=~obs
            query[:,:,27:]=False
            query[:,:,:,37:]=False
            target=torch.full_like(y,torch.nan)
            target[:,0,r,c]=y[:,0,r,c]
            target[obs]=torch.nan
            for name in recent.METHODS:
                with self.subTest(pol=pol,method=name):
                    net=recent.build(name,cfg,None,pos)
                    net.eval()
                    with torch.no_grad():
                        a=net(x,obs,y,query)
                        b=net(x,obs,y.masked_fill(~obs,1e6),query)
                    torch.testing.assert_close(a,b)
                    torch.testing.assert_close(a[obs],y[obs])
                    net.train()
                    loss=net.nll(x,obs,y,query,target)
                    self.assertTrue(torch.isfinite(loss))
                    loss.backward()
                    self.assertTrue(all(p.grad is not None and p.grad.isfinite().all()
                                        for p in net.parameters()))


if __name__=="__main__":
    unittest.main()
