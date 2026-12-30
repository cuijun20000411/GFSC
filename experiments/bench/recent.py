"""Single-hour PyTorch implementations for *station scoring* on the Chengdu data.

ViTNP25: gridded pseudo-token TNP, Ashman et al. ICML 2025, sections 4.1-4.4.
https://proceedings.mlr.press/v267/ashman25a.html
BSA_TNP26: Jenson et al. AISTATS 2026, section 4 and Appendix A.
https://proceedings.mlr.press/v300/jenson26a.html
See README.md for the benchmark-specific choices. No pretrained weights.
"""
from __future__ import annotations
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

METHODS = ("ViTNP25", "BSA_TNP26")
D = 64


def mlp(*dims):
    seq = []
    for i, (a, b) in enumerate(zip(dims, dims[1:])):
        if i:
            seq.append(nn.GELU())
        seq.append(nn.Linear(a, b))
    return nn.Sequential(*seq)


class StationNP(nn.Module):
    """All 55 coordinates are known. Hidden targets are never passed as context."""
    def __init__(self, shape, station_rc):
        super().__init__()
        rc = torch.as_tensor(np.asarray(station_rc), dtype=torch.long)
        if (rc.shape != (55,2) or len(rc.unique(dim=0)) != 55 or (rc < 0).any()
                or (rc[:,0] >= 27).any() or (rc[:,1] >= 37).any()):
            raise ValueError("Expected 55 distinct positions on a 27 x 37 grid")
        self.register_buffer("idx", rc[:,0]*shape[1]+rc[:,1])
        self.register_buffer("rc", rc.float())
        self.head = mlp(D,256,D,2)

    def forward(self, inputs, observed_mask, known_values, query, *, distribution=False):
        # No concentration-derived GFSC input channels. No station identifiers.
        keep = observed_mask.flatten(1).index_select(1,self.idx).bool()
        y = known_values.flatten(1).index_select(1,self.idx).masked_fill(~keep,0.)
        env = inputs[:,7:].flatten(2).transpose(1,2)
        env_st = env.index_select(1,self.idx)
        loc = self.encode(keep,y,env,env_st)
        mu, raw_scale = self.head(loc).unbind(-1)
        sigma = 0.05 + F.softplus(raw_scale)
        if distribution:
            return mu, sigma
        # Non-station cells are never scored or exported as maps.
        pred = torch.zeros_like(known_values).flatten(1)
        pred = pred.scatter(1,self.idx.expand(len(inputs),-1),mu)
        return torch.where(observed_mask.bool(),known_values,pred.view_as(known_values))

    def nll(self, x, obs, known, query, targets):
        mu,sigma = self(x,obs,known,query,distribution=True)
        y = targets.flatten(1).index_select(1,self.idx)
        take = y.isfinite()
        y,mu,sigma = y[take],mu[take],sigma[take]
        return (sigma.log()+0.5*((y-mu)/sigma).square()+0.5*math.log(2*math.pi)).mean()


class CrossBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = nn.MultiheadAttention(D,4,batch_first=True)
        self.ln1 = nn.LayerNorm(D)
        self.ln2 = nn.LayerNorm(D)
        self.ff = mlp(D,D*4,D)

    def forward(self,q,kv,mask=None):
        # Each row is one grid cell or one query and its own local token set.
        b,n,k,d = kv.shape
        kv = kv.reshape(b*n,k,d)
        if mask is not None:
            mask = mask.reshape(b*n,k)
        a = self.attn(q.reshape(b*n,1,d),kv,kv,key_padding_mask=mask,need_weights=False)[0]
        t = self.ln1(q+a.reshape(b,n,d))
        return self.ln2(t+self.ff(t))


class ViTNP(StationNP):
    """k=1 pseudo-token encoder, coarse ViT, 3x3 local cross-attention decoder."""
    def __init__(self,shape,rc,channels):
        super().__init__(shape,rc)
        rows,cols = 6,8
        r,c = torch.meshgrid(torch.arange(27),torch.arange(37),indexing="ij")
        self.register_buffer("grid_idx",(r*shape[1]+c).ravel())
        points = torch.stack([r.ravel()/26,c.ravel()/36],-1)
        stations = self.rc/torch.tensor([26.,36.])
        self.register_buffer("grid_xy",points)
        self.register_buffer("station_xy",stations)
        yr,xc = torch.linspace(0,1,rows), torch.linspace(0,1,cols)
        centers = torch.cartesian_prod(yr,xc)
        # Each station and each of the 999 environmental tokens goes to one cell.
        owner = torch.cdist(torch.cat((points,stations)),centers).argmin(-1)
        bins = [torch.where(owner==j)[0] for j in range(len(centers))]
        if any(len(b)==0 for b in bins):
            raise RuntimeError("Empty pseudo-token neighbourhood")
        # Padding refers to one extra masked dummy token at the end of the array.
        self.register_buffer("slots",nn.utils.rnn.pad_sequence(
            bins,batch_first=True,padding_value=len(owner)))
        rr = (stations[:,0,None]-yr).abs().topk(3,largest=False).indices
        cc = (stations[:,1,None]-xc).abs().topk(3,largest=False).indices
        self.register_buffer("decode_ids",(rr[:,:,None]*cols+cc[:,None,:]).flatten(1))
        self.env = mlp(channels+2,128,D)
        self.obs = mlp(3,128,D)
        self.target = mlp(channels+2,128,D)
        self.pseudo = nn.Parameter(torch.randn(1,rows*cols,D)*0.02)
        self.grid_encoder = CrossBlock()
        self.processor = nn.Sequential(*(nn.TransformerEncoderLayer(
            D,4,256,batch_first=True,dropout=0.,activation="gelu",norm_first=True
        ) for _ in range(4)),nn.LayerNorm(D))
        self.decoder = CrossBlock()

    def encode(self,keep,y,env,env_st):
        b = len(y)
        stations = self.station_xy.expand(b,-1,-1)
        coords = self.grid_xy.expand(b,-1,-1)
        xy_env = torch.cat([coords,env.index_select(1,self.grid_idx)],-1)
        te = self.env(xy_env)
        tc = self.obs(torch.cat((stations,y.unsqueeze(-1)),dim=-1))
        tokens = torch.cat([te,tc,te.new_zeros(b,1,D)],1)
        missing = torch.cat([keep.new_zeros(b,999), ~keep, keep.new_ones(b,1)],1)
        hidden = self.grid_encoder(self.pseudo.expand(b,-1,-1),
                                   tokens[:,self.slots],missing[:,self.slots])
        grid = self.processor(hidden)
        queries = self.target(torch.cat([stations,env_st],-1))
        return self.decoder(queries,grid[:,self.decode_ids])


def scan_attention(q,k,v,bias,keep,chunk=32):
    """Exact biased softmax attention using an online key-block reduction.

    An empty chunk contributes zero mass. The observation mask is applied before
    taking maxima. No target-to-target or context-to-target information flow.
    """
    acc = torch.zeros_like(q)
    den = q.new_zeros((*q.shape[:-1],1))
    top = torch.full_like(den,-torch.inf)
    for start in range(0,k.size(-2),chunk):
        sl = slice(start,start+chunk)
        z = (q @ k[:,:,sl,:].transpose(-1,-2))/math.sqrt(q.size(-1))
        z = (z+bias[...,sl]).masked_fill(~keep[:,None,None,sl],-torch.inf)
        hi = torch.maximum(top,z.amax(-1,keepdim=True)).detach()
        safe = torch.where(hi.isfinite(),hi,torch.zeros_like(hi))
        carry = torch.exp(top-safe)
        p = torch.exp(z-safe)
        acc = carry*acc + p @ v[:,:,sl,:]
        den = carry*den + p.sum(-1,keepdim=True)
        top = hi
    return acc/den.clamp_min(1e-12)


class KRBlock(nn.Module):
    """Shared update for observed and query rows. Per-head trainable RBF mixtures."""
    def __init__(self):
        super().__init__()
        self.pre = nn.LayerNorm(D)
        self.qkv = nn.Linear(D,3*128)
        self.out = nn.Linear(128,D)
        self.ff = nn.Sequential(nn.LayerNorm(D),mlp(D,256,D))
        self.coef = nn.Parameter(torch.ones(4,5)*0.4)
        self.log_beta = nn.Parameter(torch.tensor([0.5,0.125,0.03125,0.0078125,
                                                     0.001953125]).log().repeat(4,1))

    def forward(self,x,d2,keep):
        b,n = keep.shape
        q,k,v = self.qkv(self.pre(x)).view(b,n,3,4,32).permute(2,0,3,1,4).unbind(0)
        kernels = torch.exp(-self.log_beta.exp()[:,:,None,None]*d2)
        bias = (self.coef[:,:,None,None]*kernels).sum(1)
        a = scan_attention(q,k,v,bias,keep)
        x = x+self.out(a.transpose(1,2).reshape(b,n,128))
        return x+self.ff(x)


class BSATNP(StationNP):
    def __init__(self,shape,rc,channels):
        super().__init__(shape,rc)
        self.register_buffer("d2",(self.rc[:,None]-self.rc[None]).square().sum(-1))
        self.embed = mlp(channels+2,256,128,D)
        self.blocks = nn.ModuleList(KRBlock() for _ in range(6))
        self.norm = nn.LayerNorm(D)

    def encode(self,keep,y,env,env_st):
        # No absolute coordinates in the embedding. Time is common to all points.
        x = self.embed(torch.cat([env_st,keep.unsqueeze(-1).float(),y.unsqueeze(-1)],-1))
        for block in self.blocks:
            x = block(x,self.d2,keep)
        return self.norm(x)


def build(name,cfg,groups,station_rc):
    cls = {"ViTNP25":ViTNP,"BSA_TNP26":BSATNP}[name]
    return cls(cfg.IMG_SHAPE,station_rc,int(cfg.EXPECTED_FEATURE_DIMS[cfg.POLLUTANT]))
