"""Walkway-node posterior model for Image2GPS; weights (and all buffers) are loaded from model.pt by the evaluator.

One network per entry of ARCHS (ConvNeXt-Tiny or EfficientNet-V2-S from torchvision with weights=None, or
the DINOv2 ViT-S/14 below; nothing is downloaded at construction), each with a Linear head giving logits over
N_NODES fixed walkway/grid nodes. forward: logits / T -> softmax -> average over members -> decode in a local
metric frame (weighted geometric median of the 64 most probable nodes, or the posterior mean) ->
float64 latitude, longitude. Node coordinates, T, the decoder flag and the frame constants are buffers.
"""
from collections import OrderedDict
import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models import convnext_tiny, efficientnet_v2_s

# ARCHS (one backbone per member) and N_NODES are filled in by make_submission.py
ARCHS = ['convnext_tiny', 'dinov2_vits14']
N_NODES = 1375
FEAT = {'convnext_tiny': 768, 'efficientnet_v2_s': 1280, 'dinov2_vits14': 768}
TOP_K, GM_ITERS, GM_TOL = 64, 500, 1e-3


class Block(nn.Module):
    """DINOv2 transformer block (pre-norm, LayerScale ls1/ls2; dropout and drop path 0), official parameter names."""

    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = nn.LayerNorm(dim, eps=1e-6), nn.LayerNorm(dim, eps=1e-6)
        self.attn = nn.ModuleDict({'qkv': nn.Linear(dim, 3 * dim), 'proj': nn.Linear(dim, dim)})
        self.mlp = nn.Sequential(OrderedDict(fc1=nn.Linear(dim, 4 * dim), act=nn.GELU(), fc2=nn.Linear(4 * dim, dim)))
        self.ls1, self.ls2 = (nn.ParameterDict({'gamma': nn.Parameter(torch.ones(dim))}) for _ in range(2))

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.attn['qkv'](self.norm1(x)).reshape(B, N, 3, self.heads, C // self.heads)
        q, k, v = (t.transpose(1, 2) for t in qkv.unbind(2))
        a = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, N, C)
        x = x + self.attn['proj'](a) * self.ls1['gamma']
        return x + self.mlp(self.norm2(x)) * self.ls2['gamma']


class ViTS14(nn.Module):
    """DINOv2 ViT-S/14 (official dinov2_vits14: 384-d, 12 blocks, 6 heads, no registers) for 224x224 input; also the
    training backbone. pos_embed = 16x16 + cls, interpolated once when the official weights are mapped in
    (train_lib.dinov2_hub_state). Returns concat(cls token, mean patch token) after the final norm: 768 features."""

    def __init__(self, dim=384, depth=12, heads=6):
        super().__init__()
        self.patch_embed = nn.Sequential(OrderedDict(proj=nn.Conv2d(3, dim, 14, 14)))
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, 1 + 16 * 16, dim))
        self.blocks = nn.ModuleList([Block(dim, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim, eps=1e-6)

    def forward(self, x):
        x = self.patch_embed(x).flatten(2).transpose(1, 2)
        x = torch.cat([self.cls_token.expand(len(x), -1, -1), x], 1) + self.pos_embed
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        return torch.cat([x[:, 0], x[:, 1:].mean(1)], 1)


class Member(nn.Module):
    def __init__(self, arch):
        super().__init__()
        # stochastic depth is a training-only layer; 0 makes forward identical in train and eval mode
        # (EfficientNet's BatchNorm still needs eval mode: eval_project_a.py and test_submission.py call model.eval())
        if arch == 'convnext_tiny':
            self.backbone = convnext_tiny(weights=None, stochastic_depth_prob=0.0)
            self.backbone.classifier[2] = nn.Identity()
        elif arch == 'efficientnet_v2_s':
            self.backbone = efficientnet_v2_s(weights=None, stochastic_depth_prob=0.0)
            self.backbone.classifier[1] = nn.Identity()
        else:
            self.backbone = ViTS14()
        self.head = nn.Linear(FEAT[arch], N_NODES)

    def forward(self, x):
        return self.head(self.backbone(x))


def geomedian(P, C, k=TOP_K, iters=GM_ITERS, tol=GM_TOL):
    """Weighted geometric median of the k most probable nodes (weights renormalised); a node with weight >= 1/2
    is the median itself. Otherwise Weiszfeld from the full posterior mean with the Vardi-Zhang step at support
    points; each row stops once its own step is < tol metres (at most iters), so a row's result does not depend
    on the rest of the batch. Same as method_1205/code/geo.py: geomedian (float64)."""
    w, idx = P.topk(min(k, P.shape[1]), dim=1)
    w = w / w.sum(1, keepdim=True)
    X = C[idx]
    y = (P @ C) / P.sum(1, keepdim=True)
    big = w.max(1).values >= 0.5
    act = (~big).nonzero().squeeze(1)
    for _ in range(iters):
        if act.numel() == 0:
            break
        Xa, wa, ya = X[act], w[act], y[act]
        diff = Xa - ya[:, None, :]
        d = diff.pow(2).sum(-1).sqrt()
        on = d < 1e-9
        inv = torch.where(on, torch.zeros_like(d), wa / torch.where(on, torch.ones_like(d), d))
        T = (inv[..., None] * Xa).sum(1) / inv.sum(1, keepdim=True)
        r = (inv[..., None] * diff).sum(1).pow(2).sum(1).sqrt()
        eta = (wa * on).sum(1)
        lam = torch.where(eta > 0, (eta / r.clamp_min(1e-300)).clamp(max=1.0), torch.zeros_like(eta))
        y_new = (1.0 - lam)[:, None] * T + lam[:, None] * ya
        step = (y_new - ya).abs().amax(1)
        y[act] = y_new
        act = act[step >= tol]
    b = big.nonzero().squeeze(1)
    if b.numel():
        y[b] = X[b, w[b].argmax(1)]
    return y


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        torch.set_num_threads(min(torch.get_num_threads(), 8))
        self.members = nn.ModuleList([Member(a) for a in ARCHS])
        self.register_buffer('nodes_xy', torch.zeros(N_NODES, 2, dtype=torch.float64))   # metres, x east, y north
        self.register_buffer('temperature', torch.ones((), dtype=torch.float64))
        self.register_buffer('decoder_mean', torch.zeros((), dtype=torch.float64))        # 1 = posterior mean
        self.register_buffer('frame', torch.zeros(4, dtype=torch.float64))                # lat0, lon0, m/deg lat, m/deg lon

    def forward(self, x):
        P = 0.0
        for m in self.members:
            P = P + torch.softmax(m(x).double() / self.temperature, 1)
        P = P / len(self.members)
        C = self.nodes_xy
        xy = (P @ C) / P.sum(1, keepdim=True) if self.decoder_mean > 0.5 else geomedian(P, C)
        f = self.frame
        return torch.stack([f[0] + xy[:, 1] / f[2], f[1] + xy[:, 0] / f[3]], 1)

    @torch.inference_mode()
    def predict(self, batch):
        self.eval()   # BatchNorm (EfficientNet) must use its running statistics
        if not isinstance(batch, torch.Tensor):
            batch = list(batch)
            if not batch:
                return []
            batch = torch.stack(batch)
        return self(batch.to(next(self.parameters()).device)).cpu().tolist()


def get_model():
    return Model()
