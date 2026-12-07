"""Torch pieces: training augmentations, the fixed synthetic-shift sets, networks, losses, EMA.

Images are uint8 tensors [3,H,W]. The 224 cache is the submission preprocess
(PIL Resize((224,224)) bilinear+antialias of the EXIF-transposed RGB photo, no aspect kept);
the 256 cache (same resize to 256x256) only feeds RandomResizedCrop in the strong augmentation.
"""
import math
import numpy as np
import torch
from torch import nn
import torchvision
from torchvision.transforms import v2
from torchvision.transforms import functional as TF
from torchvision.transforms import InterpolationMode
from torchvision.io import encode_jpeg, decode_jpeg
from training_dataset import IMAGE_MEAN, IMAGE_STD  # teammate constants (ImageNet)
from submission_model import ViTS14  # the DINOv2 ViT-S/14 of the submission model.py (one implementation)

_MEAN = torch.tensor(IMAGE_MEAN).view(3, 1, 1)
_STD = torch.tensor(IMAGE_STD).view(3, 1, 1)


def normalize_u8(x):
    """uint8 [...,3,H,W] -> ImageNet-normalised float (= ToTensor + Normalize of preprocess.py)."""
    return (x.float() / 255.0 - _MEAN.to(x.device)) / _STD.to(x.device)


def _quant(f):
    return (f.clamp(0, 1) * 255.0).round().to(torch.uint8)


def _jpeg(x_u8, quality):
    return decode_jpeg(encode_jpeg(x_u8, quality=int(quality)))


# ---------------------------------------------------------------- training augmentation
def light_transform():
    """Teammate's training_dataset.py augmentation, applied to the 224 cache (Resize already done)."""
    return v2.Compose([
        v2.RandomApply([v2.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.10, hue=0.02)], p=0.8),
        v2.RandomRotation(5, interpolation=InterpolationMode.BILINEAR, fill=[124, 116, 104]),
    ])


class LightAug:
    def __init__(self):
        self.t = light_transform()

    def __call__(self, x):  # uint8 [3,224,224]
        return normalize_u8(self.t(x))


def _u(a, b):
    return a + (b - a) * torch.rand(()).item()


class StrongAug:
    """Light augmentation plus crop / lighting / weather / sensor corruptions (training only).
    Probabilities not fixed by the plan (lighting 0.5, colour temperature 0.5) are listed in README."""

    def __init__(self):
        self.crop = v2.RandomResizedCrop(224, scale=(0.6, 1.0), ratio=(0.85, 1.18), antialias=True)
        self.light = light_transform()
        self.erase = v2.RandomErasing(p=0.25, scale=(0.02, 0.15), value=0)

    def __call__(self, x):  # uint8 [3,256,256]
        f = self.light(self.crop(x)).float() / 255.0
        if torch.rand(()) < 0.15:                      # fog: blend with light grey
            a, g = _u(0.2, 0.5), _u(0.7, 0.9)
            f = (1 - a) * f + a * g
        dark = False
        if torch.rand(()) < 0.5:                       # lighting: brightness 0.3-1.2x, gamma 0.7-1.8
            b, gm = _u(0.3, 1.2), _u(0.7, 1.8)
            f = (f * b).clamp(0, 1) ** gm
            dark = b < 0.7
        if torch.rand(()) < 0.5:                       # colour temperature
            t = _u(-0.15, 0.15)
            f = f * torch.tensor([1 + t, 1.0, 1 - t]).view(3, 1, 1)
        if torch.rand(()) < 0.2:                       # gaussian blur
            s = _u(0.5, 2.0)
            f = TF.gaussian_blur(f, kernel_size=2 * math.ceil(3 * s) + 1, sigma=s)
        if dark:                                       # low-light gaussian noise
            f = f + torch.randn_like(f) * _u(0.01, 0.05)
        x = _quant(f)
        if torch.rand(()) < 0.3:                       # JPEG quality 30-95
            x = _jpeg(x, torch.randint(30, 96, ()).item())
        if torch.rand(()) < 0.05:
            x = TF.rgb_to_grayscale(x, num_output_channels=3)
        return self.erase(normalize_u8(x))


class AugDataset(torch.utils.data.Dataset):
    def __init__(self, imgs_u8, aug):
        self.imgs, self.aug = imgs_u8, aug

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, i):
        return self.aug(self.imgs[i]), i


def worker_init(_):
    torch.set_num_threads(1)


# ---------------------------------------------------------------- fixed synthetic shifts (evaluation only)
SHIFTS = ['night', 'dusk', 'fog', 'blur_jpeg', 'overcast']
_WARM_NIGHT = torch.tensor([1.10, 1.00, 0.85]).view(3, 1, 1)
_WARM_DUSK = torch.tensor([1.08, 1.00, 0.90]).view(3, 1, 1)
SHIFT_SEED = 1205


def make_shift(name, X_u8):
    """Deterministic shifted copy of a uint8 [N,3,224,224] set; applied at the model input size."""
    g = torch.Generator().manual_seed(SHIFT_SEED + SHIFTS.index(name))
    out = []
    for x in X_u8:
        f = x.float() / 255.0
        if name == 'night':      # brightness x0.35, gamma 1.6, warm, noise sigma 0.04, light blur
            f = (f * 0.35).clamp(0, 1) ** 1.6 * _WARM_NIGHT
            f = f + torch.randn(f.shape, generator=g) * 0.04
            f = TF.gaussian_blur(f.clamp(0, 1), kernel_size=5, sigma=0.8)
        elif name == 'dusk':     # brightness x0.6, gamma 1.3, warm
            f = (f * 0.6).clamp(0, 1) ** 1.3 * _WARM_DUSK
        elif name == 'fog':      # 0.6 x + 0.4 light grey, contrast x0.8
            f = TF.adjust_contrast(0.6 * f + 0.4 * 0.8, 0.8)
        elif name == 'blur_jpeg':  # gaussian sigma 1.5, then JPEG quality 25
            out.append(_jpeg(_quant(TF.gaussian_blur(f, kernel_size=11, sigma=1.5)), 25))
            continue
        elif name == 'overcast':  # saturation x0.5, contrast x0.75, brightness x0.85
            f = TF.adjust_brightness(TF.adjust_contrast(TF.adjust_saturation(f, 0.5), 0.75), 0.85)
        out.append(_quant(f))
    return torch.stack(out)


# ---------------------------------------------------------------- networks
class Net(nn.Module):
    """Pretrained backbone (torchvision IMAGENET1K_V1 or DINOv2 hub weights; random if not pretrained) + Linear head."""

    def __init__(self, arch, out_dim, pretrained=True):
        super().__init__()
        w = 'IMAGENET1K_V1' if pretrained else None
        if arch == 'resnet18':
            m = torchvision.models.resnet18(weights=w)
            feat = m.fc.in_features
            m.fc = nn.Identity()
        elif arch == 'convnext_tiny':
            m = torchvision.models.convnext_tiny(weights=w)
            feat = m.classifier[2].in_features
            m.classifier[2] = nn.Identity()   # keeps the pretrained final LayerNorm2d + Flatten
        elif arch == 'efficientnet_v2_s':
            m = torchvision.models.efficientnet_v2_s(weights=w)
            feat = m.classifier[1].in_features   # 1280
            m.classifier[1] = nn.Identity()      # drops the ImageNet Linear, keeps its dropout
        elif arch == 'dinov2_vits14':
            m, feat = ViTS14(), 768              # concat(cls token, mean patch token) after the final norm
            if pretrained:
                m.load_state_dict(dinov2_hub_state(load_dinov2_hub()))
        else:
            raise ValueError(arch)
        self.arch, self.backbone, self.head = arch, m, nn.Linear(feat, out_dim)

    def forward(self, x):
        return self.head(self.backbone(x))


def load_dinov2_hub():
    """Official DINOv2 ViT-S/14 (VM only: fetches the facebookresearch/dinov2 code and dinov2_vits14_pretrain.pth)."""
    return torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14', trust_repo=True, skip_validation=True)


def dinov2_hub_state(hub):
    """Official weights as a ViTS14 state dict (same names; mask_token dropped). pos_embed: the official model's own
    interpolate_pos_encoding to 224 px (16x16 + cls), done once: what its forward adds to a 224x224 input."""
    sd = {k: v for k, v in hub.state_dict().items() if k not in ('pos_embed', 'mask_token')}
    with torch.no_grad():
        sd['pos_embed'] = hub.interpolate_pos_encoding(torch.zeros(1, 1 + 16 * 16, 384), 224, 224)
    return sd


def param_groups(net):
    """Layer-wise LR. ResNet-18 = teammate full recipe; ConvNeXt-T: stages 0-2 (incl. stem and their
    downsamplers) 2e-5, stage 3 (+ its downsampler and the pretrained final norm) 1e-4, head 1e-3.
    EfficientNet-V2-S (same code): features[0..5] 2e-5, features[6..7] (last stage, 1x1 conv to 1280) 1e-4, head 1e-3.
    DINOv2 ViT-S/14: patch_embed, cls_token, pos_embed, blocks 0-8 2e-5; blocks 9-11, final norm 1e-4; head 1e-3."""
    b = net.backbone
    if net.arch == 'resnet18':
        early = [p for n, p in b.named_parameters() if not n.startswith('layer4.')]
        mid = list(b.layer4.parameters())
        wd = 0.01
    elif net.arch == 'dinov2_vits14':
        early = [*b.patch_embed.parameters(), b.cls_token, b.pos_embed, *b.blocks[:9].parameters()]
        mid = [*b.blocks[9:].parameters(), *b.norm.parameters()]
        wd = 0.05
    else:
        early = [p for i in range(6) for p in b.features[i].parameters()]
        mid = [p for i in (6, 7) for p in b.features[i].parameters()] + list(b.classifier.parameters())
        wd = 0.05
    groups = [{'params': early, 'lr': 2e-5}, {'params': mid, 'lr': 1e-4},
              {'params': list(net.head.parameters()), 'lr': 1e-3}]
    return groups, wd


@torch.no_grad()
def ema_update(ema, net, decay):
    for pe, p in zip(ema.parameters(), net.parameters()):
        pe.mul_(decay).add_(p.detach(), alpha=1.0 - decay)
    for be, b in zip(ema.buffers(), net.buffers()):
        be.copy_(b)


# ---------------------------------------------------------------- losses
def make_loss(head, idx_targets, nodes=None, node_dist=None, scale=None, sigma=12.0):
    """head: reg_tm (teammate: SmoothL1 beta .5 on per-axis std-normalised lat/lon),
    reg_m (Euclidean distance in local metres, isotropic, divided by `scale`),
    post_ce (soft labels q ~ exp(-d^2 / 2 sigma^2), sigma 12 m), post_es (energy score in metres / `scale`).
    idx_targets: [n,2] float32 GPU tensor (normalised lat/lon, normalised xy, or xy metres)."""
    if head == 'reg_tm':
        sl1 = nn.SmoothL1Loss(beta=0.5)
        return lambda out, idx: sl1(out, idx_targets[idx])
    if head == 'reg_m':
        return lambda out, idx: torch.sqrt(((out - idx_targets[idx]) ** 2).sum(1) + 1e-12).mean()

    def dist_to_nodes(idx):
        return torch.cdist(idx_targets[idx], nodes, compute_mode='donot_use_mm_for_euclid_dist')  # [B,N] m

    if head == 'post_ce':
        def ce(out, idx):
            q = torch.softmax(-dist_to_nodes(idx) ** 2 / (2 * sigma ** 2), 1)
            return -(q * torch.log_softmax(out, 1)).sum(1).mean()
        return ce
    if head == 'post_es':
        def es(out, idx):
            p = torch.softmax(out, 1)
            return ((p * dist_to_nodes(idx)).sum(1) - 0.5 * ((p @ node_dist) * p).sum(1)).mean() / scale
        return es
    raise ValueError(head)


# ---------------------------------------------------------------- inference helpers
@torch.no_grad()
def forward_all(net, X_u8, device, bs=128, features=False):
    """Returns float64 numpy outputs (2-d regression outputs or logits); optionally backbone features."""
    net.eval()
    outs, feats = [], []
    for i in range(0, len(X_u8), bs):
        x = normalize_u8(X_u8[i:i + bs].to(device, non_blocking=True))
        f = net.backbone(x)
        outs.append(net.head(f).double().cpu())
        if features:
            feats.append(f.float().cpu())
    o = torch.cat(outs)
    return (o, torch.cat(feats)) if features else o
