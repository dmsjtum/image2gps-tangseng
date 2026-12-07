"""Local smoke test (TASK_backbone_1205.md, stage 1; CPU, random weights, nothing downloaded). effv2s, dinov2s:
Net(pretrained=False) + param_groups (each parameter once); forward, backward, AdamW step, EMA update, eval forward on
a few images; the submission model.py strict-loads the Net weights and saves them, a fresh one strict-loads the file,
features and logits must equal the Net's. --dinov2-src (local copy of the official dinov2 code): dry run of
dinov2_gate.feature_diffs on the official vit_small that hub dinov2_vits14 builds (random, perturbed weights).
usage: python smoke_backbone.py --tm <dir of teammate training_dataset.py> --images results/smoke/preview_shifts.jpg"""
import argparse, copy, sys, tempfile
from pathlib import Path
import torch
from torchvision.io import read_image
from torchvision.transforms import functional as TF

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tm', type=Path, required=True)
    ap.add_argument('--images', type=Path, required=True, help='a grid of 224 px tiles')
    ap.add_argument('--dinov2-src', type=Path)
    A = ap.parse_args()
    sys.path.append(str(A.tm))
    import train_lib as tl
    from run_round2 import GROUPS
    from make_submission import model_module
    torch.manual_seed(0)
    grid = read_image(str(A.images))
    X224 = torch.stack([grid[:, r * 224:(r + 1) * 224, c * 224:(c + 1) * 224] for r in range(2) for c in range(3)])
    X, aug = tl.normalize_u8(X224), tl.StrongAug()
    xb = torch.stack([aug(x) for x in TF.resize(X224, [256, 256], antialias=True)])
    nodes = torch.randn(1172, 2) * 60
    loss_fn = tl.make_loss('post_es', torch.randn(len(xb), 2) * 60, nodes, torch.cdist(nodes, nodes), 50.0)
    for g in ('effv2s', 'dinov2s'):
        arch = GROUPS[g][0]
        net = tl.Net(arch, len(nodes), pretrained=False)
        groups, wd = tl.param_groups(net)
        assert sorted(id(p) for gr in groups for p in gr['params']) == sorted(id(p) for p in net.parameters())
        opt, ema = torch.optim.AdamW(groups, weight_decay=wd), copy.deepcopy(net).eval()
        loss = loss_fn(net.train()(xb), torch.arange(len(xb)))
        loss.backward()
        no_grad = [n for n, p in net.named_parameters() if p.grad is None or not p.grad.abs().sum() > 0]
        opt.step()
        tl.ema_update(ema, net, 0.99)
        logits = tl.forward_all(net, X224, 'cpu')
        with tempfile.TemporaryDirectory() as d:
            mdl = model_module(arch, 1, len(nodes), Path(d) / 'model.py')
            sub = mdl.get_model()
            bufs = {k: v for k, v in sub.state_dict().items() if not k.startswith('members.')}
            sub.load_state_dict({**bufs, **{f'members.0.{k}': v for k, v in net.state_dict().items()}}, strict=True)
            torch.save(sub.state_dict(), Path(d) / 'model.pt')
            sub2 = mdl.get_model()
            sub2.load_state_dict(torch.load(Path(d) / 'model.pt', map_location='cpu'), strict=True)
        with torch.no_grad():
            d_feat = (sub2.eval().members[0].backbone(X) - net.backbone(X)).abs().max().item()
            d_logit = (sub2.members[0](X).double() - logits).abs().max().item()
        print(f'{g} ({arch}): groups {[len(gr["params"]) for gr in groups]} x lr {[gr["lr"] for gr in groups]}, '
              f'wd {wd}, {net.head.in_features} features; loss {loss.item():.4f}, params without gradient {no_grad}; '
              f'submission strict save/load OK, max |feature diff| {d_feat:.1e}, max |logit diff| {d_logit:.1e}')
    if A.dinov2_src:   # gate dry run on the official architecture (random weights, no download)
        import dinov2_gate
        sys.path.insert(0, str(A.dinov2_src))
        from dinov2.models.vision_transformer import vit_small
        off = vit_small(patch_size=14, img_size=518, init_values=1.0, block_chunks=0)   # what hub dinov2_vits14 builds
        with torch.no_grad():
            for p in off.parameters():
                p.add_(torch.randn_like(p) * 0.02)
        print('gate dry run: max |ours - official| %.1e, max |submission - official| %.1e, max |official feature| %.2f'
              % dinov2_gate.feature_diffs(off, X), flush=True)


if __name__ == '__main__':
    main()
