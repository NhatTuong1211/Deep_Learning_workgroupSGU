"""Kiểm tra cục bộ trên một mẫu validation, không cập nhật trọng số."""
from pathlib import Path
import sys
root = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(root), str(root / 'shared')]
import torch
from dataset import OxfordPetSegmentationDataset
from preprocessing import load_split_config
from metrics import CombinedCEDiceLoss
from unet_no_skip import build_e2, UNetResNet34

if __name__ == '__main__':
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    splits = root / 'data/splits'
    cfg = load_split_config(splits / 'split_config.json')
    cfg['raw_dir'] = str(root / 'data' / 'raw')
    val = OxfordPetSegmentationDataset(splits / 'val.csv', cfg, is_train=False)
    i = val.stems.index('Egyptian_Mau_14')
    x, y = val[i]
    x, y = x[None].to(device), y[None].to(device)
    print(device, val.stems[i], x.shape, y.shape)
    path = root / 'experiments/E1_UNet_Pretrained/run1_seed42/best_model.pth'
    e1 = UNetResNet34(pretrained=False, use_skip=True)
    e1.load_state_dict(torch.load(path, map_location='cpu', weights_only=True)['model_state_dict'])
    with torch.no_grad():
        z = e1.eval().to(device)(x)
        assert z.shape == (1, 2, 256, 256) and torch.isfinite(z).all()
        print('E1 OK', z.shape, sum(p.numel() for p in e1.parameters()))
    del e1, z
    e2 = build_e2(pretrained=False).to(device)
    assert all(not getattr(e2, f'up{i}').use_skip for i in range(1, 5))
    z = e2(x)
    assert z.shape == (1, 2, 256, 256)
    loss = CombinedCEDiceLoss()(z, y)
    loss.backward()
    assert torch.isfinite(loss) and all(p.grad is not None for p in e2.parameters() if p.requires_grad)
    print('E2 forward/backward OK', z.shape, sum(p.numel() for p in e2.parameters()), loss.item())
