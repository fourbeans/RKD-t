"""Evaluate the trained best LIF checkpoint on the available CIFAR-10-C suite."""
import argparse
import csv
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms

from train import DATA, ENTROPY_NAMES, NORMALIZE, SOURCE, entropy_rows, functional

STANDARD = (
    'gaussian_noise', 'shot_noise', 'impulse_noise', 'defocus_blur', 'glass_blur',
    'motion_blur', 'zoom_blur', 'snow', 'frost', 'fog', 'brightness', 'contrast',
    'elastic_transform', 'pixelate', 'jpeg_compression',
)
EXTRA = ('speckle_noise', 'gaussian_blur', 'spatter', 'saturate')
STEP_ACCURACIES = [f'accuracy_t{step}' for step in range(1, 5)]
DIAGNOSTICS = ['mean_logit_std', 'mean_top2_gap', 'mean_top1_confidence']
MEASURES = ['accuracy', *STEP_ACCURACIES, *ENTROPY_NAMES, *DIAGNOSTICS]


class Corruption(Dataset):
    def __init__(self, kind, transform):
        root = DATA.parent / 'CIFAR_10_C'
        self.images = np.load(root / f'{kind}.npy', mmap_mode='r')
        self.labels = np.load(root / f'{kind}_labels.npy', mmap_mode='r')
        if len(self.images) != 50000 or len(self.labels) != 50000:
            raise ValueError(f'Expected 5 x 10,000 images and labels for {kind}.')
        self.transform = transform

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return self.transform(self.images[index].copy()), int(self.labels[index])


@torch.no_grad()
def evaluate(model, loader, device):
    totals = torch.zeros(1 + len(MEASURES), dtype=torch.float64, device=device)
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        with torch.autocast('cuda', dtype=torch.float16):
            logits, _ = model(images)
        functional.reset_net(model)
        logits = logits.float()
        averaged = logits.mean(0)
        top_two = averaged.topk(2, dim=-1).values
        diagnostics = [
            averaged.std(dim=-1, unbiased=False).sum(),
            (top_two[:, 0] - top_two[:, 1]).sum(),
            averaged.softmax(-1).amax(dim=-1).sum(),
        ]
        totals[0] += labels.numel()
        totals[1] += (averaged.argmax(-1) == labels).sum()
        totals[2:6] += (logits.argmax(-1) == labels).sum(-1)
        totals[6:12] += entropy_rows(logits)
        totals[12:] += torch.stack(diagnostics)
    dist.all_reduce(totals)
    n = int(totals[0].item())
    if n != 10000 or not torch.isfinite(totals).all().item():
        raise RuntimeError(f'Expected 10,000 valid predictions, got {n}.')
    return dict(n=n, **dict(zip(MEASURES, (totals[1:] / n).tolist())))


def save_rows(path, rows):
    temporary = path.with_suffix('.tmp')
    with temporary.open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--batch', type=int, default=304)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    local_rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local_rank)
    device = torch.device('cuda', local_rank)
    dist.init_process_group('nccl')
    rank, size = dist.get_rank(), dist.get_world_size()

    output = args.checkpoint.with_name('cifar10c_eval.csv')
    if output.exists():
        raise FileExistsError(output)
    transform = transforms.Compose([transforms.ToTensor(), NORMALIZE])
    clean = datasets.CIFAR10(DATA, train=False, transform=transform, download=False)
    sys.path.insert(0, str(SOURCE))
    from models.ResNet19_snn1 import resnet19_lif

    model = resnet19_lif(num_classes=10, T=4)
    # Load only the known training checkpoint from this run directory.
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    model.load_state_dict(checkpoint['net'], strict=True)
    model.eval().to(device)
    rows = []
    for kind in ('clean', *STANDARD, *EXTRA):
        dataset = clean if kind == 'clean' else Corruption(kind, transform)
        group = 'clean' if kind == 'clean' else ('standard' if kind in STANDARD else 'extra')
        for severity in ([0] if kind == 'clean' else range(1, 6)):
            start = max(0, severity - 1) * 10000
            subset = Subset(dataset, range(start + rank, start + 10000, size))
            loader = DataLoader(subset, args.batch, num_workers=2, pin_memory=True)
            result = evaluate(model, loader, device)
            rows.append(dict(kind=kind, severity=severity, group=group, **result))
        if rank == 0:
            print(f'{kind} rows={len(rows)} accuracy={rows[-1]["accuracy"]:.4f}', flush=True)
    if rank == 0:
        save_rows(output, rows)
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
