"""Teacher-correct-only temporal KD with adaptive temperature."""
import argparse
import csv
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Dataset, DistributedSampler, Subset, default_collate
from torch.utils.tensorboard import SummaryWriter
from torchvision import datasets, transforms
from spikingjelly.clock_driven import functional

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent
DATA = Path(os.environ.get('CIFAR10_ROOT', 'data/cifar10'))
TEACHER = Path(os.environ.get('RKD_TEACHER', 'weights/checkpoint_max.pth'))
NORMALIZE = transforms.Normalize((.4914, .4822, .4465), (.2023, .1994, .2010))
STEP_ENTROPY = [f'entropy_t{t}' for t in range(1, 5)]
ENTROPY_NAMES = STEP_ENTROPY + ['entropy_step_mean', 'entropy_mean_logits']
CORRUPTIONS = ('pixelate', 'gaussian_noise', 'shot_noise')


def guided_loss(student, teacher, labels, kl_mode="temporal"):
    """Average per-image losses across the batch and KL across four steps."""
    teacher_prob = teacher.detach().float().softmax(-1)
    correct = teacher.argmax(-1).eq(labels)
    true_probability = teacher_prob.gather(1, labels[:, None]).squeeze(1)
    high_temperature = correct & (true_probability <= .5)
    temperature = torch.where(high_temperature, 8., 4.)
    if kl_mode == "mean":
        student = student.float().mean(0, keepdim=True)
    log_student = F.log_softmax(student.float() / temperature[None, :, None], dim=-1)
    soft_teacher = F.softmax(teacher.detach().float() / temperature[:, None], dim=-1)
    kl = F.kl_div(log_student, soft_teacher[None].expand_as(log_student), reduction='none')
    kd_per_image = kl.sum(-1).mean(0) * temperature.square()
    ce_per_image = F.cross_entropy(student.float().mean(0), labels, reduction='none')
    ce_weight = torch.where(correct, .5, 1.)
    kd_weight = correct.float() * .5
    ce = (ce_per_image * ce_weight).mean()
    kd = (kd_per_image * kd_weight).mean()
    fractions = torch.stack((correct.float().mean(), high_temperature.float().mean()))
    return ce + kd, ce, kd, fractions


def entropy_rows(logits):
    """Sum per-image entropies for the four steps, their mean, and mean logits."""
    with torch.no_grad():
        logits = logits.detach().float()
        all_logits = torch.cat((logits, logits.mean(0, keepdim=True)))
        log_prob = F.log_softmax(all_logits, dim=-1)
        sums = -(log_prob.exp() * log_prob).sum((-1, -2)) / math.log(logits.size(-1))
        return torch.cat((sums[:4], sums[:4].mean().reshape(1), sums[4:]))




class MixBatch:
    def __call__(self, batch):
        images, labels = default_collate(batch)
        targets = F.one_hot(labels, num_classes=10).float()
        mixed = images.roll(1, 0)
        use_cutmix = bool(torch.randint(2, ()).item())
        alpha = 1. if use_cutmix else .2
        weight = torch.distributions.Beta(alpha, alpha).sample().item()
        if use_cutmix:
            height, width = images.shape[-2:]
            y = torch.randint(height, ()).item()
            x = torch.randint(width, ()).item()
            r = math.sqrt(1. - weight) / 2
            dy, dx = int(r * height), int(r * width)
            y1, y2 = max(0, y - dy), min(height, y + dy)
            x1, x2 = max(0, x - dx), min(width, x + dx)
            images[..., y1:y2, x1:x2] = mixed[..., y1:y2, x1:x2]
            weight = 1. - ((y2 - y1) * (x2 - x1)) / (height * width)
        else:
            images.lerp_(mixed, 1. - weight)
        return images, targets.lerp(targets.roll(1, 0), 1. - weight)



class SeverityFive(Dataset):
    def __init__(self, kind):
        root = DATA.parent / 'CIFAR_10_C'
        self.images = np.load(root / f'{kind}.npy', mmap_mode='r')[40000:50000]
        self.labels = np.load(root / f'{kind}_labels.npy', mmap_mode='r')[40000:50000]
        if len(self.images) != 10000 or len(self.labels) != 10000:
            raise ValueError(f'Expected 10,000 images and labels for {kind} severity 5.')
        self.transform = transforms.Compose([transforms.ToTensor(), NORMALIZE])

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return self.transform(self.images[index].copy()), int(self.labels[index])


def loaders(args, rank, size):
    train_transform = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.TrivialAugmentWide(interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.ToTensor(), NORMALIZE, transforms.RandomErasing(p=.1),
    ])
    test_transform = transforms.Compose([transforms.ToTensor(), NORMALIZE])
    train = datasets.CIFAR10(DATA, train=True, transform=train_transform, download=False)
    test = datasets.CIFAR10(DATA, train=False, transform=test_transform, download=False)
    sampler = DistributedSampler(train, num_replicas=size, rank=rank, seed=args.seed, drop_last=True)
    options = dict(num_workers=0 if args.probe else args.workers, pin_memory=True)
    if options['num_workers']:
        options['persistent_workers'] = True
    return (
        DataLoader(train, args.batch, sampler=sampler, drop_last=True, collate_fn=MixBatch(), **options),
        DataLoader(Subset(test, range(rank, len(test), size)), args.batch, **options),
        sampler,
    )


def build_models(device, backend):
    sys.path.insert(0, str(SOURCE))
    from models.ResNet19_ann import resnet19_ann
    from models.ResNet19_snn1 import resnet19_lif

    student = resnet19_lif(num_classes=10, T=4)
    for converter in (student.transform1, student.transform2, student.transform3):
        converter.requires_grad_(False)
    for layer in student.modules():
        if hasattr(layer, 'backend'):
            layer.backend = backend
    teacher = resnet19_ann(num_classes=10)
    # The known RKD teacher checkpoint includes float training metadata.
    checkpoint = torch.load(TEACHER, map_location='cpu', weights_only=False)
    teacher.load_state_dict(checkpoint['net'], strict=True)
    teacher.eval().requires_grad_(False)
    return student.to(device), teacher.to(device)


@torch.no_grad()
def validate(model, loader, device):
    model.eval()
    # Evaluate the exact test split, including uneven final batches, without DDP forward collectives.
    for buffer in model.buffers():
        dist.broadcast(buffer, src=0)
    totals = torch.zeros(2 + len(ENTROPY_NAMES), device=device, dtype=torch.float64)
    for images, labels in loader:
        images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
        with torch.autocast('cuda', dtype=torch.float16):
            logits, _ = model(images)
        functional.reset_net(model)
        totals[0] += (logits.float().mean(0).argmax(-1) == labels).sum()
        totals[1] += labels.numel()
        totals[2:] += entropy_rows(logits)
    dist.all_reduce(totals)
    return (totals[0] / totals[1]).item(), (totals[2:] / totals[1]).tolist()


def save_checkpoint(path, payload):
    temporary = path.with_suffix('.tmp')
    torch.save(payload, temporary)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--kl-mode', choices=('temporal', 'mean'), default='temporal')
    parser.set_defaults(mode='adaptive')
    parser.add_argument('--batch', type=int, required=True, help='images per GPU')
    parser.add_argument('--epochs', type=int, default=1024)
    parser.add_argument('--workers', type=int, default=2, help='workers per GPU')
    parser.add_argument('--seed', type=int, default=100)
    parser.add_argument('--backend', choices=('cupy', 'torch'), default='cupy')
    parser.add_argument('--probe', action='store_true')
    parser.add_argument('--resume', action='store_true', help='continue from checkpoint_latest.pth in --out')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.probe and args.resume:
        parser.error('A memory probe cannot resume a training run.')

    rank = int(os.environ['RANK'])
    local_rank = int(os.environ['LOCAL_RANK'])
    torch.set_num_threads(1)
    torch.cuda.set_device(local_rank)
    device = torch.device('cuda', local_rank)
    dist.init_process_group('nccl')
    size = dist.get_world_size()
    if size != 2:
        raise ValueError(f'Use exactly two GPUs per run, got {size}.')
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    free_before, capacity = torch.cuda.mem_get_info()
    model, teacher = build_models(device, args.backend)
    ddp = DistributedDataParallel(model, device_ids=[local_rank], gradient_as_bucket_view=True)
    trainable = [parameter for parameter in ddp.parameters() if parameter.requires_grad]
    optimizer = torch.optim.SGD(trainable, lr=.1, momentum=.9, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
    scaler = torch.cuda.amp.GradScaler()
    first_epoch, best = 0, -1.
    if args.resume:
        original = json.loads((args.out / 'config.json').read_text())
        for name in ('batch', 'mode', 'backend', 'kl_mode', 'epochs', 'seed', 'workers'):
            if original[name] != getattr(args, name):
                raise ValueError(f'Resume setting {name} differs from the original run.')
        checkpoint = torch.load(args.out / 'checkpoint_latest.pth', map_location='cpu', weights_only=False)
        model.load_state_dict(checkpoint['net'], strict=True)
        optimizer.load_state_dict(checkpoint['optimizer'])
        scheduler.load_state_dict(checkpoint['scheduler'])
        scaler.load_state_dict(checkpoint['scaler'])
        first_epoch, best = checkpoint['epoch'], checkpoint['best_acc']
        del checkpoint
        if rank == 0:
            print(f'Resuming after epoch {first_epoch}; next LR={scheduler.get_last_lr()[0]:.8f}; best accuracy={best:.4f}', flush=True)
    # The original checkpoints do not store augmentation-worker RNG states.
    random.seed(args.seed + rank + first_epoch * size)
    np.random.seed(args.seed + rank + first_epoch * size)
    torch.manual_seed(args.seed + rank + first_epoch * size)
    train, test, sampler = loaders(args, rank, size)
    if not len(train):
        raise ValueError('Batch exceeds the number of images on a rank.')

    args.out.mkdir(parents=True, exist_ok=True)
    if rank == 0 and not args.resume:
        config = dict(vars(args), global_batch=args.batch * size, lr=.1, amp=True, time_steps=4,
                      base_temperature=4., high_temperature=8., confidence_threshold=.5,
                      mixup=True, cutmix=True, label_rule='argmax_of_mixed_targets_as_previous_training',
                      feature_kd_weight=0.,
                      loss_normalization='mean_over_full_batch',
                      ce_rule='wrong:1; correct:0.5',
                      kd_rule='wrong:0; correct:0.5',
                      teacher=str(TEACHER), gpu_ids=os.environ.get('CUDA_VISIBLE_DEVICES'))
        (args.out / 'config.json').write_text(json.dumps(config, default=str, indent=2) + '\n')
    ent_fields = [f'{split}_{metric}' for split in ('train', 'test') for metric in ENTROPY_NAMES]
    fields = ['epoch', 'lr', 'seconds', 'loss_total', 'loss_ce', 'loss_kd', 'test_accuracy'] + ent_fields + ['teacher_correct_fraction', 'temperature8_fraction']
    if rank == 0 and not args.probe:
        metrics = args.out / 'metrics.csv'
        if args.resume:
            with metrics.open() as file:
                records = list(csv.DictReader(file))
            if len(records) != first_epoch or (records and int(records[-1]['epoch']) != first_epoch):
                raise ValueError(f'Metrics and checkpoint disagree at epoch {first_epoch}: {metrics}')
        else:
            with metrics.open('x', newline='') as file:
                csv.DictWriter(file, fieldnames=fields).writeheader()
        writer = SummaryWriter(str(args.out / 'tensorboard'),
                               purge_step=first_epoch + 1 if args.resume else None)

    for epoch in range(first_epoch, 1 if args.probe else args.epochs):
        start = time.monotonic()
        sampler.set_epoch(epoch)
        ddp.train()
        # The ResNet root flag gates feature-converter calls. Its children,
        # including all classifier BatchNorm layers, stay in training mode.
        model.training = False
        lr = optimizer.param_groups[0]['lr']
        totals = torch.zeros(6 + len(ENTROPY_NAMES), device=device, dtype=torch.float64)
        for step, (images, targets) in enumerate(train, 1):
            images, targets = images.to(device, non_blocking=True), targets.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            # Some repository models reshape the input in place in forward.
            with torch.autocast('cuda', dtype=torch.float16):
                with torch.no_grad():
                    teacher_logits, _ = teacher(images.clone())
                logits, _ = ddp(images)
                loss, ce, kd, fractions = guided_loss(logits, teacher_logits, targets.argmax(-1), args.kl_mode)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            functional.reset_net(model)
            count = targets.size(0)
            totals[:3] += torch.stack((loss, ce, kd)).detach() * count
            totals[3] += count
            totals[4:10] += entropy_rows(logits)
            totals[10:] += fractions.detach() * count
            if step == 1 or step % 50 == 0:
                finite = torch.isfinite(loss.detach()).int()
                dist.all_reduce(finite, op=dist.ReduceOp.MIN)
                if not finite.item():
                    raise RuntimeError(f'Non-finite loss at step {step}.')
                if rank == 0:
                    print(f'{args.mode} seed={args.seed} epoch={epoch + 1} step={step}/{len(train)} loss={loss.item():.4f}', flush=True)
            if args.probe and step == 4:
                break
        if args.probe:
            torch.cuda.synchronize()
            free_after, _ = torch.cuda.mem_get_info()
            values = torch.tensor([free_before, capacity, free_after, torch.cuda.max_memory_reserved()], device=device, dtype=torch.int64)
            gathered = [torch.empty_like(values) for _ in range(size)]
            dist.all_gather(gathered, values)
            if rank == 0:
                fields = ['free_before', 'capacity', 'free_after', 'peak_reserved']
                (args.out / 'probe.json').write_text(json.dumps([dict(zip(fields, entry.tolist())) for entry in gathered]))
            break

        if epoch == 0:
            torch.cuda.synchronize()
            available, total_memory = torch.cuda.mem_get_info()
            memory = torch.tensor([available, total_memory, torch.cuda.max_memory_reserved()], device=device, dtype=torch.int64)
            memory_by_rank = [torch.empty_like(memory) for _ in range(size)]
            dist.all_gather(memory_by_rank, memory)
            if rank == 0:
                entries = [dict(local_rank=i, free_bytes=int(values[0]), capacity_bytes=int(values[1]), peak_reserved_bytes=int(values[2]))
                           for i, values in enumerate(memory_by_rank)]
                (args.out / 'first_epoch_memory.json').write_text(json.dumps(entries, indent=2) + '\n')
        dist.all_reduce(totals)
        train_losses = (totals[:3] / totals[3]).tolist()
        train_entropies = (totals[4:10] / totals[3]).tolist()
        group_fractions = (totals[10:] / totals[3]).tolist()
        accuracy, test_entropies = validate(model, test, device)
        scheduler.step()
        if rank == 0:
            row = dict(zip(fields, [epoch + 1, lr, time.monotonic() - start, *train_losses, accuracy, *train_entropies, *test_entropies, *group_fractions]))
            with (args.out / 'metrics.csv').open('a', newline='') as file:
                csv.DictWriter(file, fieldnames=fields).writerow(row)
            for name in fields[2:]:
                writer.add_scalar(name, row[name], epoch + 1)
            writer.flush()
            print(json.dumps(row), flush=True)
            payload = dict(net=model.state_dict(), optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                           scaler=scaler.state_dict(), epoch=epoch + 1, best_acc=max(best, accuracy))
            if accuracy > best:
                best = accuracy
                save_checkpoint(args.out / 'checkpoint_best.pth', payload)
            save_checkpoint(args.out / 'checkpoint_latest.pth', payload)
    if not args.probe:
        if rank == 0:
            writer.close()
        dist.barrier()
        checkpoint = torch.load(args.out / 'checkpoint_best.pth', map_location='cpu', weights_only=False)
        model.load_state_dict(checkpoint['net'], strict=True)
        rows = []
        accuracy, entropies = validate(model, test, device)
        rows.append(dict(kind='clean', severity=0, accuracy=accuracy, **dict(zip(ENTROPY_NAMES, entropies))))
        for kind in CORRUPTIONS:
            dataset = SeverityFive(kind)
            loader = DataLoader(Subset(dataset, range(rank, len(dataset), size)), args.batch,
                                num_workers=args.workers, pin_memory=True)
            accuracy, entropies = validate(model, loader, device)
            rows.append(dict(kind=kind, severity=5, accuracy=accuracy, **dict(zip(ENTROPY_NAMES, entropies))))
        if rank == 0:
            with (args.out / 'best_checkpoint_eval.csv').open('x', newline='') as file:
                writer = csv.DictWriter(file, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
