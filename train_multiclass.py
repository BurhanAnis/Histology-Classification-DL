import argparse
import os
import json
import pickle
import re
import logging
from datetime import datetime
from collections import defaultdict

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tqdm import tqdm

import openslide
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (confusion_matrix, ConfusionMatrixDisplay,
                             classification_report, roc_curve, auc,
                             precision_recall_curve, average_precision_score)
from sklearn.preprocessing import label_binarize

CLASS_NAMES = ['negative', 'itc', 'micro', 'macro']
CLASS_TO_IDX = {name: i for i, name in enumerate(CLASS_NAMES)}
NUM_CLASSES = len(CLASS_NAMES)


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def set_seed(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device():
    if torch.cuda.is_available():
        return torch.device('cuda')
    if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def setup_run_dir(base='runs_multiclass'):
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    run_dir = os.path.join(base, timestamp)
    for sub in ['plots', 'checkpoints']:
        os.makedirs(os.path.join(run_dir, sub), exist_ok=True)
    return run_dir


def setup_logger(run_dir):
    logger = logging.getLogger('train_mc')
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fh = logging.FileHandler(os.path.join(run_dir, 'run.log'))
    ch = logging.StreamHandler()
    fmt = logging.Formatter('%(asctime)s %(levelname)s %(message)s')
    fh.setFormatter(fmt)
    ch.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(ch)
    return logger


def get_patient_id(slide_id):
    m = re.match(r'(patient_\d+)', slide_id)
    return m.group(1) if m else slide_id


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class SlideDataset(Dataset):
    """On-the-fly patch extraction with multiclass labels.

    Slide handles are opened lazily per-worker so that forked DataLoader
    workers each get their own file descriptors (OpenSlide is not fork-safe).
    """

    MAX_OPEN_SLIDES = 16  # LRU cap per worker to limit memory

    def __init__(self, records, slide_index, patch_size, base_tf, aug_tf=None):
        """records: list of (slide_id, patch_idx, label_int, augment_flag)"""
        self.records = records
        self.slide_index = slide_index
        self.patch_size = patch_size
        self.base_tf = base_tf
        self.aug_tf = aug_tf or base_tf
        self._slides = None
        self._access_order = None

    def _open_slide(self, slide_id):
        if self._slides is None:
            self._slides = {}
            self._access_order = []
        if slide_id in self._slides:
            self._access_order.remove(slide_id)
            self._access_order.append(slide_id)
            return self._slides[slide_id]
        while len(self._slides) >= self.MAX_OPEN_SLIDES:
            evict_id = self._access_order.pop(0)
            self._slides[evict_id].close()
            del self._slides[evict_id]
        path = self.slide_index[slide_id]['slide_path']
        self._slides[slide_id] = openslide.OpenSlide(path)
        self._access_order.append(slide_id)
        return self._slides[slide_id]

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        slide_id, patch_idx, label, aug_flag = self.records[idx]
        info = self.slide_index[slide_id]
        patch_data = info['patches'][patch_idx]
        y, x = patch_data[0], patch_data[1]
        level = info['level']

        slide = self._open_slide(slide_id)
        downsample = slide.level_downsamples[level]
        loc = (int(x * downsample), int(y * downsample))
        img = slide.read_region(loc, level,
                                (self.patch_size, self.patch_size)).convert('RGB')

        tf = self.aug_tf if aug_flag else self.base_tf
        return tf(img), label


# ---------------------------------------------------------------------------
# Loss
# ---------------------------------------------------------------------------

class FocalLoss(nn.Module):
    def __init__(self, weight=None, gamma: float = 2.0, reduction='mean'):
        super().__init__()
        self.weight = weight
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, logits, targets):
        ce = F.cross_entropy(logits, targets, weight=self.weight, reduction='none')
        pt = torch.exp(-ce)
        loss = (1 - pt) ** self.gamma * ce
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        return loss


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------

def save_loss_curves(metrics_df, path):
    fig, ax = plt.subplots()
    ax.plot(metrics_df['epoch'], metrics_df['train_loss'], label='Train')
    ax.plot(metrics_df['epoch'], metrics_df['val_loss'], label='Val')
    ax.set_xlabel('Epoch'); ax.set_ylabel('Loss')
    ax.set_title('Loss Curves'); ax.legend()
    fig.savefig(path, dpi=150, bbox_inches='tight'); plt.close(fig)


def save_accuracy_curves(metrics_df, path):
    fig, ax = plt.subplots()
    ax.plot(metrics_df['epoch'], metrics_df['train_acc'], label='Train')
    ax.plot(metrics_df['epoch'], metrics_df['val_acc'], label='Val')
    ax.set_xlabel('Epoch'); ax.set_ylabel('Accuracy')
    ax.set_title('Accuracy Curves'); ax.legend()
    fig.savefig(path, dpi=150, bbox_inches='tight'); plt.close(fig)


def save_lr_schedule(lr_history, path):
    fig, ax = plt.subplots()
    ax.plot(range(1, len(lr_history) + 1), lr_history)
    ax.set_xlabel('Epoch'); ax.set_ylabel('Learning Rate')
    ax.set_title('Learning Rate Schedule')
    fig.savefig(path, dpi=150, bbox_inches='tight'); plt.close(fig)


def save_confusion_matrix(y_true, y_pred, path):
    cm = confusion_matrix(y_true, y_pred, labels=list(range(NUM_CLASSES)))
    fig, ax = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay(cm, display_labels=CLASS_NAMES).plot(ax=ax, cmap='Blues')
    ax.set_title('Test Confusion Matrix')
    fig.savefig(path, dpi=150, bbox_inches='tight'); plt.close(fig)


def save_ovr_roc_curves(y_true, y_prob, path):
    """One-vs-Rest ROC curves for each class."""
    y_bin = label_binarize(y_true, classes=list(range(NUM_CLASSES)))
    fig, ax = plt.subplots()
    for i, name in enumerate(CLASS_NAMES):
        if y_bin[:, i].sum() == 0:
            continue
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_prob[:, i])
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, label=f'{name} (AUC={roc_auc:.3f})')
    ax.plot([0, 1], [0, 1], 'k--', alpha=0.3)
    ax.set_xlabel('FPR'); ax.set_ylabel('TPR')
    ax.set_title('One-vs-Rest ROC Curves'); ax.legend()
    fig.savefig(path, dpi=150, bbox_inches='tight'); plt.close(fig)


def save_ovr_pr_curves(y_true, y_prob, path):
    """One-vs-Rest Precision-Recall curves for each class."""
    y_bin = label_binarize(y_true, classes=list(range(NUM_CLASSES)))
    fig, ax = plt.subplots()
    for i, name in enumerate(CLASS_NAMES):
        if y_bin[:, i].sum() == 0:
            continue
        prec, rec, _ = precision_recall_curve(y_bin[:, i], y_prob[:, i])
        ap = average_precision_score(y_bin[:, i], y_prob[:, i])
        ax.plot(rec, prec, label=f'{name} (AP={ap:.3f})')
    ax.set_xlabel('Recall'); ax.set_ylabel('Precision')
    ax.set_title('One-vs-Rest PR Curves'); ax.legend()
    fig.savefig(path, dpi=150, bbox_inches='tight'); plt.close(fig)


def save_class_distribution(splits, path):
    """splits: dict of {split_name: dict of {class_name: count}}"""
    names = list(splits.keys())
    x = np.arange(len(names))
    w = 0.8 / NUM_CLASSES
    fig, ax = plt.subplots(figsize=(8, 5))
    for i, cls in enumerate(CLASS_NAMES):
        counts = [splits[n].get(cls, 0) for n in names]
        ax.bar(x + i * w, counts, w, label=cls)
    ax.set_xticks(x + w * (NUM_CLASSES - 1) / 2)
    ax.set_xticklabels(names)
    ax.set_ylabel('Count'); ax.set_title('Class Distribution'); ax.legend()
    fig.savefig(path, dpi=150, bbox_inches='tight'); plt.close(fig)


# ---------------------------------------------------------------------------
# Data preparation
# ---------------------------------------------------------------------------

def build_records(slide_index):
    """Build (slide_id, patch_idx, label_int) from the index using tumor_type."""
    records = []
    for slide_id, info in slide_index.items():
        for patch_idx, patch_data in enumerate(info['patches']):
            tumor_type = patch_data[3] if len(patch_data) > 3 else 'negative'
            label = CLASS_TO_IDX.get(tumor_type, 0)
            records.append((slide_id, patch_idx, label))
    return records


def split_records_by_patient(records, test_size, val_size, seed):
    patient_ids = np.array([get_patient_id(r[0]) for r in records])
    labels = np.array([r[2] for r in records])
    unique_patients = np.unique(patient_ids)

    # Per-patient: most severe class (for stratification)
    patient_label = {}
    for pid in unique_patients:
        mask = patient_ids == pid
        patient_label[pid] = int(labels[mask].max())
    patient_labels_arr = np.array([patient_label[p] for p in unique_patients])

    gss_test = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    trainval_idx, test_idx = next(
        gss_test.split(unique_patients, patient_labels_arr, groups=unique_patients))
    test_patients = set(unique_patients[test_idx])
    trainval_patients = unique_patients[trainval_idx]
    trainval_labels = patient_labels_arr[trainval_idx]

    gss_val = GroupShuffleSplit(n_splits=1, test_size=val_size, random_state=seed)
    train_idx, val_idx = next(
        gss_val.split(trainval_patients, trainval_labels, groups=trainval_patients))
    val_patients = set(trainval_patients[val_idx])
    train_patients = set(trainval_patients[train_idx])

    train_rec, val_rec, test_rec = [], [], []
    for r in records:
        pid = get_patient_id(r[0])
        if pid in test_patients:
            test_rec.append(r)
        elif pid in val_patients:
            val_rec.append(r)
        else:
            train_rec.append(r)

    return train_rec, val_rec, test_rec, train_patients, val_patients, test_patients


def augment_records(records, aug_factor):
    """Augment all non-negative (minority) classes."""
    out = []
    for slide_id, patch_idx, label in records:
        out.append((slide_id, patch_idx, label, False))
        if label != 0:  # any non-negative class
            for _ in range(aug_factor):
                out.append((slide_id, patch_idx, label, True))
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description='Train multiclass (4-class) model on WSI patches')
    parser.add_argument('--index_path', type=str, required=True)
    parser.add_argument('--patch_size', type=int, default=256)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--max_epochs', type=int, default=50)
    parser.add_argument('--patience', type=int, default=2)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--aug_factor', type=int, default=5,
                        help='Extra augmented copies of each minority patch')
    parser.add_argument('--test_size', type=float, default=0.2)
    parser.add_argument('--val_size', type=float, default=0.1)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--ohem_ratio', type=float, default=None,
                        help='Hard negative:minority ratio (default: auto)')
    parser.add_argument('--save_interval', type=int, default=5)
    parser.add_argument('--run_dir', type=str, default=None)
    args = parser.parse_args()

    set_seed(args.seed)
    run_dir = args.run_dir or setup_run_dir()
    os.makedirs(os.path.join(run_dir, 'plots'), exist_ok=True)
    os.makedirs(os.path.join(run_dir, 'checkpoints'), exist_ok=True)
    log = setup_logger(run_dir)
    device = get_device()
    log.info("Device: %s", device)
    log.info("Run directory: %s", run_dir)

    # --- load index ---
    with open(args.index_path, 'rb') as f:
        slide_index = pickle.load(f)
    log.info("Loaded index: %d slides", len(slide_index))

    # --- build and split records ---
    all_records = build_records(slide_index)
    (train_rec, val_rec, test_rec,
     train_patients, val_patients, test_patients) = split_records_by_patient(
        all_records, args.test_size, args.val_size, args.seed)

    log.info("Patient split - train: %d, val: %d, test: %d",
             len(train_patients), len(val_patients), len(test_patients))

    train_aug = augment_records(train_rec, args.aug_factor)
    val_aug = [(sid, pi, lb, False) for sid, pi, lb in val_rec]
    test_aug = [(sid, pi, lb, False) for sid, pi, lb in test_rec]

    # --- class counts per split ---
    def count_classes(records):
        counts = defaultdict(int)
        for r in records:
            counts[CLASS_NAMES[r[2]]] += 1
        return dict(counts)

    splits_info = {
        'Train': count_classes(train_aug),
        'Val': count_classes(val_aug),
        'Test': count_classes(test_aug),
    }
    for name, counts in splits_info.items():
        total = sum(counts.values())
        detail = ', '.join(f'{k}={v}' for k, v in sorted(counts.items()))
        log.info("%s: %d patches (%s)", name, total, detail)

    # --- auto ohem_ratio ---
    train_labels_arr = np.array([r[2] for r in train_aug])
    n_negative = int((train_labels_arr == 0).sum())
    n_minority = int((train_labels_arr != 0).sum())
    if args.ohem_ratio is None:
        if n_minority > 0:
            args.ohem_ratio = max(1.0, n_negative / n_minority)
        else:
            args.ohem_ratio = 3.0
        log.info("Auto ohem_ratio: %.2f (%d neg / %d minority post-aug)",
                 args.ohem_ratio, n_negative, n_minority)
    else:
        log.info("Manual ohem_ratio: %.2f", args.ohem_ratio)

    # --- save config ---
    config = vars(args).copy()
    config['train_patients'] = sorted(train_patients)
    config['val_patients'] = sorted(val_patients)
    config['test_patients'] = sorted(test_patients)
    config['class_names'] = CLASS_NAMES
    with open(os.path.join(run_dir, 'run_config.json'), 'w') as f:
        json.dump(config, f, indent=2)

    # --- transforms ---
    norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    base_tf = transforms.Compose([transforms.ToTensor(), norm])
    aug_tf = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(90),
        transforms.ToTensor(), norm
    ])

    # --- datasets ---
    train_ds = SlideDataset(train_aug, slide_index, args.patch_size, base_tf, aug_tf)
    val_ds = SlideDataset(val_aug, slide_index, args.patch_size, base_tf)
    test_ds = SlideDataset(test_aug, slide_index, args.patch_size, base_tf)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              shuffle=True, num_workers=args.num_workers)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size,
                            shuffle=False, num_workers=args.num_workers)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size,
                             shuffle=False, num_workers=args.num_workers)

    # --- class distribution plot ---
    save_class_distribution(splits_info,
                            os.path.join(run_dir, 'plots', 'class_distribution.png'))

    # --- class weights (inverse frequency, pre-augmentation) ---
    base_labels = np.array([r[2] for r in train_rec])
    base_counts = np.bincount(base_labels, minlength=NUM_CLASSES).astype(float)
    base_counts = np.maximum(base_counts, 1.0)  # avoid div-by-zero for absent classes
    class_weights = torch.tensor(
        base_counts.sum() / base_counts, device=device, dtype=torch.float)
    log.info("Class weights: %s", dict(zip(CLASS_NAMES, class_weights.tolist())))

    # --- model ---
    model = models.resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
    model.to(device)
    if torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)

    criterion = FocalLoss(weight=class_weights, gamma=2.0, reduction='none')
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=3)

    # --- training loop ---
    metrics_list = []
    lr_history = []
    best_val_loss = float('inf')
    no_improve = 0
    ckpt_dir = os.path.join(run_dir, 'checkpoints')
    csv_path = os.path.join(run_dir, 'epoch_metrics.csv')

    for epoch in range(1, args.max_epochs + 1):
        model.train()
        epoch_loss, epoch_correct, epoch_total = 0.0, 0, 0

        for imgs, lbls in tqdm(train_loader, desc=f"Epoch {epoch} [Train]"):
            imgs, lbls = imgs.to(device), lbls.to(device)
            optimizer.zero_grad()
            logits = model(imgs)
            losses = criterion(logits, lbls)

            # OHEM: keep all minority samples, mine hard negatives
            minority_mask = lbls != 0
            neg_mask = lbls == 0
            minority_losses = losses[minority_mask]
            neg_losses = losses[neg_mask]

            n_minority_batch = minority_losses.size(0)
            if n_minority_batch > 0:
                k = min(neg_losses.size(0),
                        int(args.ohem_ratio * n_minority_batch))
                hard_neg, _ = torch.topk(neg_losses, k)
                batch_loss = torch.cat([minority_losses, hard_neg]).mean()
            else:
                k = min(64, neg_losses.size(0))
                hard_neg, _ = torch.topk(neg_losses, k)
                batch_loss = hard_neg.mean()

            batch_loss.backward()
            optimizer.step()

            epoch_loss += batch_loss.item() * imgs.size(0)
            preds = logits.argmax(dim=1)
            epoch_correct += (preds == lbls).sum().item()
            epoch_total += imgs.size(0)

        epoch_loss /= epoch_total
        epoch_acc = epoch_correct / epoch_total

        # --- validation ---
        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0
        with torch.no_grad():
            for imgs, lbls in tqdm(val_loader, desc=f"Epoch {epoch} [Val]"):
                imgs, lbls = imgs.to(device), lbls.to(device)
                logits = model(imgs)
                ce = F.cross_entropy(logits, lbls, weight=class_weights,
                                     reduction='none')
                pt = torch.exp(-ce)
                losses = (1 - pt) ** criterion.gamma * ce
                val_loss += losses.mean().item() * imgs.size(0)
                preds = logits.argmax(dim=1)
                val_correct += (preds == lbls).sum().item()
                val_total += imgs.size(0)

        val_loss /= val_total
        val_acc = val_correct / val_total

        current_lr = optimizer.param_groups[0]['lr']
        lr_history.append(current_lr)

        log.info("Epoch %02d  Train Loss: %.4f  Train Acc: %.4f  "
                 "Val Loss: %.4f  Val Acc: %.4f  LR: %.2e",
                 epoch, epoch_loss, epoch_acc, val_loss, val_acc, current_lr)

        metrics_list.append({
            'epoch': epoch, 'train_loss': epoch_loss, 'train_acc': epoch_acc,
            'val_loss': val_loss, 'val_acc': val_acc, 'lr': current_lr,
        })
        metrics_df = pd.DataFrame(metrics_list)
        metrics_df.to_csv(csv_path, index=False)
        scheduler.step(val_loss)

        save_loss_curves(metrics_df, os.path.join(run_dir, 'plots', 'loss_curves.png'))
        save_accuracy_curves(metrics_df,
                             os.path.join(run_dir, 'plots', 'accuracy_curves.png'))
        save_lr_schedule(lr_history,
                         os.path.join(run_dir, 'plots', 'lr_schedule.png'))

        if epoch % args.save_interval == 0:
            torch.save(model.state_dict(),
                       os.path.join(ckpt_dir, f'ckpt_epoch_{epoch}.pt'))
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            no_improve = 0
            torch.save(model.state_dict(), os.path.join(ckpt_dir, 'best.pt'))
        else:
            no_improve += 1
            if no_improve >= args.patience:
                log.info("Early stopping after %d no-improve epochs.", args.patience)
                break

    # --- test evaluation ---
    log.info("Running test evaluation...")
    model.eval()
    all_test_labels = []
    all_test_probs = []

    with torch.no_grad():
        for imgs, lbls in tqdm(test_loader, desc="Test Eval"):
            imgs = imgs.to(device)
            logits = model(imgs)
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            all_test_probs.append(probs)
            all_test_labels.extend(lbls.tolist())

    all_test_probs = np.concatenate(all_test_probs, axis=0)
    all_test_preds = all_test_probs.argmax(axis=1).tolist()
    all_test_labels = np.array(all_test_labels)

    test_acc = float((all_test_labels == np.array(all_test_preds)).mean())
    log.info("Test Accuracy: %.4f", test_acc)

    # classification report
    report = classification_report(
        all_test_labels, all_test_preds,
        target_names=CLASS_NAMES, zero_division=0)
    log.info("Classification Report:\n%s", report)
    with open(os.path.join(run_dir, 'classification_report.txt'), 'w') as f:
        f.write(report)

    # --- test plots ---
    plots_dir = os.path.join(run_dir, 'plots')
    save_confusion_matrix(all_test_labels, all_test_preds,
                          os.path.join(plots_dir, 'confusion_matrix.png'))
    save_ovr_roc_curves(all_test_labels, all_test_probs,
                        os.path.join(plots_dir, 'roc_curves_ovr.png'))
    save_ovr_pr_curves(all_test_labels, all_test_probs,
                       os.path.join(plots_dir, 'pr_curves_ovr.png'))

    # --- per-slide predictions ---
    slide_preds = defaultdict(lambda: {'probs': [], 'preds': [], 'trues': []})
    for rec, prob, pred in zip(test_aug, all_test_probs.tolist(), all_test_preds):
        sid = rec[0]
        slide_preds[sid]['probs'].append(prob)
        slide_preds[sid]['preds'].append(pred)
        slide_preds[sid]['trues'].append(rec[2])

    slide_rows = []
    for sid, data in slide_preds.items():
        trues = np.array(data['trues'])
        preds = np.array(data['preds'])
        slide_rows.append({
            'slide_id': sid,
            'slide_label': slide_index.get(sid, {}).get('slide_label', ''),
            'patient_id': get_patient_id(sid),
            'n_patches': len(trues),
            'accuracy': float((trues == preds).mean()),
            **{f'n_true_{c}': int((trues == i).sum()) for i, c in enumerate(CLASS_NAMES)},
            **{f'n_pred_{c}': int((preds == i).sum()) for i, c in enumerate(CLASS_NAMES)},
        })
    pd.DataFrame(slide_rows).to_csv(
        os.path.join(run_dir, 'slide_predictions.csv'), index=False)

    # slide_index_test.pkl
    test_index = {}
    for sid, data in slide_preds.items():
        if sid in slide_index:
            test_index[sid] = {**slide_index[sid], **data}
    with open(os.path.join(run_dir, 'slide_index_test.pkl'), 'wb') as f:
        pickle.dump(test_index, f)

    log.info("Run complete. All outputs saved to %s", run_dir)


if __name__ == '__main__':
    main()
