"""Training, validation and reporting for both tasks."""
import hashlib
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_curve

from common import score


def train(model, x, y, x_val, y_val, checkpoint, patience=2, epochs=10):
    y = torch.tensor(np.asarray(y), dtype=torch.float32)
    weight = (y == 0).sum() / (y == 1).sum()
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    best, stale = -1, 0
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0
        for ids in torch.randperm(len(y)).split(256):
            optimizer.zero_grad()
            loss = loss_fn(model(x[ids]), y[ids])
            loss.backward()
            optimizer.step()
            total += loss.item() * len(ids)
        ap = average_precision_score(y_val, score(model, x_val))
        history.append([epoch, total / len(y), ap])
        print(f'Epoch {epoch:2}   loss {total/len(y):.5f}   val AP {ap:.7f}', flush=True)
        if ap > best:
            best, stale = ap, 0
            torch.save(model.state_dict(), checkpoint)
        else:
            stale += 1
            if stale == patience:
                break
    model.load_state_dict(torch.load(checkpoint, weights_only=True))
    return pd.DataFrame(history, columns=['epoch', 'loss', 'val_ap'])


def best_threshold(y, scores):
    p, r, thresholds = precision_recall_curve(y, scores)
    # The final point on the curve has no threshold.
    f1 = 2 * p * r / np.maximum(p + r, 1e-12)
    return float(thresholds[np.argmax(f1[:-1])])


def metrics(y, scores, threshold):
    pred = scores >= threshold
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(AP=average_precision_score(y, scores),
                F1=2 * tp / max(1, 2 * tp + fp + fn),
                precision=tp / max(1, tp + fp), recall=tp / max(1, tp + fn),
                FPR=fp / max(1, fp + tn), TN=tn, FP=fp, FN=fn, TP=tp)


def curves(history):
    fig, axes = plt.subplots(1, 2, figsize=(8, 2.8), layout='constrained')
    for ax, column, title, color in zip(axes, ['loss', 'val_ap'],
            ['Training loss', 'Validation PR-AUC (AP)'], ['#b95322', '#006f80']):
        ax.plot(history.epoch, history[column], 'o-', color=color)
        ax.set(title=title, xlabel='Epoch', xticks=history.epoch)
        ax.ticklabel_format(axis='y', useOffset=False)
        ax.grid(alpha=0.2)
    plt.show()


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2), encoding='utf-8')


def source_manifest(paths, output):
    records = {}
    for path in paths:
        records[path.name] = {'bytes': path.stat().st_size,
                              'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
    save_json(output, records)
