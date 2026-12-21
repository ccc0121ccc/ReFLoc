"""Joint line-risk aggregation and out-of-fold file correction."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
FEATURES = ('Joint_max', 'Joint_top3_mean')
GAMMA = 0.75
THRESHOLD = 0.5

def sigmoid(z):
    z = np.asarray(z, dtype=np.float64)
    return np.exp(-np.logaddexp(0.0, -z))

def joint_statistics(margins):
    m = np.asarray(margins, dtype=np.float64).reshape(-1)
    if len(m) == 0 or not np.isfinite(m).all():
        raise ValueError('Nonempty finite Joint line margins required')
    k = min(3, len(m))
    return np.array([m.max(), np.partition(m, len(m) - k)[-k:].mean()])

def source_folds(filenames, labels, seed, n_splits=5):
    names = np.asarray(filenames, dtype=str)
    y = np.asarray(labels, dtype=int)
    if len(names) != len(y) or len(np.unique(names)) != len(names):
        raise ValueError('Exactly one row per source training filename is required')
    if set(np.unique(y)) != {0, 1} or min(np.bincount(y)) < n_splits:
        raise ValueError(f'Need at least {n_splits} files of each class for stratified source folds')
    all_indices = set(range(len(y)))
    seen = set()
    for fold, (tr, held) in enumerate(StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed).split(names, y)):
        assert not set(tr) & set(held) and set(tr) | set(held) == all_indices
        assert not seen & set(held)
        seen.update(held)
        yield (fold, tr, held)
    assert seen == all_indices

def assemble_oof(filenames, labels, seed, predict_fold, n_splits=5):
    """predict_fold trains on tr indices only; returns held-only file records in any order."""
    names = np.asarray(filenames, dtype=str)
    y = np.asarray(labels, dtype=int)
    parts = []
    for fold, tr, held in source_folds(names, y, seed, n_splits):
        pred = predict_fold(fold, tr, held).copy()
        required = {'filename', 'base_logit', *FEATURES}
        if not required.issubset(pred):
            raise ValueError(f'Missing OOF columns: {required - set(pred)}')
        if pred.filename.duplicated().any() or set(pred.filename) != set(names[held]):
            raise ValueError(f'Fold {fold}: prediction filenames mismatch held-out set')
        pred = pred[['filename', 'base_logit', *FEATURES]].copy()
        pred['fold'] = fold
        pred['file_label'] = pred.filename.map(dict(zip(names[held], y[held])))
        parts.append(pred)
    out = pd.concat(parts, ignore_index=True)
    if len(out) != len(names) or out.filename.duplicated().any():
        raise ValueError('OOF coverage failure')
    if not np.isfinite(out[['base_logit', *FEATURES]].to_numpy(dtype=float)).all():
        raise ValueError('Non-finite OOF scores')
    return out

def fit_correction(oof, seed, epochs=200, lr=0.01, weight_decay=0.001):
    """Train 2->16->1 ReLU MLP with BCE(z_base + delta, y), using only OOF training files.

    NumPy implementation of the offset-logit loss with full-batch Adam.
    
    Gamma is applied at inference, not during correction training.
    """
    if oof.filename.duplicated().any() or set(oof.fold) != set(range(5)):
        raise ValueError('Expected exactly one OOF row per file, across five folds')
    x = oof[list(FEATURES)].to_numpy(dtype=np.float64)
    b = oof.base_logit.to_numpy(dtype=np.float64)
    y = oof.file_label.to_numpy(dtype=np.float64)
    if set(np.unique(y)) != {0.0, 1.0} or not np.isfinite(np.column_stack([x, b, y])).all():
        raise ValueError('Expected finite inputs and both file classes')
    mean = x.mean(0)
    scale = x.std(0)
    scale = np.where(scale < 1e-06, 1.0, scale)
    z = (x - mean) / scale
    rng = np.random.default_rng(seed)
    w1 = rng.normal(0, np.sqrt(2 / 2), (2, 16))
    b1 = np.zeros(16)
    w2 = rng.normal(0, np.sqrt(1 / 16), (16,))
    b2 = np.zeros(1)
    params = [w1, b1, w2, b2]
    m = [np.zeros_like(v) for v in params]
    v = [np.zeros_like(p) for p in params]
    hist = []
    for t in range(1, epochs + 1):
        pre = z @ w1 + b1
        hidden = np.maximum(pre, 0)
        delta = hidden @ w2 + b2[0]
        logits = b + delta
        loss = float(np.mean(np.logaddexp(0.0, logits) - y * logits))
        d = (sigmoid(logits) - y) / len(y)
        dh = d[:, None] * w2[None, :] * (pre > 0)
        grads = [z.T @ dh + weight_decay * w1, dh.sum(0), hidden.T @ d + weight_decay * w2, np.array([d.sum()])]
        for i, (param, g) in enumerate(zip(params, grads)):
            m[i] = 0.9 * m[i] + 0.1 * g
            v[i] = 0.999 * v[i] + 0.001 * g * g
            param -= lr * (m[i] / (1 - 0.9 ** t)) / (np.sqrt(v[i] / (1 - 0.999 ** t)) + 1e-08)
        hist.append(loss)
    if not all((np.isfinite(p).all() for p in params)):
        raise FloatingPointError('Correction optimization diverged')
    return {'protocol': 'refloc_joint_5fold_v1', 'features': list(FEATURES), 'mean': mean.tolist(), 'std': scale.tolist(), 'w1': w1.tolist(), 'b1': b1.tolist(), 'w2': w2.tolist(), 'b2': b2.tolist(), 'gamma': GAMMA, 'threshold': THRESHOLD, 'seed': int(seed), 'epochs': int(epochs), 'lr': float(lr), 'weight_decay': float(weight_decay), 'train_files': len(y), 'initial_bce': hist[0], 'last_bce': hist[-1]}

def apply_correction(frame, state):
    """Frozen inference; labels are not required or consulted."""
    if state['features'] != list(FEATURES) or state['gamma'] != GAMMA or state['threshold'] != THRESHOLD:
        raise ValueError('Unexpected correction protocol')
    x = frame[list(FEATURES)].to_numpy(dtype=np.float64)
    b = frame.base_logit.to_numpy(dtype=np.float64)
    if not np.isfinite(np.column_stack([x, b])).all():
        raise ValueError('Non-finite risks')
    z = (x - np.asarray(state['mean'])) / np.asarray(state['std'])
    delta = np.maximum(z @ np.asarray(state['w1']) + np.asarray(state['b1']), 0) @ np.asarray(state['w2']) + state['b2'][0]
    out = frame.copy()
    out['correction_delta'] = delta
    out['final_logit'] = b + GAMMA * delta
    out['base_probability'] = sigmoid(b)
    out['corrected_probability'] = sigmoid(out.final_logit)
    out['base_prediction'] = (b >= 0).astype(int)
    out['corrected_prediction'] = (out.final_logit >= 0).astype(int)
    return out

def save_state(path, state):
    Path(path).write_text(json.dumps(state, indent=2, allow_nan=False), encoding='utf-8')

def load_state(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))
