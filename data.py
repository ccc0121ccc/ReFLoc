from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

class ReleaseFilesDataset(Dataset):

    def __init__(self, release_dir, labeled=True):
        p = Path(release_dir)
        self.rows = pd.read_csv(p / 'rows.csv', keep_default_na=False, dtype={'filename': str})
        self.features = np.load(p / 'features.npy', mmap_mode='r')
        self.view_mask = np.load(p / 'view_mask.npy', mmap_mode='r')
        if self.features.shape != (len(self.rows), 4, 768):
            raise ValueError('features must be [N,4,768]')
        if self.view_mask.shape != (len(self.rows), 4):
            raise ValueError('view_mask must be [N,4]')
        required = {'filename', 'line_number'}
        if labeled:
            required.update(['line_label', 'file_label'])
        if self.rows.empty or self.rows.filename.eq('').any():
            raise ValueError('Empty dataset or filename')
        if not np.isin(self.view_mask, [0, 1]).all() or not self.view_mask[:, 0].all():
            raise ValueError('Invalid view mask')
        self.labeled = labeled
        if not required.issubset(self.rows.columns):
            raise KeyError(f'rows.csv needs {required}')
        if labeled and (not self.rows[['line_label', 'file_label']].isin([0, 1]).all().all()):
            raise ValueError('Binary labels required')
        self.rows['line_number'] = pd.to_numeric(self.rows.line_number, errors='raise')
        if self.rows.duplicated(['filename', 'line_number']).any():
            raise ValueError('Duplicate source line')
        self.groups = []
        for filename, frame in self.rows.groupby('filename', sort=False):
            idx = frame.index.to_numpy(dtype=np.int64)
            if labeled and frame.file_label.astype(int).nunique() != 1:
                raise ValueError(f'Inconsistent file_label: {filename}')
            self.groups.append((str(filename), idx))

    def __len__(self):
        return len(self.groups)

    def __getitem__(self, i):
        filename, idx = self.groups[i]
        return {'filename': filename, 'x': np.asarray(self.features[idx], dtype=np.float32), 'view_mask': np.asarray(self.view_mask[idx], dtype=np.bool_), 'labels': self.rows.iloc[idx].line_label.to_numpy(dtype=np.int64)}

def collate_files(items, pad_to_multiple=8):
    lengths = [len(a['labels']) for a in items]
    L = max(lengths)
    if pad_to_multiple:
        L = (L + pad_to_multiple - 1) // pad_to_multiple * pad_to_multiple
    B = len(items)
    x = torch.zeros(B, L, 4, 768)
    vm = torch.zeros(B, L, 4, dtype=torch.bool)
    row = torch.zeros(B, L, dtype=torch.bool)
    y = torch.zeros(B, L, dtype=torch.long)
    for b, item in enumerate(items):
        n = lengths[b]
        x[b, :n] = torch.from_numpy(item['x'])
        vm[b, :n] = torch.from_numpy(item['view_mask'])
        row[b, :n] = True
        y[b, :n] = torch.from_numpy(item['labels'])
    if (row & ~vm[..., 0]).any():
        raise ValueError('Text mask must be valid on all real rows.')
    return {'x': x, 'view_mask': vm, 'row_mask': row, 'labels': y, 'filenames': [a['filename'] for a in items], 'lengths': lengths}

class FileSubset(torch.utils.data.Dataset):
    """Subset units are complete files; .rows is restricted for class-weight fitting."""

    def __init__(self, dataset, indices):
        self.ds = dataset
        self.indices = np.asarray(indices, dtype=int)
        selected = np.concatenate([dataset.groups[i][1] for i in self.indices])
        self.rows = dataset.rows.iloc[selected].copy()

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        return self.ds[int(self.indices[i])]

def file_labels(ds):
    return np.array([int(ds.rows.iloc[i[0]].file_label) for _, i in ds.groups], dtype=int)

def ordered_indices(ds, i):
    _, ix = ds.groups[int(i)]
    return ix[np.argsort(ds.rows.iloc[ix].line_number.to_numpy(dtype=int), kind='stable')]

class ProjectedFeatureStandardizer:
    """Epoch-refresh stats fitted only on the current training-fold loader."""

    def __init__(self, eps=1e-05):
        self.eps = eps
        self.mean = self.std = self.count = None

    @torch.no_grad()
    def fit(self, model, train_loader, device):
        model.eval()
        sums = torch.zeros(4, 256, dtype=torch.float64, device=device)
        sq = torch.zeros_like(sums)
        counts = torch.zeros(4, dtype=torch.float64, device=device)
        for batch in train_loader:
            x = batch['x'].to(device)
            row = batch['row_mask'].to(device).bool()
            vm = batch['view_mask'].to(device).bool()
            active = row.unsqueeze(-1) & vm
            for v in range(4):
                z = model.view_proj[v](x[:, :, v, :])
                m = active[..., v]
                if m.any():
                    a = z[m].double()
                    sums[v] += a.sum(0)
                    sq[v] += (a * a).sum(0)
                    counts[v] += m.sum()
        if (counts == 0).any():
            raise RuntimeError(f'View absent from training fold: counts={counts.tolist()}')
        mean = sums / counts[:, None]
        var = (sq / counts[:, None] - mean.square()).clamp_min(self.eps ** 2)
        self.mean, self.std, self.count = (mean.float(), var.sqrt().clamp_min(self.eps).float(), counts.long())
        return (self.mean, self.std)

    def state_dict(self):
        if self.mean is None:
            raise RuntimeError('Fit standardizer first.')
        return {'eps': self.eps, 'mean': self.mean.detach().cpu(), 'std': self.std.detach().cpu(), 'count': self.count.detach().cpu()}

    def load_state_dict(self, state, device):
        self.eps = float(state['eps'])
        self.mean = state['mean'].to(device)
        self.std = state['std'].to(device)
        self.count = state['count'].to(device)
