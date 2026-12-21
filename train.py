"""Train ReFLoc on a source release with a separate validation release."""
import argparse
import random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from sklearn.metrics import average_precision_score
from data import ReleaseFilesDataset, FileSubset, collate_files, file_labels, ProjectedFeatureStandardizer
from model import LineModel, TextFileHead
from losses import compute_losses
from feedback import assemble_oof, fit_correction, save_state, sigmoid
from inference import predict_files, text_forward
from evaluate import binary_metrics

def seed_all(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def train_text_model(a, seed, ds, indices, valid, out, device):
    seed_all(seed)
    model = TextFileHead(row_chunk=a.row_chunk, dropout=0.2).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0001, weight_decay=0.0001)
    y = file_labels(ds)
    vy = file_labels(valid)
    ty = y[indices]
    pos = int(ty.sum())
    neg = len(ty) - pos
    if not pos or not neg or len(np.unique(vy)) < 2:
        raise ValueError('Both file classes required in fit and validation')
    pw = torch.tensor([min(50.0, max(1.0, neg / pos))], device=device)
    lossfn = nn.BCEWithLogitsLoss(pos_weight=pw)
    rng = np.random.default_rng(seed)
    best = -np.inf
    bad = 0
    out.mkdir(parents=True, exist_ok=True)
    best_path = out / 'file.pt'
    for epoch in range(1, a.text_epochs + 1):
        model.train()
        for i in rng.permutation(indices):
            opt.zero_grad(set_to_none=True)
            z = text_forward(model, ds, i, device).reshape(1)
            target = torch.tensor([float(y[i])], device=device)
            loss = lossfn(z, target)
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite file loss')
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            v_logits = [float(text_forward(model, valid, i, device).cpu()) for i in range(len(valid))]
        m = binary_metrics(vy, sigmoid(v_logits))
        score = (m['AUC'] + m['BA'] + (m['MCC'] + 1) / 2) / 3
        if score > best + 1e-05:
            best = score
            bad = 0
            torch.save({'model': model.state_dict(), 'epoch': epoch, 'row_chunk': a.row_chunk, 'dropout': 0.2}, best_path)
        else:
            bad += 1
        if bad >= a.patience:
            break
    if not best_path.is_file():
        raise RuntimeError('No valid text checkpoint')
    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True)['model'])
    return model.eval()


def train_line_model(args, seed, train, indices, valid, out, device):
    seed_all(seed)
    subset = FileSubset(train, indices)
    loader = DataLoader(subset, batch_size=args.batch_size, shuffle=True,
                        collate_fn=collate_files, generator=torch.Generator().manual_seed(seed))
    validation = DataLoader(valid, batch_size=args.batch_size, collate_fn=collate_files)
    positives = int(subset.rows.line_label.sum())
    if positives == 0 or valid.rows.line_label.nunique() != 2:
        raise ValueError("Training needs positive lines and validation needs both classes")
    weight = min(50., max(1., (len(subset.rows) - positives) / positives))
    model = LineModel().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    stats = ProjectedFeatureStandardizer()
    best, stale = -np.inf, 0
    checkpoint = out / "line.pt"

    def forward(batch, sample):
        x, rows, views, labels = (batch[k].to(device) for k in ("x","row_mask","view_mask","labels"))
        prediction = model(x, rows, views, stats.mean, stats.std, sample_latent=sample)
        return prediction, rows, labels

    for epoch in range(args.line_epochs):
        stats.fit(model, loader, device)
        model.train()
        for batch in loader:
            optimizer.zero_grad(set_to_none=True)
            prediction, rows, labels = forward(batch, True)
            loss = compute_losses(prediction, labels, rows, weight)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite line loss")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
        model.eval()
        scores, truth = [], []
        with torch.no_grad():
            for batch in validation:
                prediction, rows, labels = forward(batch, False)
                scores.extend(prediction.joint_logits[rows].softmax(-1)[:, 1].cpu().tolist())
                truth.extend(labels[rows].cpu().tolist())
        ap = average_precision_score(truth, scores)
        print(f"Epoch {epoch+1} validation AP {ap:.5f}", flush=True)
        if ap > best + 1e-5:
            stale, best = 0, ap
            torch.save({"model": model.state_dict(), "stats": stats.state_dict()}, checkpoint)
        else:
            stale += 1
            if stale >= args.patience:
                break
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(state["model"])
    stats.load_state_dict(state["stats"], device)
    return model.eval(), stats


def main():
    from tempfile import TemporaryDirectory
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("train", "valid", "output"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    parser.add_argument("--seed", type=int, default=20261122)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--row-chunk", type=int, default=512)
    parser.add_argument("--line-epochs", type=int, default=50)
    parser.add_argument("--text-epochs", type=int, default=40)
    parser.add_argument("--correction-epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=8)
    args = parser.parse_args()
    if min(args.batch_size, args.row_chunk, args.line_epochs, args.text_epochs,
           args.correction_epochs, args.patience) < 1:
        parser.error("Batch sizes, epochs and patience must be positive")
    if args.train.resolve() == args.valid.resolve():
        parser.error("Use separate training and validation releases")
    device = torch.device(args.device)
    train = ReleaseFilesDataset(args.train)
    valid = ReleaseFilesDataset(args.valid)
    args.output.mkdir(parents=True, exist_ok=False)

    def fit(indices, seed, directory):
        model, stats = train_line_model(args, seed, train, indices, valid, directory, device)
        head = train_text_model(args, seed, train, indices, valid, directory, device)
        return model, stats, head

    def cross_fit(fold, indices, held):
        print(f"Source fold {fold+1}/5", flush=True)
        with TemporaryDirectory(dir=args.output) as temp:
            models = fit(indices, args.seed + fold + 1, Path(temp))
            predictions, _ = predict_files(train, held, *models, device, args.row_chunk)
            return predictions

    names = [name for name, _ in train.groups]
    oof = assemble_oof(names, file_labels(train), args.seed, cross_fit)
    correction = fit_correction(oof, args.seed, epochs=args.correction_epochs)
    print("Fitting full source models", flush=True)
    fit(np.arange(len(train)), args.seed, args.output)
    save_state(args.output / "feedback.json", correction)


if __name__ == "__main__":
    main()
