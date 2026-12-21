"""Explicitly separate file classification, per-file ranking and global ranking."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, balanced_accuracy_score, matthews_corrcoef
LINE_METRICS = ['Recall@20%LOC', 'Effort@20%Recall', 'IFA']

def binary_metrics(y, p):
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    pred = (p >= 0.5).astype(int)
    return {'AUC': float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float('nan'), 'AUPRC': float(average_precision_score(y, p)) if len(np.unique(y)) == 2 else float('nan'), 'BA': float(balanced_accuracy_score(y, pred)) if len(np.unique(y)) == 2 else float('nan'), 'MCC': float(matthews_corrcoef(y, pred)) if len(np.unique(y)) == 2 else float('nan')}

def rank_metrics(y, prob, line):
    y = np.asarray(y, dtype=int)
    s = np.asarray(prob, float)
    line = np.asarray(line)
    n = len(y)
    count = int(y.sum())
    if not count:
        return {k: float('nan') for k in LINE_METRICS}
    order = np.lexsort((line, -s))
    ranked = y[order]
    top = max(1, int(np.ceil(0.2 * n)))
    need = max(1, int(np.ceil(0.2 * count)))
    reach = int(np.searchsorted(np.cumsum(ranked), need)) + 1
    return dict(zip(LINE_METRICS, [float(ranked[:top].sum() / count), reach / n, float(np.flatnonzero(ranked)[0])]))

def line_evaluation(lines, gate=None):
    """Per-defective-file macro and pooled defective-file ranking, separately labeled."""
    pos = lines.groupby('filename').line_label.transform('sum') > 0
    all_defective = lines[pos]
    df = all_defective if gate is None else all_defective[all_defective.filename.isin(gate)]
    rows = [rank_metrics(g.line_label, g.Joint_score, g.line_number) for _, g in df.groupby('filename', sort=False)]
    macro = pd.DataFrame(rows, columns=LINE_METRICS).mean().to_dict()
    pooled = rank_metrics(df.line_label, df.Joint_score, np.arange(len(df)))
    return {'defective_files': int(all_defective.filename.nunique()), 'reachable_defective_files': int(df.filename.nunique()), 'all_defective_lines': int(all_defective.line_label.sum()), 'reachable_defective_lines': int(df.line_label.sum()), **{f'file_macro_{k}': v for k, v in macro.items()}, **{f'pooled_{k}': v for k, v in pooled.items()}}


def main():
    import argparse
    from pathlib import Path
    parser = argparse.ArgumentParser(description="Evaluate ReFLoc on a labeled release")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    args = parser.parse_args()

    def read(path):
        return pd.read_csv(path, keep_default_na=False, dtype={"filename": str})

    def align(labels, scores, keys):
        merged = labels.merge(scores, on=keys, validate="one_to_one", how="outer", indicator=True)
        if not merged["_merge"].eq("both").all():
            raise ValueError("Prediction keys differ from the labeled release")
        return merged.drop(columns="_merge")

    rows = read(args.data / "rows.csv")
    if rows.empty or not rows[["line_label", "file_label"]].isin([0, 1]).all().all():
        raise ValueError("Expected binary line and file labels")
    labels = rows[["filename", "file_label"]].drop_duplicates()
    files = align(labels, read(args.predictions / "files.csv"), ["filename"])
    lines = align(rows[["filename", "line_number", "line_label"]],
                  read(args.predictions / "lines.csv"), ["filename", "line_number"])
    gate = set(files.loc[files.corrected_prediction == 1, "filename"])
    result = binary_metrics(files.file_label, files.corrected_probability)
    result.update(line_evaluation(lines, gate))
    report = pd.DataFrame([result])
    report.to_csv(args.predictions / "metrics.csv", index=False)
    print(report.T.to_string(header=False))


if __name__ == "__main__":
    main()
