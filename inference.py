"""Line and file scoring shared by cross-fitting and prediction."""
import numpy as np
import pandas as pd
import torch
from data import ordered_indices
from feedback import joint_statistics, sigmoid

def comment_mask(lines):
    code = "\n".join(str(x) for x in lines)
    blocks = set("\n".join(
        __import__("re").findall(r"(/\*[\s\S]*?\*/)", code)
    ).split("\n"))

    result = []
    for raw in lines:
        x = str(raw).strip()
        result.append(
            bool(x and (x.startswith("//") or x in blocks))
        )
    return np.asarray(result, dtype=bool)

def text_forward(model, ds, i, device):
    ix = ordered_indices(ds, i)
    x = torch.from_numpy(np.asarray(ds.features[ix, 0, :], dtype=np.float32)).to(device)
    return model.forward_file(x)

@torch.inference_mode()
def predict_files(ds, indices, line_model, std, text_model, device, row_chunk, return_lines=False):
    file_rows = []
    line_rows = []
    for i in indices:
        name, _ = ds.groups[int(i)]
        ix = ordered_indices(ds, i)
        margins = []
        for start in range(0, len(ix), row_chunk):
            sub = ix[start:start + row_chunk]
            x = torch.from_numpy(np.asarray(ds.features[sub], dtype=np.float32))[None].to(device)
            vm = torch.from_numpy(np.asarray(ds.view_mask[sub], dtype=bool))[None].to(device)
            real = torch.ones((1, len(sub)), dtype=torch.bool, device=device)
            z = line_model(x, real, vm, target_mean=std.mean, target_std=std.std, sample_latent=False)
            margins.extend((z.joint_logits[0, :, 1] - z.joint_logits[0, :, 0]).cpu().numpy().tolist())
        stats = joint_statistics(margins)
        r = {'filename': name, 'Joint_max': stats[0], 'Joint_top3_mean': stats[1], 'file_label': int(ds.rows.iloc[ix[0]].file_label) if ds.labeled else None}
        r['base_logit'] = float(text_forward(text_model, ds, i, device).cpu())
        file_rows.append(r)
        if return_lines:
            fr = ds.rows.iloc[ix][['filename', 'line_number']].copy()
            fr['Joint_margin'] = margins
            fr['Joint_score'] = sigmoid(margins)
            if 'codelines' in ds.rows:
                comments = comment_mask(ds.rows.iloc[ix].codelines.astype(str).tolist())
                fr.loc[comments, 'Joint_score'] = 0.0
            line_rows.append(fr)
    return (pd.DataFrame(file_rows), pd.concat(line_rows, ignore_index=True) if line_rows else None)
