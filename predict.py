"""Apply one trained source model to a within-project or cross-project release."""
import argparse
from pathlib import Path
import numpy as np
import torch
from data import ReleaseFilesDataset, ProjectedFeatureStandardizer
from model import LineModel, TextFileHead
from inference import predict_files
from feedback import load_state, apply_correction


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "data", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = parser.parse_args()
    device = torch.device(args.device)
    data = ReleaseFilesDataset(args.data, labeled=False)
    line = torch.load(args.model / "line.pt", map_location=device, weights_only=True)
    file = torch.load(args.model / "file.pt", map_location=device, weights_only=True)
    model = LineModel().to(device)
    model.load_state_dict(line["model"])
    stats = ProjectedFeatureStandardizer()
    stats.load_state_dict(line["stats"], device)
    head = TextFileHead(file["row_chunk"], file["dropout"]).to(device)
    head.load_state_dict(file["model"])
    risks, lines = predict_files(data, np.arange(len(data)), model.eval(), stats,
                                 head.eval(), device, file["row_chunk"], return_lines=True)
    files = apply_correction(risks.drop(columns="file_label"), load_state(args.model / "feedback.json"))
    lines["selected"] = lines.filename.map(files.set_index("filename").corrected_prediction)
    lines["rank"] = lines[lines.selected == 1].groupby("filename").Joint_score.rank(
        ascending=False, method="first").astype("Int64")
    args.output.mkdir(parents=True, exist_ok=False)
    files.to_csv(args.output / "files.csv", index=False)
    lines.to_csv(args.output / "lines.csv", index=False)


if __name__ == "__main__":
    main()
