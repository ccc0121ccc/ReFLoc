# ReFLoc

ReFLoc combines four-view line representations with a hierarchical Text-BiGRU file predictor. A correction network uses the maximum and top-three mean of Joint line margins to refine file logits. Only files above the decision threshold receive line ranks.

## Installation

Use Python 3.10+ and a PyTorch build compatible with your device.

```bash
python -m pip install -r requirements.txt
```

## Data

Each release has its own directory with three aligned files.

| File | Contents |
| --- | --- |
| rows.csv | filename, line_number, codelines, line_label, file_label |
| features.npy | Frozen CodeT5 vectors of shape [N, 4, 768] in Text, AST, CFG, DFG order |
| view_mask.npy | Binary mask of shape [N, 4] with Text available on every row |

Labels are binary integers. Prediction can use unlabeled releases. Each filename and line number pair must be unique within a release.

Skip encoding if you have these caches. Otherwise supply one CSV per release with the row columns above plus ast_tokens (a serialized list), cfg_context and dfg_context. Structural annotations must already be aligned to the code lines. The encoder expects a local CodeT5-base model and tokenizer. Repeat for validation and test releases.

```bash
python preprocess.py --csv train.csv --encoder models/codet5-base --output cache/train
```

## Training and inference

Run from this directory. Each command takes a new output directory. Add `--device cpu` to encoding, training or prediction to use CPU.

```bash
python train.py --train cache/train --valid cache/valid --output weights --seed 20261122
python predict.py --model weights --data cache/test --output predictions
python evaluate.py --data cache/test --predictions predictions
```

Use the earliest source release for training and the next for validation. Five stratified folds require at least five training files per class. Each fold needs positive lines and coverage of every view. Validation needs both line and file classes. The two predictors generate out-of-fold scores for training the 2–16–1 ReLU correction network. After refitting on the source training release, inference adds 0.75 times the correction to the file logit and uses a probability threshold of 0.5.

Training saves line.pt, file.pt and feedback.json. For WPDP, predict on later source releases. For CPDP, reuse the same weights on releases of other projects. Use a separate prediction directory per release and seed.

The outputs are files.csv, lines.csv and metrics.csv. Line ranks start at one. Files excluded by the gate have blank ranks. Evaluation reports file classification metrics, gate coverage and ranking metrics on reachable defective files. File-macro metrics average within-file results. Pooled metrics rank reachable defective-file lines together. IFA counts false alarms before the first defect, starting at zero.

This implementation follows the manuscript protocol. The five-fold feedback training procedure was reconstructed from the method description. Exact agreement with the original experimental runs remains unverified.
