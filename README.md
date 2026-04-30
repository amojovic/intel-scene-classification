# Intel Scene Classification (CNN/FCNN + AlexNet Transfer Learning)

Image classification on the **Intel Image Classification** dataset (six natural-scene categories: *buildings, forest, glacier, mountain, sea, street*) using two complementary approaches in MATLAB:

1. A **CNN/FCNN trained from scratch** — full control over architecture and parameter count.
2. **AlexNet with transfer learning** — leveraging features pretrained on ImageNet.

The goal is to compare a small custom network against fine-tuning a pretrained model on the same task.

## Dataset

- 128×128 RGB images organised into folders, one per class.
- Stratified 80 / 10 / 10 split (training / validation / test) using `splitEachLabel('randomized')` to keep class balance even across subsets.

## Part A — CNN/FCNN from scratch (`5a.m`)

Four convolutional blocks with progressively more filters, followed by a hidden FC layer:

```
Input (128×128×3)
 → Conv 3×3×12  + BN + ReLU + MaxPool 2×2
 → Conv 3×3×24  + BN + ReLU + MaxPool 2×2
 → Conv 3×3×48  + BN + ReLU + MaxPool 2×2
 → Conv 3×3×96  + BN + ReLU + MaxPool 2×2
 → FC 256 + ReLU + Dropout(0.5)
 → FC 6 + Softmax
```

- ~1.63 million parameters; over 96% live in the first FC layer (typical for flatten-based CNNs).
- Trained 15 epochs with Adam, mini-batch 32, validation every 50 iterations.
- Outputs: training/loss curves, visualisation of the 12 first-layer filters, confusion matrix on the test set.

## Part B — AlexNet transfer learning (`5b.m`)

- Images are rescaled to 227×227 (AlexNet's expected input size).
- The final three layers of pretrained AlexNet (`fc8`, `prob`, `output`) are removed and replaced with: FC(6) → softmax → classification layer.
- Fine-tuning at a small learning rate (1e-4) for 10 epochs with Adam, so the pretrained convolutional features are gently adapted, not destroyed.
- If a pretrained AlexNet is unavailable, the script falls back to training from scratch with a higher learning rate (1e-3).

## Comparison

| Property | CNN/FCNN (5a) | AlexNet (5b) |
|---|---|---|
| Conv layers | 4 | 5 |
| FC layers | 2 | 3 |
| Input size | 128×128 | 227×227 |
| Epochs | 15 | 10 |
| Pretrained | No | Yes |

Transfer learning typically converges faster and reaches higher accuracy on this dataset because ImageNet's low-level features (edges, colours, textures) transfer well to natural-scene classification.

## Files

- `5a.m` — CNN/FCNN trained from scratch.
- `5b.m` — AlexNet fine-tuning.
- `report.pdf` — full report with architecture diagrams, training curves, filter visualisations, and confusion matrices.

## Requirements

- MATLAB with the **Deep Learning Toolbox**.
- For `5b.m`: the **Deep Learning Toolbox Model for AlexNet** add-on.
- The Intel Image Classification dataset, organised one folder per class. Update the path at the top of each script before running.
