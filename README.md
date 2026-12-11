# LPRNet for Brazilian License Plates

This version adapts LPRNet to recognize Brazilian legacy and Mercosur plates
using the RodoSol ALPR dataset.

## Dataset

Training uses the RodoSol `cars-br` and `cars-me` categories. The images are
full highway frames; the data loader reads each plate label and its four corner
coordinates from the `.txt` annotations, then rectifies the plate to `94 x 24`
pixels. Motorcycle categories are excluded.

By default, the project looks for the dataset at `datasets/RodoSol-ALPR`,
relative to the repository. That directory must contain `split.txt` and
`images/`. To use another location, set `RODOSOL_DATASET_ROOT` or pass
`--dataset_root` to the scripts. The official split contains 4,000 car images
for training, 2,000 for validation, and 4,000 for testing.

Labels come from the annotations' `plate:` field. The model alphabet contains
digits `0–9`, letters `A–Z`, and an extra CTC blank class. Both Brazilian plate
formats have seven characters. The previous Chinese checkpoints are
incompatible with this alphabet, so training starts from scratch and saves the
new model under `weights/brazil/`.

## Installation

Use Python 3.12.

PowerShell:

```powershell
python -m pip install -r requirements.txt
```

Linux:

```bash
python3.12 -m pip install -r requirements.txt
```

## Training

With the dataset at `datasets/RodoSol-ALPR`, train using CUDA when available.

PowerShell:

```powershell
python train_LPRNet.py
```

Linux:

```bash
python3.12 train_LPRNet.py
```

If the dataset is stored elsewhere, set the environment variable to its local
path (replace the example path).

PowerShell:

```powershell
$env:RODOSOL_DATASET_ROOT = "C:\your\path\RodoSol-ALPR"
python train_LPRNet.py
```

Linux:

```bash
export RODOSOL_DATASET_ROOT="/your/path/RodoSol-ALPR"
python3.12 train_LPRNet.py
```

### Train on CPU only

Use `--cuda false` to disable CUDA. `--num_workers 0` avoids additional data
loader processes and is a simple setting for local runs.

PowerShell:

```powershell
python train_LPRNet.py --cuda false --num_workers 0
```

Linux:

```bash
python3.12 train_LPRNet.py --cuda false --num_workers 0
```

Training uses the `training` split and reports accuracy on `validation`. The
final checkpoint is saved to `weights/brazil/Final_LPRNet_model.pth`. Adjust
epochs, batch size, and learning rate through the command line; run
`python train_LPRNet.py --help` (PowerShell) or
`python3.12 train_LPRNet.py --help` (Linux) to see all options.

## Evaluation

After training, evaluate on the official `testing` split.

PowerShell:

```powershell
python test_LPRNet.py
```

Linux:

```bash
python3.12 test_LPRNet.py
```

The script loads `weights/brazil/Final_LPRNet_model.pth` by default and uses
the same `RODOSOL_DATASET_ROOT`. Pass `--dataset_root` to specify another
location. To evaluate directories of already-cropped plates, pass them through
`--test_img_dirs`; in that mode, labels are read from each filename, before the
first `-` or `_`.

For a single image, pass `--image`. The default `--input_mode annotation`
rectifies a full RodoSol frame using its `.txt` corner annotations. Use
`--input_mode cropped` for a plate crop that still needs resizing to `94 x 24`,
or `--input_mode resized` for a crop already at exactly that size. The script
saves and prints the path to the model input image.

PowerShell:

```powershell
python test_LPRNet.py --image .\plate-cropped.jpg --input_mode cropped --cuda false
python test_LPRNet.py --image .\plate-94x24.png --input_mode resized --cuda false
```

Linux:

```bash
python3.12 test_LPRNet.py --image ./plate-cropped.jpg --input_mode cropped --cuda false
python3.12 test_LPRNet.py --image ./plate-94x24.png --input_mode resized --cuda false
```

### Evaluate the ONNX model

`test_onnx.py` runs the exported model with ONNX Runtime and reports exact plate
accuracy on the `testing` split. It uses CUDA automatically when the installed
ONNX Runtime provides that execution provider; otherwise, it uses the CPU.
Install ONNX Runtime with pip before evaluating the model.

PowerShell:

```powershell
python -m pip install onnxruntime
python test_onnx.py --onnx_model ".\weights\brazil\lprnet.onnx" --dataset_root "C:\your\path\RodoSol-ALPR"
```

Linux:

```bash
python3.12 -m pip install onnxruntime
python3.12 test_onnx.py --onnx_model ./weights/brazil/lprnet.onnx --dataset_root /your/path/RodoSol-ALPR
```

Add `--provider cpu` to force CPU execution or `--provider cuda` to require
CUDA. Without `--dataset_root`, the script uses the default path or the
`RODOSOL_DATASET_ROOT` environment variable.

For one image, pass `--image`. The default `--input_mode annotation` rectifies a
full RodoSol frame using its `.txt` corner annotations. For a plate that is
already cropped, use `--input_mode cropped` to resize it to `94 x 24`, or
`--input_mode resized` if it is already exactly `94 x 24`. The script saves and
prints the path to the image tensor input it used.

PowerShell, cropped plate that still needs resizing:

```powershell
python test_onnx.py --onnx_model .\weights\brazil\lprnet.onnx --image .\plate-cropped.jpg --input_mode cropped --provider cpu
```

PowerShell, cropped plate already at `94 x 24`:

```powershell
python test_onnx.py --onnx_model .\weights\brazil\lprnet.onnx --image .\plate-94x24.png --input_mode resized --provider cpu
```

Linux:

```bash
python3.12 test_onnx.py --onnx_model ./weights/brazil/lprnet.onnx --image ./plate-cropped.jpg --input_mode cropped --provider cpu
python3.12 test_onnx.py --onnx_model ./weights/brazil/lprnet.onnx --image ./plate-94x24.png --input_mode resized --provider cpu
```

## Performance

Results on the RodoSol ALPR `testing` split (4,000 car images, legacy and
Mercosur plates), using the trained Brazilian checkpoint and CPU execution:

| Backend | Exact plate accuracy | Correct plates | Average evaluation time |
| --- | ---: | ---: | ---: |
| PyTorch (`--cuda false`) | 95.275% | 3,811 / 4,000 | 17.52 ms/image |
| ONNX Runtime (`CPUExecutionProvider`) | 95.25% | 3,810 / 4,000 | Not measured |

The PyTorch time is the evaluation script's elapsed time divided by the number
of images; it includes data loading and preprocessing, so it is not an isolated
model inference benchmark. The ONNX run reported accuracy but no timing. The
one-image accuracy difference between the two runs may depend on numerical or
runtime differences. Hardware details were not recorded, so these results
should be treated as a reference for this run rather than a hardware-independent
benchmark.

## Export to ONNX

PowerShell:

```powershell
python -m pip install onnx onnxscript onnxruntime
python export_onnx.py --pretrained_model ./weights/brazil/Final_LPRNet_model.pth --output ./weights/brazil/lprnet.onnx
```

Linux:

```bash
python3.12 -m pip install onnx onnxscript onnxruntime
python3.12 export_onnx.py --pretrained_model ./weights/brazil/Final_LPRNet_model.pth --output ./weights/brazil/lprnet.onnx
```

## Origins and credits

This checkout adapts the version maintained by
[ithmz](https://github.com/ithmz/LPRNet_Pytorch), which identifies itself as a
fork of the original [sirius-ai](https://github.com/sirius-ai/LPRNet_Pytorch)
project. The local history includes maintenance commits attributed to
`thomast` and original commits from `sirius-ai`. The Brazilian changes and
RodoSol loader are adaptations in this repository. The upstream code is under
Apache-2.0; the license is included in `LICENSE`.

RodoSol ALPR was published by Laroca et al. See `citation.bib` in the dataset
directory or the [dataset page](https://github.com/raysonlaroca/rodosol-alpr-dataset)
for details and the bibliographic citation.

## References

1. Zherzdev, Sergey, and Alexey Gruzdev. “LPRNet: License Plate Recognition via Deep Neural Networks.” arXiv:1806.10447 (2018). [arXiv](https://arxiv.org/abs/1806.10447).
2. Laroca, R.; Cardoso, E. V.; Lucio, D. R.; Estevam, V.; Menotti, D. “On the Cross-Dataset Generalization in License Plate Recognition.” *Proceedings of the International Conference on Computer Vision Theory and Applications (VISAPP)*, 2022, pp. 166–178. [DOI: 10.5220/0010846800003124](https://doi.org/10.5220/0010846800003124).
