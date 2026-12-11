# When Stream Quality Recovers

Code and numerical replay for **When Stream Quality Recovers: Recursive History and Display-Side Correction in Online Video Super-Resolution**.

The fixed-suffix intervention estimates the cost of keeping a coarse history and the cost of discarding useful recurrent state. A small display residual reduces the coarse-history penalty on the controlled Mixkit cohort. A separate, parameter-free back-projection tests observation consistency at resolution changes. It improves BSRGAN on the recorded WaterlooSQoE-III representation selections and the scheduled AVT switches. EDSR shows little spatial gain under the same operator.

## Reproduce the numerical results

Use Python 3.10 or newer. The replays run on CPU with the scores in this repository.

~~~sh
python -m pip install -r requirements.txt
python replay_history.py
python replay.py --output switch-results.json
python make_figures.py
~~~

| Artifact | Contents |
| --- | --- |
| replay_history.py | Verifies six restart cohorts, two matched QP contrasts, and four metrics over 9,598 locally re-encoded UGC frames |
| replay.py | Verifies 44 paired contrasts and the available joint-criterion decisions over WaterlooSQoE-III, AVT and two DAVIS encodes |
| make_figures.py | Generates the three main vector figures under figures/ |
| data/mixkit_ablation.json | Frozen branch-ablation summary |
| data/zenodo_duration.json | Per-work donor-duration effects |
| weights/ | Trained display-head tensors and their frozen protocol receipt |

Each switch score row is [MAE, MSE, temporal error, LPIPS], on the display grid with the cohort's scoring crop. MAE and temporal error use 8-bit levels, and MSE uses squared 8-bit levels. PSNR gains are computed from window-averaged MSE. Switch spatial scores use offsets +1 to +3 for the early window and 0 to +7 for the full window. Both use temporal pairs ending at offsets 0 through +7. The UGC full-stream extract lists native and corrected scores in that order, with LPIPS every eighth frame. The restart extract lists [MAE, PSNR, temporal error] at offsets +1 to +3 under the keep, swap (donor), and restart branches. A null score denotes an unavailable observation. Source SHA-256 receipts refer to the original lab artifacts from which the published arrays were extracted.

## Run the display operators

Install PyTorch for your platform using the [official installer](https://pytorch.org/get-started/locally/), then run the CPU smoke test with python smoke_test.py.

~~~python
import torch
from streaming_vsr import DisplayResidual, back_project

# decoded and native are aligned NCHW RGB float tensors in [0, 1].
# Use the native SR model output before any display correction.
with torch.inference_mode():
    head = DisplayResidual.pretrained().to(native.device)
    display = head(decoded, native, qp=28)  # Fixed grid, 4x native prediction
    projected = back_project(native, decoded, mode="fixed")  # At a grid change
~~~

Use one scalar frame QP per call. The projection accepts mode="fixed", mode="adaptive", or mode="zero" and uses QP 28 when adaptive QP is unavailable. Pass the display output to the renderer and retain the backbone's native output and state for recurrence. The two operators were tested in their respective settings.

## Inputs for pixel-level experiments

The release supports operator execution with your own aligned decoded and native frames. The numerical replay starts with saved scores. To regenerate those scores from pixels, obtain the source videos, the matched encoded representations or locally generated encodes, and the matching backbone checkpoints and decoder configuration.

- Backbones include [CDA-VSR](https://arxiv.org/abs/2603.07694), [BSRGAN](https://github.com/cszn/BSRGAN), and [MMagic EDSR](https://github.com/open-mmlab/mmagic/tree/main/configs/edsr).
- Resolution-switch inputs come from [WaterlooSQoE-III](https://ivc.uwaterloo.ca/database/WaterlooSQoE-III/) and [AVT-VQDB-UHD-1](https://avtshare01.rz.tu-ilmenau.de/avt-vqdb-uhd-1/). Waterloo follows recorded representation choices. AVT assembles matched timestamps over independently decoded published representations. For the supplemental [DAVIS 2017](https://davischallenge.org/) comparisons, AVC keeps 208×208 with a within-GOP QP 35 to 23 recovery. HEVC switches from 104×104 to 208×208 alongside encoder QP 33 to 26. DAVIS references are 416×416 source crops; scoring excludes 16 display pixels along each edge.
- Controlled fixed-grid and full-stream work uses public source collections including [YouTube UGC](https://media.withyoutube.com/), [Mixkit](https://mixkit.co/free-stock-video/), and [Zenodo record 10663664](https://zenodo.org/records/10663664).

