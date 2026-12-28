# External validation of lightweight chest radiograph detectors

Code and results for *Adversarial Alignment to Pseudo-Domains Does Not Improve External Performance of Lightweight Chest Radiograph Detectors* (Gondalia, Popat, Parekh).

Seven configurations of three compact detectors were trained on VinDr-CXR with three seeds each, then tested on ChestX-Det without adaptation. Training-only adversarial alignment did not improve external accuracy. It also left most of the pseudo-domain information in the features, so the result applies to this setting only.

| Configuration | Name in the code | Internal mAP50 (%) | External mAP50 (%) |
|---|---|---|---|
| EdgeCXR | `edge_erm` | 23.9 | 7.2 |
| EdgeCXR + alignment | `edge_adal` | 23.3 | 6.9 |
| EdgeCXR + intensity augmentation | `edge_style` | 22.3 | 7.6 |
| YOLOv8n | `v8n_scratch` | 24.0 | 7.3 |
| YOLOv8n, COCO | `v8n_erm` | 27.4 | 8.1 |
| YOLOv8n, COCO + alignment | `v8n_adal` | 27.9 | 8.2 |
| YOLO11n, COCO | `v11n_erm` | 28.9 | 7.5 |

Values are means of three seeds. Confidence intervals and all other results are in `results/results.json`.

## Contents

| Path | Purpose |
|---|---|
| `experiment.py` | Data preparation, training, evaluation, bootstrap statistics, INT8 export and latency |
| `followup.py` | Exploratory analysis of finished runs, added after the main results were known; no training |
| `make_figures.py` | Draws Figures 2 and 3 from the results |
| `notebooks/` | The same code as Kaggle notebooks |
| `results/results.json` | All results reported in the article |
| `results/followup.json` | Results of the exploratory analysis; `examples.json` lists the images in Figure 4 |
| `results/vindr_split.csv` | Training, validation and test assignment of each VinDr-CXR image |
| `tests/test_metrics.py` | Checks the scoring code against pycocotools |

Trained weights, training logs and raw detections are attached to the repository's release as `results.zip`.

## Data

No images are distributed here. Obtain them from the original providers and follow their terms:

- VinDr-CXR, VinBigData release: https://www.kaggle.com/competitions/vinbigdata-chest-xray-abnormalities-detection
- ChestX-Det: https://github.com/Deepwise-AILab/ChestX-Det-Dataset (copy used: https://www.kaggle.com/datasets/metformin/chexdet-image-and-annotations)

## Reproducing the results

On Kaggle, import `notebooks/experiment.ipynb`, attach both datasets, choose GPU T4 x2 and turn Internet on. The original run took 8.6 hours. If a session ends early, attach its output and run again; finished models are kept.

Elsewhere:

```bash
pip install -r requirements.txt
export DATA_IN=/path/to/inputs WORK=/path/to/output CACHE=/path/to/cache
python experiment.py check    # tests the setup
python experiment.py          # full run
python followup.py            # needs the finished runs below DATA_IN or WORK
python make_figures.py
```

`DATA_IN` must hold the VinBigData `train.csv` beside its `train/` folder, and the ChestX-Det JSON files with the `train_data/` and `test_data/` image folders. Results can vary slightly between machines.

## Limits

The detectors are research models. They are not accurate enough for clinical use.

## AI assistance

Claude (Anthropic) was used to help write this code. See the Declarations in the article.

## Licence

AGPL-3.0, because the code builds on Ultralytics YOLO, which uses that licence. The datasets have their own terms.
