# SimpleGait preprocessing and reproduction guide

Use **SGSO** to augment selected CSCZED training sequences. Use **PGMI** to repair SUSTech1K silhouettes before GPS generation. These are separate experiments. This guide describes the released implementation and the controls it supports. It does not report new recognition results.

Run the commands from the repository root with Python 3.10 or later. Use a new output directory for each run. Commands below use PowerShell. The Python entry points also work from a Linux shell with equivalent paths.

## 1. Check the preprocessing tools

```powershell
python -m pip install numpy opencv-python tqdm
python "data augmentation/test_preprocessing.py" -v
```

The CPU tests build synthetic masks and poses, run the command-line tools, and check split membership, exact frame matching, output pixels and replacement counts. They do not need either dataset.

## 2. CSCZED training augmentation

[augment_csczed.py](data%20augmentation/augment_csczed.py) reads pose, silhouette and semantic label sequences from separate roots. Each root follows `<id>/<condition>-<trajectory>/<view>/<view>.pkl`. Use trusted pickles only. The three streams must have equal frame counts and share coordinates. The pose array uses COCO joint order with x and y in pixels.

```powershell
python "data augmentation/augment_csczed.py" --partition datasets/CSCZED/CSCZED.json --subject-root data/CSCZED/pose --pose-root data/CSCZED/pose --silhouette-root data/CSCZED/silhouette --parsing-root data/CSCZED/parsing --output-silhouette-root work/sgso/silhouette --output-parsing-root work/sgso/parsing --ratio-min 0.9 --ratio-max 1.2 --expansion-min 14 --expansion-max 20 --seed 0 --workers 4
```

1. The driver intersects the subject folders with `TRAIN_SET` and applies the summer ID cutoff of 081. It samples three distinct conditions among NM, BP, TBP, TP and DK. The on-disk DE label denotes DK. It skips identities with fewer than three eligible conditions.
2. For each sampled condition it chooses one trajectory and keeps every available view. It samples one length ratio and one lower expansion per identity, trajectory and view, then reuses the pair across frames. The ratio is rounded to one decimal by default. Expansion is an integer in the inclusive range.
3. [sgso.py](data%20augmentation/sgso.py) scales the entire canvas, keypoints and parsing map to a silhouette foreground height of 240 pixels. The shoulder line and knee height determine the polygon. Upper expansion is 4 pixels. The silhouette gains the polygon, while labels 3–6 are protected during geometric relabeling. The released implementation also maps label 2 to clothing label 11, including outside the polygon. Check the label convention before using another parser.
4. Output directories contain the augmented sequences only. Keep them separate from the source files. Generate GPS using the corresponding poses and augmented silhouettes, align the paired modalities, and assign distinct sequence keys when adding them to training. Keep the evaluation inputs unchanged.

The [SGSO configuration directory](configs/simplegait/CSCZED/sgso/) includes CAT, LPF and PLUS examples. A YAML file selects a prepared dataset. It does not perform SGSO during training. The [SUSTech1K augmentation driver](data%20augmentation/augment_sustech1k.py) is optional and retains its own defaults.

## 3. SUSTech1K silhouette repair

Use the following layout with identical frame names.

```text
data/SUSTech1K/
  silhouette/<id>/<sequence>/<view>/Sils_aligned/<frame>.png
  GaitParsing/<id>/<sequence>/<view>/<frame>.png
```

Use zero-background parsing maps. For scoring, each mask is aligned independently to 64 × 128 pixels (width × height). For nonempty parsing foreground P, IoP is the number of pixels shared by S and P divided by the number in P. The selected original-resolution image goes to GPS generation. The separate recognition Parsing branch uses CDGNet. An auxiliary GaitParsing copy does not supply that branch.

### Fit a threshold on training identities

[PGMI.py](data%20augmentation/PGMI.py) checks that the training and test identity lists are disjoint. Calibration uses valid training pairs only. The threshold is the lower Tukey fence, `Q25 − 1.5 × (Q75 − Q25)`. The default retains full precision. Check the identity coverage, skipped frames and counts before using the result.

```powershell
$sil = "data/SUSTech1K/silhouette"
$par = "data/SUSTech1K/GaitParsing"
$split = "datasets/SUSTech1K/SUSTech1K.json"
python "data augmentation/PGMI.py" calibrate --partition $split --sil-root $sil --parsing-root $par --calibration work/pgmi/calibration.json --report work/pgmi/training.txt --exact-threshold
python "data augmentation/PGMI.py" apply --partition $split --sil-root $sil --parsing-root $par --calibration work/pgmi/calibration.json --split all --output-space original --output-root work/pgmi/repaired
```

The second command applies the same threshold to both splits. This silhouette-driven route preserves the `Sils_aligned` directory tree. Missing, unreadable or empty parsing references retain the original readable silhouette and are counted in `pgmi_apply_report.json`. The alternatives `--policy original` and `--policy unconditional` omit the calibration argument. Use `--output-space aligned` only if normalized masks are desired.

### Run the matched three-way control

[sustech_replacement.py](data%20augmentation/sustech_replacement.py) uses the fixed threshold **0.7405983211846094** (0.7406 rounded) in selective mode. This script does not load a newly fitted calibration file. Use the same pair of roots for all three runs.

| Mode | Action on an exact readable pair |
| --- | --- |
| `original` | Keep the original silhouette. |
| `unconditional` | Replace it with every nonempty GaitParsing foreground. |
| `selective` | Replace only when IoP is strictly below the fixed threshold. Equality keeps the silhouette. |

An empty parsing mask always retains the original silhouette. No mode uses a condition label. Unlike the silhouette-driven route, this driver enumerates parsing PNGs, skips GEI images and requires a same-name silhouette for each frame. A silhouette with no parsing file is outside this enumeration.

```powershell
foreach ($mode in "original", "unconditional", "selective") {
    python "data augmentation/sustech_replacement.py" --mode $mode -i $par -s $sil -o "work/paired/$mode" -n 4
    if ($LASTEXITCODE -ne 0) { throw "Incomplete run for $mode" }
}
```

Each mode writes `Silhouette/<id>/<sequence>/<view>/<view>-<frame>.png`, an auxiliary `Parsing/` tree and `summary.json`. Compare frame keys and counts across runs before building GPS. Check both input trees for missing frames, since the report covers only enumerated parsing frames. Hold the pose source, recognition parsing source, split, model, seed, training schedule and evaluator fixed when comparing modes.

The [legacy paired entry point](data%20augmentation/pretreatment_parsing_replace_silhouette_with_PGMI.py) supports the selective rule with `-i`, `-s`, `-o` and `--debug-serial`. [parsing2Sils_batch.py](data%20augmentation/parsing2Sils_batch.py) is a standalone binary conversion utility with `--input` and `--output`. It has no original silhouette to retain when parsing is empty.

## 4. OpenGait training and evaluation

Use the [Linux environment definition](configs/opengait-linux.yml) or an existing CUDA-enabled OpenGait environment. Set `data_cfg.dataset_root` to the prepared PKL directory in the selected YAML. SimpleGait expects per-sequence arrays in **T × 2 × H × W** order, with Parsing at channel 0 and GPS or silhouette at channel 1. Check the channel order before training.

```powershell
$env:CUDA_VISIBLE_DEVICES = "0,1"
$env:USE_LIBUV = "0"
$cfg = "configs/simplegait/CSCZED/sgso/SimpleGait_LPF_sgso_0.9_1.2_14-20.yaml"
python -m torch.distributed.run --nproc-per-node=2 --master-addr=127.0.0.1 opengait/main.py --cfgs $cfg --phase train
python -m torch.distributed.run --nproc-per-node=2 --master-addr=127.0.0.1 opengait/main.py --cfgs $cfg --phase test --iter 44000
```

Use one process per visible GPU. The test command requires the corresponding checkpoint. The [matched scarcity control](configs/simplegait/CSCZED/scarcity_control/README.md) uses its own runner and frozen sequence manifests. Its loader defaults to GPS channel 0. Pass `--gps-channel 1` for the SimpleGait channel order above. Run its audit before evaluation. The original inventory recorded 141 missing required test sequences, so a successful offline manifest check alone cannot establish test readiness.

The six `GPSBaseline_*.yaml` files in [variants](configs/simplegait/CSCZED/variants/) are reference configurations. This source snapshot does not contain the corresponding `GPSBaseline` class. The main SimpleGait models and the matched DeepGaitV2 runner are independent of that class.
