# SGSO: Skeleton-Guided Smart Occlusion

The CSCZED experiments use SGSO to augment selected training sequences. An optional SUSTech1K driver shares the frame transform. The SUSTech1K repair experiment uses PGMI.

## File Structure

```text
data augmentation/
├── sgso.py
├── augment_csczed.py
├── augment_sustech1k.py
├── test_sgso.py
└── SGSO_README.md
```

- `sgso.py`: shared SGSO implementation and spatial normalization utilities.
- `test_sgso.py`: synthetic frame checks for the geometry and label rules.
- `augment_csczed.py`: CSCZED-specific sequence selection, loading, augmentation, and saving.
- `augment_sustech1k.py`: SUSTech1K-specific loading, spatial normalization, augmentation, and saving.

## Dependencies

```bash
pip install numpy opencv-python tqdm
```

Use Python 3.10 or later. Run the commands in this guide from the data augmentation directory.

## Geometry and mask updates

The [frame transform](sgso.py) uses integer pixel coordinates after normalization. For each selected CSCZED sequence (one view of a trajectory), the driver samples a length ratio $\alpha$ and a lower expansion $\delta$ once and reuses both across frames. By default it rounds a uniform draw in $[0.9,1.2]$ to one decimal place and draws an integer from 14 through 20 inclusive.

**(1) Shoulder reference and body extent.** Let $y_1,y_2$ be the two shoulder rows and $\mathcal K$ the nonempty set of available knee rows.

$$
y_{\mathrm{sh}}=\left\lfloor\frac{y_1+y_2}{2}\right\rfloor,\qquad H=\max\mathcal K-y_{\mathrm{sh}}.
$$

**(2) Lower row.** Let $h$ be the height of the scaled image canvas.

$$
y_{\mathrm{low}}=\operatorname{clip}\bigl(y_{\mathrm{sh}}+\lfloor\alpha H\rfloor,0,h-1\bigr).
$$

Order the shoulders by horizontal position. Move the left shoulder 4 pixels left and the right shoulder 4 pixels right, keeping their individual rows. For the lower edge, take the leftmost and rightmost nonzero positions of the original parsing map $P$ at $y_{\mathrm{low}}$. If the row is empty, use the two hip $x$-coordinates in ascending order. Expand these endpoints outward by $\delta$ pixels per side, subject to the image bounds. Rasterize the polygon with `cv2.fillPoly` to obtain $M$.

The frame transform returns both input maps unchanged if either shoulder is missing, both knees are missing, $H\leq 0$, or the empty-row fallback lacks either hip. In these cases it also skips the label-2 update.

**(3) Silhouette.** For foreground set $S$, fill the polygon with value 255.

$$
S_{\mathrm{aug}}=S\cup M.
$$

**(4) Parsing.** With the CSCZED defaults, the replacement region $A$ includes the unprotected pixels in $M$ and **all original label-2 pixels, including those outside the polygon**.

$$
A=\{x\in M:P(x)\notin\{3,4,5,6\}\}\cup\{x:P(x)=2\}.
$$

$$
P_{\mathrm{aug}}(x)=
\begin{cases}
11,& x\in A,\\
P(x),& x\notin A.
\end{cases}
$$

Label 11 represents synthetic clothing. The extra label-2 rule only changes the parsing map. For example, a label-2 pixel outside the polygon becomes 11 while the corresponding silhouette pixel keeps its original value.

Run `python test_sgso.py` from this directory to check the equations on synthetic frames. No dataset or GPU is required.

## Spatial Normalization

Before SGSO, the spatial scale is normalized according to the foreground height.

Given a silhouette foreground with vertical extent

```text
foreground_height = y_max - y_min + 1
```

the scale factor is

```text
scale = target_foreground_height / foreground_height
```

The default target foreground height is:

```text
240 pixels
```

The complete image canvas is resized using this scale factor rather than cropping the foreground to a fixed image size.

For example:

```text
original image height     = 280
foreground height         = 200
target foreground height  = 240

scale = 240 / 200 = 1.2
new image height = 280 × 1.2 = 336
```

The image width is scaled by the same factor.

The silhouette, parsing map, and skeleton coordinates are all transformed using the same scale factor:

```text
x' = x × scale
y' = y × scale
```

This keeps the modalities spatially aligned.

Nearest-neighbor interpolation is used for silhouette and parsing maps because they contain discrete labels.

## SGSO Parameters

The CSCZED defaults follow the main SGSO experiment. The auxiliary SUSTech1K driver keeps its original 6–10 px range.

```text
occlusion label        = 11
occlusion ratio range  = [0.9, 1.2]
horizontal expansion   = [14, 20] pixels
upper expansion        = 4 pixels
foreground height      = 240 pixels
```

The occlusion ratio and horizontal expansion are sampled once per sequence and remain fixed across all frames.

The CSCZED driver fixes the upper expansion at 4 pixels. Its command-line arguments control the other values listed above.

## CSCZED

### Dataset-Specific Sampling

For CSCZED, SGSO is applied to selected non-clothing source sequences.

For each eligible subject:

1. Intersect the subject folders with TRAIN_SET and the summer ID range (up to 081). Keep NM, BP, TBP, TP and DK only. DE is the on-disk alias for DK.
2. Three remaining activity types are randomly selected.
3. One trajectory is randomly selected for each selected activity type.
4. All available views of the selected trajectories are augmented.
5. One SGSO parameter pair is sampled for each sequence and kept fixed across its frames.

### Expected CSCZED Input Structure

```text
pose_root/
  <subject>/<type>/<view>/<view>.pkl

silhouette_root/
  <subject>/<type>/<view>/<view>.pkl

parsing_root/
  <subject>/<type>/<view>/<view>.pkl

subject_root/
  <subject>/
```

Each `.pkl` file contains the corresponding sequence.

### Example

```bash
python augment_csczed.py \
  --pose-root /path/to/pose_map \
  --silhouette-root /path/to/silhouettes \
  --parsing-root /path/to/parsing \
  --subject-root /path/to/eligible_subjects \
  --output-silhouette-root /path/to/output/silhouettes \
  --output-parsing-root /path/to/output/parsing
```

## SUSTech1K

This optional SGSO driver is provided for separate experiments. The reported SUSTech1K repair experiment uses PGMI.

### Dataset-Specific Processing

For SUSTech1K:

1. the pose sequence is loaded from the released pose file;
2. silhouette frames are loaded from `Sils_aligned`;
3. parsing frames are loaded from the corresponding parsing directory;
4. the silhouette, parsing map, and skeleton coordinates are normalized using the same foreground-height scale;
5. one SGSO parameter pair is sampled for each sequence;
6. the same parameters are applied to all frames;
7. augmented silhouette and parsing sequences are saved as `.pkl` files.

### Expected SUSTech1K Input Structure

```text
pose_root/
  <subject>/<type>/<view>/03-<view>-Camera-Pose.pkl

silhouette_root/
  <subject>/<type>/<view>/Sils_aligned/<frame files>

parsing_root/
  <subject>/<type>/<view>/<frame files>

reference_root/
  <subject>/<type>/<view>/
```

`reference_root` defines the sequences to be processed.

### Example

```bash
python augment_sustech1k.py \
  --pose-root /path/to/SUSTech1K-Released-pkl \
  --silhouette-root /path/to/SUSTech1K-Released-2023 \
  --parsing-root /path/to/parsing \
  --reference-root /path/to/selected_sequences \
  --output-silhouette-root /path/to/output/silhouettes \
  --output-parsing-root /path/to/output/parsing
```

## Reproducibility

Both dataset-specific scripts support deterministic random sampling:

```bash
--seed 0
```

A deterministic random generator is derived from the global seed and the subject or sequence identifier. This makes subject-level sequence selection, SGSO parameter sampling, and multi-threaded preprocessing reproducible.

The sampled SGSO parameters remain fixed across all frames of one sequence.

## Output

For both datasets, the augmented outputs are saved as sequence-level `.pkl` files.

```text
output_silhouette_root/
  <subject>/<type>/<view>/<view>.pkl

output_parsing_root/
  <subject>/<type>/<view>/<view>.pkl
```

## Notes

- SGSO is used as a training-time augmentation strategy.
- CSCZED and SUSTech1K share the same `skeleton_guided_smart_occlusion` implementation.
- Dataset-specific sampling and preprocessing remain separate.
- SGSO does not modify the recognition network itself.
- The spatial normalization step uses foreground height rather than a fixed whole-image resize, while preserving cross-modal alignment.
