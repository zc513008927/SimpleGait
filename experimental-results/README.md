# CSCZED experiment logs

[Download all 40 logs](CSCZED-logs.zip) · [Browse the index](index.csv) · [SHA-256 checksum](SHA256SUMS)

This archive contains 40 training and evaluation logs across nine folders. The index reports the last recorded Rank-1 percentages for each file, including Head, Tail and HTHM. It preserves the precision printed by the training process. Earlier evaluations, warnings and interruptions remain in the logs.

## Reading the index

- `file` is relative to the extracted `CSCZED-logs/` folder. Folder names retain their original spelling, including `abaltion studies`.
- `model_last_logged`, `save_name_last_logged` and `last_logged_iteration` come from the text. Missing fields are blank. The last training iteration alone cannot identify the checkpoint used for evaluation.
- `HTHM_entries` counts recorded HTHM summaries. The index uses the last summary in each file. It does not select the highest score.
- `DE` is the condition called DK in the manuscript. `progress_total` is the denominator displayed by the evaluation progress bar. It does not establish the exact identities, unique sequence count or probe and gallery membership.

## Coverage and limitations

- 38 logs show a progress total of 16,277. The two skeleton logs in `ske/` show 16,303. Check the sequence lists and evaluator version before comparing runs. These archived logs alone cannot establish that every run used the same complete test split or the current evaluator.
- `ske/msgg.txt` includes an interruption and later training and evaluation output. `pars/3_parsinggait.log` begins at iteration 4,100. The model header in `sgso/Simplegait_cat_0.6_0.9_8-14.txt` is incomplete.
- The SGSO CAT runs with expansion 2–8 and length ratios 0.6–0.9 and 0.9–1.2 share a recorded save name. Their dataset paths differ. A checkpoint filename alone cannot distinguish these runs.
- This snapshot covers CSCZED only. It contains no SUSTech1K PGMI or matched scarcity-control results. The archive preserves existing runs. No experiments were rerun while packaging it.

## Integrity

Machine-specific path prefixes, the shell username and hostname were replaced with placeholders such as `<PROJECT>`, `<DATA>`, `<ENV>`, `<BUILD>`, `<USER>` and `<HOST>`. Recorded iteration and Rank-1 lines were checked against the source logs. The archive includes no raw gait recordings or model weights.

The `public_sha256` column verifies the extracted files. The `source_sha256` column identifies the original local bytes before redaction. The two hashes may differ. To verify all public files, run this Python snippet from the extracted folder containing `index.csv`.

```python
import csv
import hashlib
from pathlib import Path

with Path("index.csv").open(encoding="utf-8", newline="") as stream:
    rows = list(csv.DictReader(stream))
for row in rows:
    data = Path(row["file"]).read_bytes()
    if hashlib.sha256(data).hexdigest() != row["public_sha256"]:
        raise ValueError(row["file"])
print(f"Verified {len(rows)} log files")
```
