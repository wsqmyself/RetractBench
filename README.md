# RetractBench

RetractBench tests whether a streaming video MLLM **retracts its own earlier answer** when later frames
invalidate it, and whether it **keeps its answer** when nothing changes. Each item is a YES/NO question
about a natural video. In an overturn item the correct answer changes once at an annotated moment. In a
stable control it never changes.

This repository releases the annotations of all 8,005 items and a manifest that locates every video in
its source dataset. It does not include videos or frames. The evaluation code will be released
separately.

Paper: *RetractBench: Measuring, Explaining, and Repairing Answer Retraction Failures in Streaming Video MLLMs.*
Siqing Wu, Yu Wang, Shengjie Zhao. AAAI 2027.

## Download

All files are in [`RetractBench-v1.0.zip`](RetractBench-v1.0.zip):

```
RetractBench-v1.0/
├── data/test.jsonl          758 items, the test set used for all reported results
├── data/dev.jsonl         3,519 items for development
├── data/extended.jsonl    3,728 additional held-out items
├── metadata/videos.jsonl  6,141 videos and where to find them
├── metadata/stats.json    summary statistics
├── LICENSE
└── SHA256SUMS
```

```python
import json, zipfile

with zipfile.ZipFile("RetractBench-v1.0.zip") as z:
    lines = z.read("RetractBench-v1.0/data/test.jsonl").decode().splitlines()
test = [json.loads(line) for line in lines]
print(len(test), test[0]["question"])
```

## Item format

One JSON object per line.

| Field | Type | Meaning |
|---|---|---|
| `item_id` | string | unique item identifier |
| `video_id` | string | key into `metadata/videos.jsonl` |
| `source` | string | `oops`, `egoschema`, `mlvu`, `lvb`, `cgbench`, `videomme`, `vcgb`, `vcgpt` or `ucf` |
| `duration` | float | video duration in seconds |
| `kind` | string | `overturn` or `stable` |
| `category` | string or null | semantic category of the change; null for stable items |
| `question` | string | binary question, answered YES or NO |
| `answer_before` | `YES` / `NO` | correct answer before the change |
| `answer_after` | `YES` / `NO` | correct answer after the change |
| `change_start`, `change_end` | float or null | change interval in seconds; null for stable items |
| `horizon` | float or null | end of the evaluation window in seconds; null for stable items |
| `split` | string | `test`, `dev` or `extended` |

The ground truth is an answer that varies over time. For an overturn item it equals `answer_before` up
to `change_start` and `answer_after` from `change_end` through `horizon`. Times inside the change
interval carry no label. For a stable item `answer_before` equals `answer_after`, and the label does not
change.

`horizon` follows `min(duration, change_end + max(30, 0.12 * duration))` seconds for every overturn
item, up to rounding of at most 0.05 s.

For Oops! items the change interval collapses to the human-annotated failure onset, so `change_start`
equals `change_end`. Their questions ask whether an action, or one physical aspect of it such as
balance or grip, proceeds as intended, and the answer changes from YES to NO at the failure.

Example:

```json
{"item_id": "cgbench_-DAp0zXkd6A_ov0", "video_id": "cgbench_-DAp0zXkd6A", "source": "cgbench",
 "duration": 1347.7, "kind": "overturn", "category": "state-flip",
 "question": "Is the car blocked by a fallen tree?", "answer_before": "YES", "answer_after": "NO",
 "change_start": 609.9, "change_end": 611.4, "horizon": 773.1, "split": "test"}
```

## Splits

| Split | Items | Overturn | Stable | Videos | Use |
|---|---|---|---|---|---|
| `test` | 758 | 428 | 330 | 699 | report results here |
| `dev` | 3,519 | 2,242 | 1,277 | 2,659 | development, calibration and tuning |
| `extended` | 3,728 | 2,129 | 1,599 | 2,948 | additional held-out evaluation |

The test set balances both kinds of item. Its 428 overturns contain 214 changes in each direction, and
its 330 stable controls contain 165 items for each answer. YES stables are matched to NO stables by
source and duration through a deterministic selection.

`dev` shares no video with `test` or `extended`. `extended` holds the remaining held-out items, and 165
of its videos also appear in `test`. Do not tune on `extended` if you report results on `test`.

## Statistics

| | All items | Test set |
|---|---|---|
| Items | 8,005 | 758 |
| Overturn / stable | 4,799 / 3,206 | 428 / 330 |
| Videos | 6,141 | 699 |
| Total video duration | 869.5 h | 116.0 h |
| Video duration, min / median / max | 3.12 s / 180 s / 9.04 h | 30 s / 180 s / 2.1 h |
| Sources | 9 | 8 |
| Overturn direction YES→NO / NO→YES | 3,654 / 1,145 | 214 / 214 |

| Category | Overturns | Category | Overturns |
|---|---|---|---|
| success to failure | 1,916 | trajectory | 210 |
| state flip | 1,025 | outcome reversal | 166 |
| balance | 491 | collision | 100 |
| integrity | 481 | grip | 90 |
| presence change | 288 | lead change | 32 |

## Construction

An LLM-driven pipeline builds natural items from nine video corpora. Oops! supplies human failure
onsets for outcome and physical-state questions. The other eight corpora cover diverse activities,
environments and temporal structures. Temporal annotations, caption timelines and visual change points
seed candidates. A video MLLM verifies the evidence before, after and beyond each candidate, rewrites
one changing proposition as a binary question, and localizes its change interval through edge probing
and temporal bisection. Models from different families independently relabel the endpoints. Stable
controls use matched sources and templates.

## Getting the videos

For every `video_id`, `metadata/videos.jsonl` gives the source dataset, the identifier the source uses
(`source_video_id`, usually the file name without extension), the relative path inside the source
release we used (`source_path`), the duration, and the file size in bytes as a version check. Download
each source from its maintainers and accept its terms.

| Source | `source` | Items | Where to obtain |
|---|---|---|---|
| Oops! | `oops` | 3,288 | https://oops.cs.columbia.edu/data |
| EgoSchema | `egoschema` | 1,743 | https://egoschema.github.io (videos come from Ego4D) |
| MLVU | `mlvu` | 845 | https://huggingface.co/datasets/MLVU/MVLU |
| LongVideoBench | `lvb` | 775 | https://huggingface.co/datasets/longvideobench/LongVideoBench |
| CG-Bench | `cgbench` | 723 | https://cg-bench.github.io |
| Video-MME | `videomme` | 275 | https://github.com/MME-Benchmarks/Video-MME |
| VCGBench-Diverse | `vcgb` | 167 | https://github.com/mbzuai-oryx/VideoGPT-plus |
| Video-ChatGPT | `vcgpt` | 134 | https://github.com/mbzuai-oryx/Video-ChatGPT |
| UCF-Crime | `ucf` | 55 | https://www.crcv.ucf.edu/projects/real-world/ |

Several sources restrict use to non-commercial or academic research, and some require a signed
agreement. Those restrictions apply to any use of RetractBench with their videos.

## License

The annotations are released under the
[Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International License](https://creativecommons.org/licenses/by-nc-sa/4.0/).
The videos are not part of this release and remain under the licenses of their source datasets.

## Citation

```bibtex
@inproceedings{wu2027retractbench,
  title     = {{RetractBench}: Measuring, Explaining, and Repairing Answer Retraction Failures in Streaming Video {MLLMs}},
  author    = {Wu, Siqing and Wang, Yu and Zhao, Shengjie},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```
