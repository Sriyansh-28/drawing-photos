---
license: cc-by-sa-4.0
pretty_name: Phone photos of P&ID drawings
task_categories:
- object-detection
size_categories:
- n<1K
tags:
- engineering-drawings
- piping-and-instrumentation-diagram
configs:
- config_name: default
  data_files:
  - split: test
    path:
    - metadata.jsonl
    - photos/*
    - with_markers/*
---

# Phone photos of P&ID drawings

{PHOTOS} real phone photos of {DRAWINGS} piping and instrumentation diagrams, with {SYMBOLS}
labelled symbols. Use them to test how well a symbol detector copes with photos of drawings.

I found no public set of phone photos of P&IDs with labelled symbols as of 29 December 2026.

- **Photo types:** {TYPES}
- **Symbols:** {CLASSES}
- **Phone:** `__`. **Paper or screen:** `__`.

## How the labels were made

Nobody drew these boxes by hand on the photos. Each drawing was printed with 16 markers around
it. The markers show where every point of the drawing landed in the photo, and the labels of the
original drawing were moved there.

- **Leftover error:** each marker was predicted from the others. The largest error of any photo
  is {WORST} mm on paper. It is given for every photo.
- **Checked by a person:** {ACCEPTED} of {CHECKED} random boxes were accepted.

## Columns

| Column | What it is |
| --- | --- |
| `image` | The photo with the markers painted over. Test on this one. |
| `with_markers` | The photo as it was taken, without its metadata |
| `drawing` | Number of the drawing in PID2Graph's OPEN100 part, 0 to 11 |
| `photo_type` | flat, angle, shadow, far or folded |
| `fold` | The fold in which this drawing is tested |
| `worst_marker_error_mm` | Leftover error of the label transfer |
| `objects` | `bbox` is x, y, width, height in pixels. `corners` are the four corners of the moved box. |

**Never split photos of one drawing between training and test.** They show the same symbols.
Split by `drawing`, or use `fold`, which also keeps sheets of the same plant system together.

## Limits

- All drawings come from one project, and one person took the photos with one phone.
- A4 paper only. Real sheets are often A1 or A3.
- Some labels of the original data are debatable. They were kept as published.

## Licence and credit

[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). If you share these photos or
something made from them, give credit and use the same licence.

- Drawings and labels: [PID2Graph](https://zenodo.org/records/14803338) by Jan Marius Stürmer,
  Marius Graumann and Tobias Koch, German Aerospace Center (DLR)
  ([paper](https://arxiv.org/abs/2411.13929)). The drawings are originally from
  [OPEN100](https://www.open-100.com/) by the Energy Impact Center.
- Photos: `__`
- Changes: markers added, printed, photographed, markers painted over, labels moved to the photos.
