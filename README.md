# How much worse does a symbol detector get on a photo of a drawing?

On the 12 real drawings of OPEN100, mAP@0.5 falls from `__` on the clean image to `__` on a phone
photo of the printed sheet. Straightening the photo and training with photo-like distortions
brings it back to `__`.

`__` marks a result that does not exist yet.

## The same drawing, clean and photographed

`__`

## The four measurements

<!-- measurements -->
| Measurement | mAP@0.5 (range) | Drop from clean (range) | Precision | Recall |
| --- | --- | --- | --- | --- |
| 1. Clean drawing | 0.953 (0.921 to 0.975) |  | 0.863 | 0.965 |
| 2. Photo as taken | `__` | `__` | `__` | `__` |
| 3. Photo straightened | `__` | `__` | `__` | `__` |
| 4. Straightened, detector trained with photo-like distortions | `__` | `__` | `__` | `__` |
<!-- end measurements -->

All four use the same 12 drawings. Each drawing is only ever shown to a detector that trained on
neither the drawing nor any photo of it (three folds, 8 drawings to train on and 4 to test).
The score is the mean over the six classes with at least 20 examples. Pumps are left out of it,
because there are only 16. Precision and recall are for detections with a score of 0.5 or more.

The ranges are the middle 95% of 1000 rounds in which whole drawings are drawn at random, with
all their photos. Symbols on one sheet look alike, so resampling single symbols would give ranges
that are too narrow.

### mAP@0.5 per photo type

<!-- types -->
| Photo type | 2. Photo as taken | 3. Photo straightened | 4. Straightened, retrained |
| --- | --- | --- | --- |
| flat | `__` | `__` | `__` |
| angle | `__` | `__` | `__` |
| shadow | `__` | `__` | `__` |
| far | `__` | `__` | `__` |
| folded | `__` | `__` | `__` |
<!-- end types -->

### AP@0.5 per class

<!-- classes -->
| Class | Symbols | 1. Clean | 2. Photo | 3. Straightened | 4. Retrained |
| --- | --- | --- | --- | --- | --- |
| instrumentation | 350 | 0.989 | `__` | `__` | `__` |
| inlet/outlet | 96 | 0.980 | `__` | `__` | `__` |
| arrow | 451 | 0.977 | `__` | `__` | `__` |
| valve | 257 | 0.977 | `__` | `__` | `__` |
| tank | 35 | 0.919 | `__` | `__` | `__` |
| general | 234 | 0.876 | `__` | `__` | `__` |
<!-- end classes -->

## Reproduce

```
pip install -e .
python scripts/reproduce.py
```

This scores the saved detections again and rewrites the tables above. It needs no GPU and
downloads about 7 MB. To make the detections yourself:

| Step | Command | Where |
|---|---|---|
| Get the training data | `scripts/kaggle_push.py prepare_data` | Kaggle, no GPU |
| Train | `scripts/kaggle_push.py train`, also with `--photo-like` | Kaggle, free GPU |
| Print sheets with markers | `scripts/make_print_sheets.py` | laptop |
| Take the photos | [photo guide](docs/photo_guide.md) | |
| Strip metadata, move the labels | `scripts/import_photos.py`, `scripts/transfer_labels.py` | laptop |
| Check 100 boxes by eye | `scripts/check_labels.py` | laptop |
| Straighten | `scripts/straighten_photos.py` | laptop |
| Find symbols | `scripts/kaggle_upload.py`, `scripts/kaggle_push.py predict_photos` | Kaggle, free GPU |
| Pack the photo set with its card | `scripts/pack_photos.py` | laptop |

## How the photos got their labels

Every sheet was printed with 16 ArUco markers around the drawing. The markers in a photo give the
homography from the drawing to the photo, and that moves every labelled box onto the photo. A
folded sheet gets one homography for each half.

- **Leftover error:** each marker is predicted from the other 15. The worst error is `__` mm on
  paper, and the median photo has `__` mm ([every photo](results/transfer_error.csv)).
- **Checked by a person:** `__` of 100 random boxes were accepted.
- **The detector never sees the markers.** They are painted over first. Straightening uses the
  edges of the page, because a drawing on a real site has no markers.

## Reading tags

100 instrument tags were typed by hand and read by machine with RapidOCR. The reader is told where
each symbol is, so this measures reading only. Read exactly right: `__` on the clean drawings and
`__` on the photos.

## The detector

A Faster R-CNN with a ResNet-50 from torchvision, started from COCO weights. It is ordinary on
purpose. Sheets are cut into overlapping windows. Half of the training windows come from the 8
real drawings and half from generated ones in the same dataset.

- **Weights:** all six detectors are
  [on Kaggle](https://www.kaggle.com/datasets/sriyansh28/drawing-photos-weights), with an
  [example notebook](https://www.kaggle.com/code/sriyansh28/find-symbols-on-an-engineering-drawing).
- **Licence:** Ultralytics YOLO is AGPL-3.0, which would have covered this repo too. torchvision
  is BSD-3, so the code here can be MIT.
- **Run tracking:** plain [CSV files](results/training), not MLflow. Six runs need no server, and
  a CSV shows up in the git history.
- **On a laptop CPU:** exported to ONNX it takes 2.16 s per window, against 3.77 s in PyTorch. A
  sheet has 36 windows ([timings](results/onnx.csv)). Both found the same symbols in the 6 windows
  of drawing 5 that I compared.

## What others did before, and what this adds

- [PID2Graph](https://zenodo.org/records/14803338) ([paper](https://arxiv.org/abs/2411.13929))
  published the drawings and labels used here, and a model that reads whole drawings as graphs.
- [PID-Digitizer](https://github.com/Sent-hen/PID-Digitizer) turns drawings into graphs and tests
  how that holds up when clean images are degraded by software.
- [cad-ingest](https://github.com/weyer-data-engineering/cad-ingest) turns photos and scans into
  CAD files. Its published benchmark uses simulated photos. It says it was also checked on real
  documents, which it can't publish.
- [pid-digitizer](https://github.com/Bryan-0517/pid-digitizer), a different project with almost the
  same name, runs an AI model on a few phone photos of control-room screens. The photos have no
  symbol boxes and no licence.
- [CGHD](https://zenodo.org/records/17469897) ([paper](https://arxiv.org/abs/2107.10373)) is a large
  labelled set of hand-drawn electrical circuits, most of them photographed. It is CC BY 4.0. It
  has no P&IDs, and no clean version of each drawing to compare with.

I found no public set of phone photos of P&IDs with labelled symbols as of 29 December 2026. This
repo adds a small one: 60 phone photos of 12 real drawings with checked labels.

## Photos from the web

I also looked for openly licensed photos of such drawings: on Wikimedia Commons, Flickr, Kaggle,
Hugging Face, Zenodo, Roboflow and GitHub. Apart from the sets named above, I found ten single
pictures: nine photos of related drawings, such as water and hydraulic schematics, and one scan of
a printed P&ID. They are in [photos/web](photos/web), each with its
[source and licence](photos/web/sources.csv).

![Ten openly licensed pictures of drawings](docs/web_photos.jpg)

**Nothing in the tables above comes from them.** They have no labels and no clean version to
compare with.

## What this does not show

- **12 drawings from one project is a small test.** They share one drawing style. Another
  company's drawings could give quite different numbers.
- **One phone and one printer** were used, by one person. Phone: `__`. Photos of a screen instead
  of paper: `__`.
- **The clean score is high partly because of that shared style.** The detector trained on 8
  drawings from the same project.
- **Some labels are debatable.** On drawing 5 the dataset calls the FE flow meters `pump` and the
  real pumps `tank`. I kept the labels as published.
- **A4 only.** Real sheets are often A1 or A3, with more detail in one photo.

## Licence and credit

Code: [MIT](LICENSE). Drawings, photos and every picture made from them:
[CC BY-SA 4.0](LICENSE-IMAGES.md). The drawings are from PID2Graph by Jan Marius Stürmer, Marius
Graumann and Tobias Koch (DLR), and originally from [OPEN100](https://www.open-100.com/) by the
Energy Impact Center.
