# How much worse does a symbol detector get on a photo of a drawing?

<!-- finding -->
On 12 real P&ID drawings, mAP@0.5 goes from 0.953 on the clean image to 0.664 on a
simulated photo, and back to 0.932 when the photo is straightened and the detector was
trained with photo-like distortions.
<!-- end finding -->

**The photos are simulated, not real.** A script turns each drawing into a printed sheet and views
it through a made-up phone camera. I looked for real phone photos of P&IDs with labels and
[found none](#photos-from-the-web), and I have not taken any myself. The scripts for real photos
are here and tested, but no result on a real photo exists yet.

## The same drawing, clean and as a simulated photo

| Clean | Simulated photo, taken at an angle |
|---|---|
| ![Drawing 5 with the symbols found](docs/demo/5_clean.jpg) | ![The same drawing as a simulated photo](docs/drawing_5_angle.jpg) |

Each box is a symbol the detector found. It never trained on this drawing. Photos taken at an angle
are among the hardest here. **[The demo page](https://sriyansh-28.github.io/drawing-photos/)** has
all 60 photos and a slider to compare them with the clean drawings.

## The four measurements

<!-- measurements -->
| Measurement | mAP@0.5 (range) | Drop from clean (range) | Precision | Recall |
| --- | --- | --- | --- | --- |
| 1. Clean drawing | 0.953 (0.921 to 0.975) |  | 0.863 | 0.965 |
| 2. Simulated photo as taken | 0.664 (0.625 to 0.706) | 0.289 (0.259 to 0.312) | 0.843 | 0.597 |
| 3. Simulated photo straightened | 0.778 (0.744 to 0.809) | 0.175 (0.147 to 0.198) | 0.844 | 0.730 |
| 4. Straightened, detector trained with photo-like distortions | 0.932 (0.895 to 0.955) | 0.021 (0.011 to 0.034) | 0.837 | 0.933 |
<!-- end measurements -->

All four use the same 12 drawings, with 5 simulated photos of each. A drawing is only ever shown to
a detector that trained on neither the drawing nor any photo of it (three folds, 8 drawings to train
on and 4 to test).
The score is the mean over the six classes with at least 20 examples. Pumps are left out of it,
because there are only 16. Precision and recall are for detections with a score of 0.5 or more.

The ranges are the middle 95% of 1000 rounds in which whole drawings are drawn at random, with
all their photos. Symbols on one sheet look alike, so resampling single symbols would give ranges
that are too narrow.

### mAP@0.5 per photo type

<!-- types -->
| Photo type | 2. Simulated photo as taken | 3. Simulated photo straightened | 4. Straightened, retrained |
| --- | --- | --- | --- |
| flat | 0.823 | 0.870 | 0.942 |
| angle | 0.441 | 0.652 | 0.920 |
| shadow | 0.829 | 0.845 | 0.929 |
| far | 0.390 | 0.611 | 0.922 |
| folded | 0.865 | 0.900 | 0.942 |
<!-- end types -->

Distance and angle do the most damage, most likely because small symbols are left with few pixels.
A shadow or a fold matters much less. Straightening alone wins back part of the loss, and retraining
most of it.

### AP@0.5 per class

<!-- classes -->
| Class | Symbols | 1. Clean | 2. Simulated photo | 3. Straightened | 4. Retrained |
| --- | --- | --- | --- | --- | --- |
| instrumentation | 350 | 0.989 | 0.808 | 0.964 | 0.977 |
| inlet/outlet | 96 | 0.980 | 0.908 | 0.954 | 0.979 |
| arrow | 451 | 0.977 | 0.613 | 0.835 | 0.966 |
| valve | 257 | 0.977 | 0.552 | 0.671 | 0.967 |
| tank | 35 | 0.919 | 0.815 | 0.833 | 0.885 |
| general | 234 | 0.876 | 0.290 | 0.411 | 0.818 |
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
| Make the simulated photos | `scripts/simulate_photos.py` | laptop |
| Move the labels onto them | `scripts/transfer_labels.py --set simulated` | laptop |
| Straighten | `scripts/straighten_photos.py --set simulated` | laptop |
| Find symbols | `scripts/kaggle_push.py predict_photos --simulated` | Kaggle, free GPU |

The saved detections on the simulated photos were made with the same `scripts/predict.py` on an
NVIDIA H100, because the queue for Kaggle's free GPUs was long that day.

For real photos, the steps before straightening are different, and `--set simulated` is left out:

| Step | Command |
|---|---|
| Print sheets with markers | `scripts/make_print_sheets.py` |
| Take the photos | [photo guide](docs/photo_guide.md) |
| Strip metadata, move the labels | `scripts/import_photos.py`, `scripts/transfer_labels.py` |
| Check 100 boxes by eye | `scripts/check_labels.py` |
| Pack the photo set with its card | `scripts/pack_photos.py` |

## How the photos got their labels

Every sheet has 16 ArUco markers around the drawing. The markers in a photo give the homography
from the drawing to the photo, and that moves every labelled box onto the photo. A folded sheet
gets one homography for each half. The simulated photos go through the same steps as real ones
would.

<!-- transfer -->
- **Leftover error:** each marker is predicted from the others. The worst marker of all 60 photos
  is off by 0.135 mm on paper (`01_angle`). In half of the photos the worst marker is off by
  0.068 mm or less ([every photo](results/simulated/transfer_error.csv)).
- **Error of the boxes:** the simulator knows where every box really is. The worst moved box still
  overlaps its true place with an IoU of 0.813.
<!-- end transfer -->
- **Not checked by a person.** Real photos need that check, because nobody knows the true places.
- **The detector never sees the markers.** They are painted over first. Straightening uses the
  edges of the page, because a drawing on a real site has no markers.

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
repo does not fill that gap yet. It adds the clean baseline, a test on simulated photos of the 12
real drawings, and the tools to repeat it with real ones.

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

- **It says nothing certain about real photos.** The camera, the paper and the light are
  [my assumptions](drawing_photos/simulate.py). There is no crumpled paper, no glare, no smudged
  print, no motion blur, and no phone software that sharpens the picture.
- **Measurement 4 is likely too kind.** The detector trained on distortions made by software, and
  the test photos are made by software too, by the same author. The two are separate code, but they
  share ideas such as blur, tilt and shadow.
- **12 drawings from one project is a small test.** They share one drawing style. Another
  company's drawings could give quite different numbers.
- **The clean score is high partly because of that shared style.** The detector trained on 8
  drawings from the same project.
- **Some labels are debatable.** On drawing 5 the dataset calls the FE flow meters `pump` and the
  real pumps `tank`. I kept the labels as published.
- **A4 only.** Real sheets are often A1 or A3, with more detail in one photo.
- **Reading the tags is not measured.** The script is there (`scripts/read_tags.py`), but it needs
  about 100 tags typed by a person to compare with.

## Licence and credit

Code: [MIT](LICENSE). Drawings, photos and every picture made from them:
[CC BY-SA 4.0](LICENSE-IMAGES.md). The drawings are from PID2Graph by Jan Marius Stürmer, Marius
Graumann and Tobias Koch (DLR), and originally from [OPEN100](https://www.open-100.com/) by the
Energy Impact Center.
