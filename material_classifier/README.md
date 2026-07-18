# Material Classifier — Standalone Image Classification Program

A separate, standalone program: feed it an image file, and it identifies
every object in the image and classifies each one as **plastic**, **metal**,
**glass**, or **paper_cardboard** — the same four categories the rest of
this project sorts into (see `config/settings.py:CLASS_TO_BIN`) — along
with a confidence score for each classification.

```bash
python material_classifier/classify_image_cli.py --image photo.jpg --output annotated.png
```

```
Found 4 object(s) in photo.jpg:

  [0] metal            confidence= 53.4%  bbox=(145, 90, 256, 311)
       (plastic= 7.4%  metal=53.4%  glass= 4.9%  paper_cardboard=34.3%)
  [1] glass            confidence= 57.8%  bbox=(510, 107, 602, 294)
       (plastic= 9.9%  metal= 9.0%  glass=57.8%  paper_cardboard=23.3%)
  ...
```

## Why this exists as a separate program

The main project's `perception/classification.py` also does object
classification, but it's a thin wrapper around a YOLO model that needs a
checkpoint fine-tuned on real photos — which doesn't exist yet (see that
module's docstring, and Section 5.1 of the report). This package is a
**complete, working, standalone alternative**: a transparent color/texture/
shape heuristic classifier that runs today, on real image files, with no
trained weights, no GPU, and no network access — while still being able to
plug in a real trained YOLO checkpoint later via the same interface (see
"Two backends" below).

## How it works

```
image file
    |
    v
segmentation.py      - finds candidate object regions (background-color-
    |                   distance thresholding + contour extraction)
    v
features.py          - extracts color, texture, and shape features for
    |                   each region (mean hue/saturation/brightness,
    |                   brightness variance, edge density, specular-
    |                   highlight ratio, dark-pixel ratio, shape descriptors)
    v
classifier.py         - scores each region against all four material
    |                   classes using a linear model (fit by
    |                   train_classifier.py, see below) over the same
    |                   physically-motivated features, then softmaxes the
    |                   four scores into a confidence distribution
    v
pipeline.py            - ties the above into one classify_image() call
visualize.py            - draws bounding boxes + labels + confidence
classify_image_cli.py  - the command-line program
```

### The classification reasoning, in brief

| Class | Key signal |
|---|---|
| **Metal** | Bright, low-saturation (gray/silver), a sharp specular highlight, smooth (low edge density), and — critically — *uniform* brightness (low brightness variance), which is what separates it from glass. |
| **Glass** | Transparency and refraction produce *both* a bright highlight and a darker refracted region in the same object, so glass is identified by high brightness **variance**, not by being bright or dark on its own. |
| **Plastic** | High color saturation — consumer plastics are usually vividly dyed, which is the strongest single cue separating them from the more "natural"/muted coloring of metal, glass, and cardboard. |
| **Paper/Cardboard** | Low saturation like metal/glass, but distinguished by *high edge density* from visible fiber and corrugation texture, and a duller (non-reflective) surface. |

Full reasoning for every weight is documented in `classifier.py`'s module
docstring.

## Two backends

- **`classical` (default)** — the heuristic pipeline described above.
  Needs only `numpy` and `opencv-contrib-python`. This is what actually
  runs right now.
- **`yolo`** — `yolo_backend.py`, a thin wrapper around a YOLO model
  fine-tuned directly on these four classes. Requires `ultralytics` and a
  trained checkpoint (see the main project's `train/train_classifier.py`
  and README for the general fine-tuning workflow; the same approach
  applies here with these four classes as the label set). Like the rest
  of this project, the model is loaded lazily so importing this module
  never fails just because `ultralytics` isn't installed.

```bash
python material_classifier/classify_image_cli.py --image photo.jpg --backend yolo --weights weights/material_yolo.pt
```

Both backends return the same `DetectedObject` shape, so calling code
doesn't need to change when swapping one for the other.

## Validating the classical backend

`synthetic_images.py` generates controlled test images with known ground
truth, deliberately built to express the physical properties the
classifier looks for (e.g. a gray cylinder with a specular streak for
"metal"; a fibrous brown rectangle for "cardboard"). This is the same role
`simulation/scenario_generator.py` plays for the rest of the project:
letting a heuristic system be tested and calibrated without an external
dataset. Run the test suite to see it in action:

```bash
pytest material_classifier/tests/ -v
```

14 tests cover feature extraction, classifier accuracy (95%+ required
across 15 randomized synthetic seeds, currently 100%), segmentation, and
the full end-to-end pipeline. (`pytest` isn't installed in every
environment this project runs in; the same assertions can be run as plain
Python without it if needed.)

## Training / retraining the classifier

`classifier.py`'s scoring weights are *fit*, not hand-picked: a
multinomial logistic regression (softmax) over the 12 features in
`features.py`, trained by `train_classifier.py`. It draws on two sources:

1. `synthetic_images.py`'s four generators (many seeds, plus hue-varied
   plastic bottles) — a broad, cheap prior over "clean" per-class
   appearance.
2. `training_data.py` — hand-labeled crops from real photographs. This
   is what actually matters for real-world accuracy: an earlier version
   of this classifier, calibrated only against synthetic images (no real
   photos existed yet), scored 100% on synthetic validation but defaulted
   almost everything to `paper_cardboard` on real photos. Real-sourced
   samples are weighted much more heavily than synthetic ones in the loss
   for exactly that reason.

To add more real training data: pick a photo, note the pixel bounding box
around a single object, add an entry to `TRAINING_CROPS` in
`training_data.py` with its true material label, then:

```bash
python material_classifier/train_classifier.py
```

This regenerates `trained_weights.py` (auto-generated, do not hand-edit),
which `classifier.py` imports. No network access or GPU needed either to
train or to run — everything stays plain NumPy/OpenCV.

## Known limitations

This is a transparent linear model, not a deep/black-box classifier, and
has the limitations you'd expect from that:

- **Uncolored (white/clear) plastic is genuinely ambiguous against metal**
  using color alone — both are low-saturation and bright. A real trained
  deep model would pick up on texture/shape/label cues a color histogram
  can't see. This is an honest limitation, not a bug.
- **Clear glass against a light background is genuinely hard**: glass's
  defining signal is a bright highlight *and* a darker refracted region in
  the same object, but a clear bottle photographed against a bright white
  backdrop often doesn't show much of that darker region, and gets pulled
  toward metal's "bright and uniform" profile instead. Observed directly
  on real photos (input3.jpeg's jug, test_input.jpeg's bottle) even after
  retraining on real data — more labeled real glass examples, or a real
  trained detector, would help more than further weight tuning.
- **Transparent objects (glass) can segment smaller than their true
  silhouette** if large parts of the object are low-contrast against the
  background — a well-known hard problem in computer vision generally,
  not specific to this implementation.
- **Mainly assumes a reasonably uniform background**, same as the rest of
  this project's camera setup (see Section 5.9 of the report). When a
  photo has no visible background at all — e.g. an overhead shot of a
  mixed bin filling the whole frame (input2.jpg) — the normal background-
  subtraction path in `segmentation.py` collapses into one region
  covering the whole frame, which is useless. `segment_objects()` detects
  that case and falls back to `_segment_by_color_clustering()`: mean-shift
  filtering + k-means color clustering + connected components, which
  separates objects by color instead of background contrast (input2.jpg
  goes from 1 useless region to ~30 real ones this way). It's noisier than
  the normal path and still merges same-colored touching objects (two
  adjacent gold cans, say) into one region — there's no free lunch without
  a background reference — but it's a large improvement over one blob.

## CLI reference

```
--image PATH                 Input image file (required)
--output PATH                 Save an annotated copy (boxes + labels + confidence)
--json PATH                   Save detection results as JSON
--min-area N                  Minimum region size in pixels (default 400)
--min-confidence F             Drop detections below this confidence, 0-1 (default 0.0)
--backend {classical,yolo}    Which classifier to use (default classical)
--weights PATH                 Fine-tuned checkpoint path (required for --backend yolo)
```
