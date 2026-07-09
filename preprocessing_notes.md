# Preprocessing Notes: Making Infarcts More Visible on NCCT

Early ischemic changes on NCCT are low-contrast and easy to miss. Before
building any segmentation model, I compared a few candidate preprocessing
approaches for how well they surface infarcted tissue, using labeled
example cases to compare contrast around the lesion.

## Candidates compared

**Original (baseline)**
Raw grayscale intensity, used as the control every other method is
compared against.

**Window normalization**
Since these aren't raw HU-calibrated volumes, a true CT brain window
(e.g. center/width in Hounsfield units) isn't directly applicable.
Instead, this approach estimates a display-space "brain window" from the
foreground pixel intensity distribution — clipping to a robust percentile
range and rescaling — which removes extreme background/skull influence
and expands subtle soft-tissue contrast. This is the safest general-purpose
baseline: closest to natural anatomical appearance, least likely to
introduce artifacts.

**CLAHE (Contrast Limited Adaptive Histogram Equalization)**
Applies local, tile-wise contrast equalization rather than one global
stretch, with a cap on how much local contrast can be amplified. This
tends to make subtle local gray-white matter differences — exactly the
kind of low-contrast hypodensity an early infarct produces — easier to
see. Risk: it can also amplify noise and over-emphasize skull edges,
sulci, or imaging artifacts if applied too aggressively.

**Unsharp masking**
Mild denoising followed by edge enhancement, sharpening boundaries and
high-frequency detail. Can make gray-white boundaries and sulci more
defined for visual inspection, but early infarcts often aren't
sharp-edged — so this risks emphasizing irrelevant anatomical edges more
than the infarct itself, and can bias a downstream model toward edge
features rather than tissue-density patterns.

**Asymmetry map**
Compares an image to its horizontally flipped counterpart, since many
strokes are unilateral — a genuine infarct often shows up as a localized
left-right intensity difference that's easy to miss when looking at
either hemisphere alone. Useful as an additional cue, but not reliable as
a standalone image: natural anatomical asymmetry, head tilt, off-center
slices, and old lesions can all produce false positives, and bilateral or
midline infarcts won't show up this way at all.

## Comparison approach

For each method, I measured how well it preserved/enhanced contrast
specifically within the labeled lesion region relative to surrounding
tissue, plus a rough asymmetry measure between hemispheres. Window
normalization and CLAHE both performed well as single-image candidates.
Unsharp masking showed higher apparent sharpness but at increased risk of
noise amplification. The asymmetry map showed lower direct contrast on
its own but appeared visually informative as a complementary signal
rather than a replacement image.

## Conclusion: don't pick one, stack them

Rather than choosing a single "best" preprocessing method, the more
useful design is a multi-channel input: window-normalized intensity,
CLAHE-enhanced intensity, and the asymmetry map as three separate
channels, letting a downstream model learn how much weight to give each
cue rather than forcing a single hand-picked representation. Unsharp
masking is treated as exploratory/visual only — not a first choice for
model input, given its noise-amplification risk.

See [`examples/preprocessing_demo.py`](../examples/preprocessing_demo.py)
for a runnable implementation of each technique.
