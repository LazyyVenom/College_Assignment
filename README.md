# CV Assignment: Inter-Frame Shift Measurement

Measures translational displacement between consecutive video frames using dual methods, then validates accuracy through cross-method agreement.

## Setup

```bash
uv sync
```

## Usage

1. Place your 5-second movement video in `input/` (e.g., `input/clip.mp4`)
2. Run:

```bash
uv run python main.py input/clip.mp4
```

3. Check `output/` for results:
   - `shift_plot.png` — shift magnitude per frame (both methods)
   - `variance_plot.png` — per-frame pixel intensity variance
   - `combined_plot.png` — both plots combined (for PPT)
   - `results.txt` — accuracy metrics report

## Approach

### Shift Measurement

Two independent methods measure the translational displacement between consecutive frames:

**Phase Correlation (Primary)** — operates in the frequency domain via the cross-power spectrum. Directly yields sub-pixel (dx, dy) translation vectors. No parameter tuning required.

**ORB Feature Matching (Validation)** — detects ORB keypoints in each frame pair, matches them with BFMatcher (Hamming distance + Lowe's ratio test), then estimates a partial affine transform via RANSAC. The translation component (dx, dy) is extracted from the affine matrix.

### Variance

Per-frame pixel intensity variance (`np.var(frame)`) captures changes in scene content/lighting across the video.

### 95% Accuracy Justification

Four metrics validate measurement accuracy:

1. **Cross-method agreement** — percentage of frame pairs where `|shift_phase - shift_orb|` falls within 5% of the larger value. Target: ≥ 95%.
2. **95% Confidence Interval** — `mean ± 1.96 × (std / √n)` on the phase correlation shift series.
3. **RMSE** — root mean squared error between the two shift series.
4. **Pearson correlation** — linear correlation between phase and ORB shift series. Target: r > 0.95.

Using two fundamentally different domains (frequency vs spatial) for the same measurement provides strong evidence of accuracy — if both methods agree, the measurement is reliable.
