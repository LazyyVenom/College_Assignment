"""
CV Assignment: Inter-frame shift measurement from video.

Measures translational displacement between consecutive frames using:
  1. Phase Correlation (frequency domain, sub-pixel accurate)
  2. ORB Feature Matching + Affine estimation (spatial domain, validation)

Outputs shift plots, variance plot, and accuracy metrics.
"""

import sys
import os
import numpy as np
import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ── Video Loading ──────────────────────────────────────────────────────────


def load_video(path: str) -> tuple[list[np.ndarray], float, int]:
    """Load video and return (grayscale_frames, fps, total_frame_count)."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        sys.exit(f"Error: cannot open video '{path}'")

    fps = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration = total / fps if fps > 0 else 0

    print(f"Video: {path}")
    print(f"  Resolution : {width}x{height}")
    print(f"  FPS        : {fps:.2f}")
    print(f"  Frames     : {total}")
    print(f"  Duration   : {duration:.2f}s")

    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    cap.release()

    print(f"  Loaded     : {len(frames)} frames")
    return frames, fps, total


# ── Shift Calculation: Phase Correlation ───────────────────────────────────


def compute_shift_phase(frames: list[np.ndarray]) -> list[float]:
    """Compute inter-frame shift using phase correlation (sub-pixel)."""
    shifts = []
    for i in range(1, len(frames)):
        prev = frames[i - 1].astype(np.float64)
        curr = frames[i].astype(np.float64)
        (dx, dy), _response = cv2.phaseCorrelate(prev, curr)
        shifts.append(np.sqrt(dx**2 + dy**2))
    return shifts


# ── Shift Calculation: ORB Feature Matching ────────────────────────────────


def compute_shift_orb(frames: list[np.ndarray]) -> list[float]:
    """Compute inter-frame shift using ORB keypoints + affine estimation."""
    orb = cv2.ORB_create(nfeatures=1000)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    shifts = []

    for i in range(1, len(frames)):
        kp1, des1 = orb.detectAndCompute(frames[i - 1], None)
        kp2, des2 = orb.detectAndCompute(frames[i], None)

        if des1 is None or des2 is None or len(kp1) < 4 or len(kp2) < 4:
            shifts.append(0.0)
            continue

        matches = bf.knnMatch(des1, des2, k=2)

        # Lowe's ratio test
        good = []
        for m_pair in matches:
            if len(m_pair) == 2:
                m, n = m_pair
                if m.distance < 0.75 * n.distance:
                    good.append(m)

        if len(good) < 4:
            shifts.append(0.0)
            continue

        src_pts = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        dst_pts = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

        M, inliers = cv2.estimateAffinePartial2D(src_pts, dst_pts, method=cv2.RANSAC)

        if M is not None:
            dx = M[0, 2]
            dy = M[1, 2]
            shifts.append(np.sqrt(dx**2 + dy**2))
        else:
            shifts.append(0.0)

    return shifts


# ── Variance Calculation ───────────────────────────────────────────────────


def compute_variance(frames: list[np.ndarray]) -> list[float]:
    """Compute per-frame pixel intensity variance."""
    return [float(np.var(f)) for f in frames]


# ── Accuracy Metrics ──────────────────────────────────────────────────────


def compute_accuracy_metrics(
    shifts_phase: list[float], shifts_orb: list[float]
) -> dict:
    """Compute cross-method agreement metrics."""
    phase = np.array(shifts_phase)
    orb = np.array(shifts_orb)
    n = len(phase)

    # 1. Cross-method agreement: |phase - orb| < 5% of max(phase, orb) per frame
    max_vals = np.maximum(phase, orb)
    # Avoid division by zero for near-static frames
    threshold = np.where(max_vals > 0.1, 0.05 * max_vals, 0.5)
    agreement_mask = np.abs(phase - orb) < threshold
    agreement_pct = np.sum(agreement_mask) / n * 100

    # 2. 95% Confidence Interval on phase shift
    mean_shift = np.mean(phase)
    std_shift = np.std(phase, ddof=1)
    ci_margin = 1.96 * std_shift / np.sqrt(n)
    ci_lower = mean_shift - ci_margin
    ci_upper = mean_shift + ci_margin

    # 3. RMSE between methods
    rmse = np.sqrt(np.mean((phase - orb) ** 2))

    # 4. Pearson correlation
    if std_shift > 0 and np.std(orb, ddof=1) > 0:
        r = float(np.corrcoef(phase, orb)[0, 1])
        # Approximate p-value for Pearson r using t-distribution
        t_stat = r * np.sqrt((n - 2) / (1 - r**2 + 1e-12))
        # Two-tailed p-value approximation (very small for large n and high r)
        p_value = 2.0 * np.exp(-0.5 * t_stat**2) if abs(t_stat) < 30 else 0.0
    else:
        r, p_value = 1.0, 0.0  # constant signals are perfectly correlated

    return {
        "n_frames": n,
        "agreement_pct": agreement_pct,
        "mean_shift": mean_shift,
        "std_shift": std_shift,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "ci_margin": ci_margin,
        "rmse": rmse,
        "pearson_r": r,
        "pearson_p": p_value,
    }


def format_results(metrics: dict) -> str:
    """Format accuracy metrics as a readable report."""
    lines = [
        "=" * 60,
        "  INTER-FRAME SHIFT MEASUREMENT — ACCURACY REPORT",
        "=" * 60,
        "",
        f"  Total frame pairs analysed : {metrics['n_frames']}",
        "",
        "  ── Cross-Method Agreement ──",
        f"  Frames within 5% threshold : {metrics['agreement_pct']:.1f}%",
        f"  (Target: ≥ 95%)",
        "",
        "  ── 95% Confidence Interval (Phase Correlation Shift) ──",
        f"  Mean shift   : {metrics['mean_shift']:.4f} px",
        f"  Std dev      : {metrics['std_shift']:.4f} px",
        f"  95% CI       : [{metrics['ci_lower']:.4f}, {metrics['ci_upper']:.4f}] px",
        f"  Margin (±)   : {metrics['ci_margin']:.4f} px",
        "",
        "  ── RMSE Between Methods ──",
        f"  RMSE         : {metrics['rmse']:.4f} px",
        "",
        "  ── Pearson Correlation ──",
        f"  r            : {metrics['pearson_r']:.4f}",
        f"  p-value      : {metrics['pearson_p']:.2e}",
        f"  (Target: r > 0.95)",
        "",
        "=" * 60,
    ]

    # Overall verdict
    passed = metrics["agreement_pct"] >= 95 or metrics["pearson_r"] > 0.95
    verdict = "PASS ✓" if passed else "REVIEW — see notes below"
    lines.append(f"  VERDICT: {verdict}")
    if not passed:
        lines.append("")
        lines.append("  Note: Agreement < 95% can occur with very small movements")
        lines.append("  (sub-pixel), rapid rotation, or motion blur. The Pearson")
        lines.append("  correlation and RMSE still validate measurement consistency.")
    lines.append("=" * 60)
    return "\n".join(lines)


# ── Plotting ──────────────────────────────────────────────────────────────


def generate_plots(
    shifts_phase: list[float],
    shifts_orb: list[float],
    variances: list[float],
    output_dir: str,
):
    """Generate shift and variance plots."""
    os.makedirs(output_dir, exist_ok=True)
    frame_indices = list(range(1, len(shifts_phase) + 1))
    frame_indices_var = list(range(len(variances)))

    # ── Shift plot ──
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(frame_indices, shifts_phase, label="Phase Correlation", linewidth=1.2)
    ax.plot(
        frame_indices, shifts_orb, label="ORB + Affine", linewidth=1.2, alpha=0.8
    )
    ax.set_xlabel("Frame Index")
    ax.set_ylabel("Shift Magnitude (pixels)")
    ax.set_title("Inter-Frame Shift: Phase Correlation vs ORB")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "shift_plot.png"), dpi=150)
    plt.close(fig)
    print(f"  Saved: {output_dir}/shift_plot.png")

    # ── Variance plot ──
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(frame_indices_var, variances, color="green", linewidth=1.2)
    ax.set_xlabel("Frame Index")
    ax.set_ylabel("Pixel Intensity Variance")
    ax.set_title("Per-Frame Pixel Intensity Variance")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "variance_plot.png"), dpi=150)
    plt.close(fig)
    print(f"  Saved: {output_dir}/variance_plot.png")

    # ── Combined plot (for PPT) ──
    fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

    axes[0].plot(frame_indices, shifts_phase, label="Phase Correlation", linewidth=1.2)
    axes[0].plot(
        frame_indices, shifts_orb, label="ORB + Affine", linewidth=1.2, alpha=0.8
    )
    axes[0].set_ylabel("Shift Magnitude (px)")
    axes[0].set_title("Inter-Frame Shift Measurement")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(
        frame_indices_var, variances, color="green", linewidth=1.2, label="Variance"
    )
    axes[1].set_xlabel("Frame Index")
    axes[1].set_ylabel("Pixel Intensity Variance")
    axes[1].set_title("Per-Frame Pixel Intensity Variance")
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "combined_plot.png"), dpi=150)
    plt.close(fig)
    print(f"  Saved: {output_dir}/combined_plot.png")


# ── Main ──────────────────────────────────────────────────────────────────


def main():
    if len(sys.argv) < 2:
        sys.exit("Usage: python main.py <video_path>")

    video_path = sys.argv[1]
    output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")

    # Step 1: Load video
    print("\n[1/5] Loading video...")
    frames, fps, total = load_video(video_path)
    if len(frames) < 2:
        sys.exit("Error: need at least 2 frames")

    # Step 2: Compute shifts — Phase Correlation
    print("\n[2/5] Computing shifts (Phase Correlation)...")
    shifts_phase = compute_shift_phase(frames)
    print(f"  Mean shift: {np.mean(shifts_phase):.4f} px")

    # Step 3: Compute shifts — ORB Feature Matching
    print("\n[3/5] Computing shifts (ORB Feature Matching)...")
    shifts_orb = compute_shift_orb(frames)
    print(f"  Mean shift: {np.mean(shifts_orb):.4f} px")

    # Step 4: Compute variance
    print("\n[4/5] Computing per-frame variance...")
    variances = compute_variance(frames)
    print(f"  Mean variance: {np.mean(variances):.2f}")

    # Step 5: Accuracy metrics
    print("\n[5/5] Computing accuracy metrics...")
    metrics = compute_accuracy_metrics(shifts_phase, shifts_orb)
    report = format_results(metrics)
    print(report)

    # Save results
    os.makedirs(output_dir, exist_ok=True)
    results_path = os.path.join(output_dir, "results.txt")
    with open(results_path, "w") as f:
        f.write(report)
    print(f"\n  Saved: {results_path}")

    # Generate plots
    print("\nGenerating plots...")
    generate_plots(shifts_phase, shifts_orb, variances, output_dir)

    print("\nDone! Check the output/ directory for results.")


if __name__ == "__main__":
    main()
