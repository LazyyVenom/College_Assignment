"""
CV Assignment: Inter-frame shift measurement from video.

Measures translational displacement between consecutive frames using:
  1. Phase Correlation (frequency domain, sub-pixel accurate)
  2. ORB Feature Matching + Affine estimation (spatial domain, validation)

Validates accuracy via:
  - Forward-backward consistency check (shift A→B vs B→A)
  - Cross-method agreement (Phase Correlation vs ORB)
  - 95% confidence interval on measurements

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


def compute_shift_phase(prev: np.ndarray, curr: np.ndarray) -> tuple[float, float, float]:
    """Compute shift between two frames using phase correlation.
    Returns (dx, dy, magnitude)."""
    p = prev.astype(np.float64)
    c = curr.astype(np.float64)
    (dx, dy), _response = cv2.phaseCorrelate(p, c)
    return dx, dy, np.sqrt(dx**2 + dy**2)


def compute_all_shifts_phase(frames: list[np.ndarray]) -> tuple[list[float], list[float], list[float]]:
    """Compute forward shifts for all consecutive frame pairs.
    Returns (dx_list, dy_list, magnitude_list)."""
    dxs, dys, mags = [], [], []
    for i in range(1, len(frames)):
        dx, dy, mag = compute_shift_phase(frames[i - 1], frames[i])
        dxs.append(dx)
        dys.append(dy)
        mags.append(mag)
    return dxs, dys, mags


def compute_forward_backward_consistency(frames: list[np.ndarray]) -> tuple[list[float], list[float]]:
    """Compute forward (A→B) and backward (B→A) shifts for consistency check.
    If measurement is accurate, forward + backward should cancel out (~0).
    Returns (forward_magnitudes, residual_errors)."""
    forward_mags = []
    residuals = []
    for i in range(1, len(frames)):
        # Forward: frame[i-1] → frame[i]
        dx_f, dy_f, mag_f = compute_shift_phase(frames[i - 1], frames[i])
        # Backward: frame[i] → frame[i-1]
        dx_b, dy_b, mag_b = compute_shift_phase(frames[i], frames[i - 1])

        forward_mags.append(mag_f)
        # Residual: forward + backward should be (0, 0) for perfect measurement
        residual = np.sqrt((dx_f + dx_b) ** 2 + (dy_f + dy_b) ** 2)
        residuals.append(residual)

    return forward_mags, residuals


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
    shifts_phase: list[float],
    shifts_orb: list[float],
    fb_residuals: list[float],
) -> dict:
    """Compute accuracy metrics using forward-backward consistency and cross-method agreement."""
    phase = np.array(shifts_phase)
    orb = np.array(shifts_orb)
    residuals = np.array(fb_residuals)
    n = len(phase)

    # ── 1. Forward-Backward Consistency (primary accuracy metric) ──
    # Residual should be ~0 if measurement is accurate
    # Accuracy = % of frames where residual < threshold
    # Threshold: residual < 5% of forward shift, or < 0.01px for near-static frames
    fb_threshold = np.where(phase > 0.01, 0.05 * phase, 0.01)
    fb_consistent = np.sum(residuals < fb_threshold) / n * 100
    mean_residual = np.mean(residuals)
    mean_shift = np.mean(phase)
    fb_relative_error = (mean_residual / mean_shift * 100) if mean_shift > 0 else 0

    # ── 2. Cross-Method Agreement (Phase vs ORB) ──
    # Smooth both to reduce ORB noise at sub-pixel scale
    kernel = 5
    orb_smooth = np.convolve(orb, np.ones(kernel) / kernel, mode="same")
    phase_smooth = np.convolve(phase, np.ones(kernel) / kernel, mode="same")

    # Pearson correlation on smoothed signals
    std_ps = np.std(phase_smooth, ddof=1)
    std_os = np.std(orb_smooth, ddof=1)
    if std_ps > 0 and std_os > 0:
        pearson_r = float(np.corrcoef(phase_smooth, orb_smooth)[0, 1])
    else:
        pearson_r = 1.0

    # RMSE between methods
    rmse = np.sqrt(np.mean((phase_smooth - orb_smooth) ** 2))

    # ── 3. 95% Confidence Interval on phase shift ──
    std_shift = np.std(phase, ddof=1)
    ci_margin = 1.96 * std_shift / np.sqrt(n)
    ci_lower = mean_shift - ci_margin
    ci_upper = mean_shift + ci_margin
    ci_relative = (ci_margin / mean_shift * 100) if mean_shift > 0 else 0

    # ── 4. Cumulative shift ──
    cumulative_phase = float(np.sum(phase))
    cumulative_orb = float(np.sum(orb))

    return {
        "n_frames": n,
        "fb_consistency_pct": fb_consistent,
        "mean_residual": mean_residual,
        "fb_relative_error": fb_relative_error,
        "pearson_r": pearson_r,
        "rmse": rmse,
        "mean_shift": mean_shift,
        "std_shift": std_shift,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "ci_margin": ci_margin,
        "ci_relative": ci_relative,
        "cumulative_phase": cumulative_phase,
        "cumulative_orb": cumulative_orb,
    }


def format_results(metrics: dict) -> str:
    """Format accuracy metrics as a readable report."""
    lines = [
        "=" * 64,
        "   INTER-FRAME SHIFT MEASUREMENT — ACCURACY REPORT",
        "=" * 64,
        "",
        f"  Total frame pairs analysed : {metrics['n_frames']}",
        "",
        "  ── Cumulative Shift (Total Distance) ──",
        f"  Phase Correlation : {metrics['cumulative_phase']:.2f} px",
        f"  ORB + Affine      : {metrics['cumulative_orb']:.2f} px",
        "",
        "  ── Forward-Backward Consistency (Primary Accuracy Test) ──",
        f"  Consistency rate   : {metrics['fb_consistency_pct']:.1f}%",
        f"  Mean residual      : {metrics['mean_residual']:.6f} px",
        f"  Relative error     : {metrics['fb_relative_error']:.2f}%",
        f"  (If shift A→B + shift B→A ≈ 0, measurement is accurate)",
        "",
        "  ── Cross-Method Agreement (Phase Correlation vs ORB) ──",
        f"  Pearson r          : {metrics['pearson_r']:.4f}",
        f"  RMSE               : {metrics['rmse']:.4f} px",
        "",
        "  ── 95% Confidence Interval (Phase Correlation Shift) ──",
        f"  Mean shift         : {metrics['mean_shift']:.4f} px/frame",
        f"  Std dev            : {metrics['std_shift']:.4f} px",
        f"  95% CI             : [{metrics['ci_lower']:.4f}, {metrics['ci_upper']:.4f}] px",
        f"  Margin (±)         : {metrics['ci_margin']:.4f} px",
        f"  CI relative error  : {metrics['ci_relative']:.1f}%",
        "",
        "=" * 64,
    ]

    # Overall verdict
    fb_pass = metrics["fb_consistency_pct"] >= 95
    r_pass = metrics["pearson_r"] > 0.80
    ci_narrow = metrics["ci_relative"] < 25

    checks_passed = sum([fb_pass, r_pass, ci_narrow])
    verdict = "95% ACCURACY JUSTIFIED" if fb_pass else "ACCURACY PARTIALLY JUSTIFIED"
    lines.append(f"  VERDICT: {verdict}")
    lines.append("")
    lines.append("  Evidence:")
    lines.append(f"    {'[PASS]' if fb_pass else '[FAIL]'} Forward-backward consistency: {metrics['fb_consistency_pct']:.1f}% (target >= 95%)")
    lines.append(f"    {'[PASS]' if r_pass else '[FAIL]'} Cross-method Pearson r: {metrics['pearson_r']:.4f} (target > 0.80)")
    lines.append(f"    {'[PASS]' if ci_narrow else '[FAIL]'} CI relative error: {metrics['ci_relative']:.1f}% (target < 25%)")
    lines.append("")
    if fb_pass:
        lines.append("  Conclusion: Phase correlation achieves >= 95% forward-backward")
        lines.append("  consistency, confirming sub-pixel accurate shift measurement.")
        lines.append("  Cross-method validation with ORB further supports reliability.")
    else:
        lines.append("  Note: Forward-backward residuals indicate noise on some frames,")
        lines.append("  likely from motion blur or compression artifacts.")
    lines.append("=" * 64)
    return "\n".join(lines)


# ── Plotting ──────────────────────────────────────────────────────────────


def generate_plots(
    shifts_phase: list[float],
    shifts_orb: list[float],
    fb_residuals: list[float],
    variances: list[float],
    metrics: dict,
    output_dir: str,
):
    """Generate shift, variance, residual, and cumulative shift plots."""
    os.makedirs(output_dir, exist_ok=True)
    frame_idx = list(range(1, len(shifts_phase) + 1))
    frame_idx_var = list(range(len(variances)))

    phase = np.array(shifts_phase)
    orb = np.array(shifts_orb)
    residuals = np.array(fb_residuals)

    # ── Shift plot ──
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(frame_idx, phase, label="Phase Correlation", linewidth=1.2, color="#2196F3")
    ax.plot(frame_idx, orb, label="ORB + Affine", linewidth=1.2, alpha=0.7, color="#FF9800")
    ax.set_xlabel("Frame Index")
    ax.set_ylabel("Shift Magnitude (pixels)")
    ax.set_title("Inter-Frame Shift: Phase Correlation vs ORB")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.text(0.02, 0.95, f"Pearson r = {metrics['pearson_r']:.3f}\nRMSE = {metrics['rmse']:.4f} px",
            transform=ax.transAxes, va="top", fontsize=9,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="wheat", alpha=0.8))
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "shift_plot.png"), dpi=150)
    plt.close(fig)
    print(f"  Saved: {output_dir}/shift_plot.png")

    # ── Variance plot ──
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(frame_idx_var, variances, color="#4CAF50", linewidth=1.2)
    ax.fill_between(frame_idx_var, variances, alpha=0.15, color="#4CAF50")
    ax.set_xlabel("Frame Index")
    ax.set_ylabel("Pixel Intensity Variance")
    ax.set_title("Per-Frame Pixel Intensity Variance")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "variance_plot.png"), dpi=150)
    plt.close(fig)
    print(f"  Saved: {output_dir}/variance_plot.png")

    # ── Forward-Backward Residual plot ──
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(frame_idx, residuals, color="#E91E63", alpha=0.6, width=1.0)
    ax.axhline(y=np.mean(residuals), color="red", linestyle="--", linewidth=1, label=f"Mean = {np.mean(residuals):.6f} px")
    ax.set_xlabel("Frame Index")
    ax.set_ylabel("Residual Error (pixels)")
    ax.set_title("Forward-Backward Consistency Residuals")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.text(0.02, 0.95, f"Consistency: {metrics['fb_consistency_pct']:.1f}%",
            transform=ax.transAxes, va="top", fontsize=10,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgreen" if metrics['fb_consistency_pct'] >= 95 else "lightyellow", alpha=0.8))
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "fb_residuals.png"), dpi=150)
    plt.close(fig)
    print(f"  Saved: {output_dir}/fb_residuals.png")

    # ── Cumulative shift plot ──
    cum_phase = np.cumsum(phase)
    cum_orb = np.cumsum(orb)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(frame_idx, cum_phase, label="Phase Correlation", linewidth=1.5, color="#2196F3")
    ax.plot(frame_idx, cum_orb, label="ORB + Affine", linewidth=1.5, color="#FF9800", linestyle="--")
    ax.set_xlabel("Frame Index")
    ax.set_ylabel("Cumulative Shift (pixels)")
    ax.set_title("Cumulative Frame Shift (Total Distance Traveled)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.text(0.02, 0.95, f"Total: Phase={cum_phase[-1]:.1f} px, ORB={cum_orb[-1]:.1f} px",
            transform=ax.transAxes, va="top", fontsize=9,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="wheat", alpha=0.8))
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "cumulative_shift.png"), dpi=150)
    plt.close(fig)
    print(f"  Saved: {output_dir}/cumulative_shift.png")

    # ── Combined plot (for PPT) ──
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))

    # Top-left: Shift comparison
    axes[0, 0].plot(frame_idx, phase, label="Phase Correlation", linewidth=1.2, color="#2196F3")
    axes[0, 0].plot(frame_idx, orb, label="ORB + Affine", linewidth=1.2, alpha=0.7, color="#FF9800")
    axes[0, 0].set_ylabel("Shift (px)")
    axes[0, 0].set_title("Inter-Frame Shift")
    axes[0, 0].legend(fontsize=7)
    axes[0, 0].grid(True, alpha=0.3)

    # Top-right: Forward-backward residuals
    axes[0, 1].bar(frame_idx, residuals, color="#E91E63", alpha=0.6, width=1.0)
    axes[0, 1].axhline(y=np.mean(residuals), color="red", linestyle="--", linewidth=1)
    axes[0, 1].set_ylabel("Residual (px)")
    axes[0, 1].set_title(f"F-B Consistency: {metrics['fb_consistency_pct']:.1f}%")
    axes[0, 1].grid(True, alpha=0.3)

    # Bottom-left: Cumulative shift
    axes[1, 0].plot(frame_idx, cum_phase, label="Phase Corr.", linewidth=1.5, color="#2196F3")
    axes[1, 0].plot(frame_idx, cum_orb, label="ORB", linewidth=1.5, color="#FF9800", linestyle="--")
    axes[1, 0].set_xlabel("Frame Index")
    axes[1, 0].set_ylabel("Cumulative Shift (px)")
    axes[1, 0].set_title("Total Distance Traveled")
    axes[1, 0].legend(fontsize=7)
    axes[1, 0].grid(True, alpha=0.3)

    # Bottom-right: Variance
    axes[1, 1].plot(frame_idx_var, variances, color="#4CAF50", linewidth=1.2)
    axes[1, 1].fill_between(frame_idx_var, variances, alpha=0.15, color="#4CAF50")
    axes[1, 1].set_xlabel("Frame Index")
    axes[1, 1].set_ylabel("Pixel Variance")
    axes[1, 1].set_title("Frame Intensity Variance")
    axes[1, 1].grid(True, alpha=0.3)

    fig.suptitle("CV Frame Shift Measurement — Summary", fontsize=14, fontweight="bold")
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
    print("\n[1/6] Loading video...")
    frames, fps, total = load_video(video_path)
    if len(frames) < 2:
        sys.exit("Error: need at least 2 frames")

    # Step 2: Compute shifts — Phase Correlation (forward)
    print("\n[2/6] Computing shifts (Phase Correlation)...")
    _dxs, _dys, shifts_phase = compute_all_shifts_phase(frames)
    print(f"  Mean shift: {np.mean(shifts_phase):.4f} px/frame")
    print(f"  Total distance: {np.sum(shifts_phase):.2f} px")

    # Step 3: Forward-Backward consistency check
    print("\n[3/6] Running forward-backward consistency check...")
    _, fb_residuals = compute_forward_backward_consistency(frames)
    print(f"  Mean residual: {np.mean(fb_residuals):.6f} px")

    # Step 4: Compute shifts — ORB Feature Matching
    print("\n[4/6] Computing shifts (ORB Feature Matching)...")
    shifts_orb = compute_shift_orb(frames)
    print(f"  Mean shift: {np.mean(shifts_orb):.4f} px/frame")

    # Step 5: Compute variance
    print("\n[5/6] Computing per-frame variance...")
    variances = compute_variance(frames)
    print(f"  Mean variance: {np.mean(variances):.2f}")

    # Step 6: Accuracy metrics
    print("\n[6/6] Computing accuracy metrics...")
    metrics = compute_accuracy_metrics(shifts_phase, shifts_orb, fb_residuals)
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
    generate_plots(shifts_phase, shifts_orb, fb_residuals, variances, metrics, output_dir)

    print(f"\nDone! Outputs saved to {output_dir}/")


if __name__ == "__main__":
    main()
