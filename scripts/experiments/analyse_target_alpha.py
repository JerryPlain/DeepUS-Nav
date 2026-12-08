"""Determine the fixed probe angle that best represents an L4 transverse view.

The target anatomy supplies no probe yaw.  We therefore derive the desired transverse
plane geometrically: its normal is the local cranio-caudal spine direction, estimated
from the L3 and L5 centroids.  At the skin above L4, the closest feasible ultrasound
plane is the one whose elevation axis (the plane normal) aligns with that direction
after projection onto the surface tangent plane.

Angles are plane orientations, so alpha and alpha + pi are equivalent.  This script
reports patient-specific optima, the best single population angle, and errors for named
candidates such as SonoGym's 3.14 rad.  It does not render B-mode images; visibility is a
separate validation after the geometric convention is fixed.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from deepusnav.anatomy import load_population
from deepusnav.probe.surface_cmd import SurfaceCommand


def acute_plane_error_deg(normal: np.ndarray, target: np.ndarray) -> float:
    """Unsigned angle between plane normals, treating n and -n as equivalent."""
    cosine = float(np.clip(abs(np.dot(normal, target)), 0.0, 1.0))
    return float(np.degrees(np.arccos(cosine)))


def l4_surface_position(patient) -> tuple[float, float]:
    inv = np.linalg.inv(patient.affine)
    centre = patient.target("vertebrae_L4").centroid_mm
    vox = inv[:3, :3] @ centre + inv[:3, 3]
    return patient.heightmap.snap_to_valid(float(vox[0]), float(vox[2]))


def local_spine_axis(patient) -> np.ndarray:
    """Cranio-caudal direction at L4, robustly estimated across L3--L5."""
    p3 = patient.target("vertebrae_L3").centroid_mm
    p5 = patient.target("vertebrae_L5").centroid_mm
    axis = np.asarray(p3 - p5, dtype=float)
    return axis / np.linalg.norm(axis)


def tangent_spine_axis(patient, x: float, z: float, spine: np.ndarray) -> np.ndarray:
    """Best feasible transverse-plane normal for a surface-normal probe."""
    axial = SurfaceCommand(x, z, 0.0).pose(patient.heightmap)[:3, 2]
    tangent = spine - np.dot(spine, axial) * axial
    return tangent / np.linalg.norm(tangent)


def best_angle(patient, angles: np.ndarray) -> tuple[float, np.ndarray]:
    x, z = l4_surface_position(patient)
    target = tangent_spine_axis(patient, x, z, local_spine_axis(patient))
    errors = np.array([
        acute_plane_error_deg(SurfaceCommand(x, z, float(a)).pose(patient.heightmap)[:3, 1],
                              target)
        for a in angles
    ])
    return float(angles[np.argmin(errors)]), errors


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--patients", type=Path, default=Path("data/patients"))
    ap.add_argument("--step-deg", type=float, default=0.25)
    ap.add_argument("--output", type=Path, default=None)
    args = ap.parse_args()

    # A B-mode plane is unchanged by a 180-degree spin except for lateral mirroring.
    angles = np.deg2rad(np.arange(0.0, 180.0, args.step_deg))
    patients = load_population(args.patients)
    if not patients:
        raise SystemExit(f"no patients found under {args.patients}")

    patient_best, error_rows = [], []
    for patient in patients:
        alpha, errors = best_angle(patient, angles)
        patient_best.append(alpha)
        error_rows.append(errors)
    error_matrix = np.stack(error_rows)

    # Minimise the cohort median: one unusually curved/outlying subject should not set
    # the standard orientation for everyone else.
    median_errors = np.median(error_matrix, axis=0)
    ref_index = int(np.argmin(median_errors))
    alpha_ref = float(angles[ref_index])

    def candidate(name: str, alpha: float) -> str:
        # Compare modulo pi by selecting the closest sampled plane orientation.
        delta = np.abs(np.angle(np.exp(2j * (angles - alpha)))) / 2.0
        errors = error_matrix[:, int(np.argmin(delta))]
        return (f"{name:18s} alpha={alpha:.5f} rad ({np.degrees(alpha):7.2f} deg): "
                f"median={np.median(errors):5.2f} deg, p90={np.percentile(errors, 90):5.2f} deg")

    best_deg = np.degrees(np.asarray(patient_best))
    lines = [
        f"patients: {len(patients)}",
        f"patient-specific alpha*: median={np.median(best_deg):.2f} deg, "
        f"p10={np.percentile(best_deg, 10):.2f}, p90={np.percentile(best_deg, 90):.2f}",
        candidate("cohort optimum", alpha_ref),
        candidate("SonoGym pi", np.pi),
        candidate("reachable max", 3.0),
        candidate("zero", 0.0),
        "SonoGym reachable range: [1.0, 3.0] rad; pi is outside it.",
    ]
    print("\n".join(lines))

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            args.output,
            patient_ids=np.asarray([p.pid for p in patients]),
            patient_alpha_rad=np.asarray(patient_best),
            candidate_alpha_rad=angles,
            orientation_error_deg=error_matrix,
            alpha_ref_rad=np.asarray(alpha_ref),
        )


if __name__ == "__main__":
    main()
