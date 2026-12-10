"""
dazzle/var_photometry.py
Sparse-matrix version — massive memory and speed improvement.
M and gradient matrices are now CSR sparse (only ~6-8 MB each).
"""

from __future__ import annotations

import os
import sys
import numpy as np
import cProfile
import pstats
from multiprocessing import Pool
from functools import partial
from typing import List, Tuple

import astropy.io.fits as fits
from photutils.psf import GriddedPSFModel
from scipy.sparse import csr_matrix

from dataclasses import dataclass


@dataclass
class VarFitState:
    flux_time: np.ndarray
    x: np.ndarray
    y: np.ndarray


def load_positions(pos_file: str) -> np.ndarray:
    if not os.path.exists(pos_file):
        print(f"Position file not found: {pos_file}")
        return np.empty((0, 2), dtype=float)
    print(f"Loading positions from: {pos_file}")
    try:
        data = np.genfromtxt(pos_file, delimiter=None, skip_header=0, usecols=(1, 2), dtype=float)
        if data.ndim == 1:
            data = data.reshape(1, -1)
        print(f"  Loaded {data.shape[0]} sources")
        return data
    except Exception as e:
        print(f"  Loading failed: {e}")
        return np.empty((0, 2), dtype=float)


def load_offsets(section_outdir: str, Nexp: int) -> List[Tuple[float, float]]:
    offset_file = os.path.join(section_outdir, "offsets.txt")
    if not os.path.exists(offset_file):
        raise FileNotFoundError(f"Offsets file not found: {offset_file}")
    data = np.loadtxt(offset_file)
    if data.ndim == 1:
        data = data.reshape(1, -1)
    if data.shape[0] != Nexp:
        raise ValueError(f"Offsets file has {data.shape[0]} rows, expected {Nexp}")
    return [(float(row[0]), float(row[1])) for row in data]


def load_difference_images(section_outdir: str, Nexp: int) -> List[Tuple[np.ndarray, np.ndarray, Tuple[int, int]]]:
    files = sorted([f for f in os.listdir(section_outdir) if f.startswith("d_") and f.endswith(".fits")])
    if len(files) < Nexp:
        raise ValueError(f"Section {section_outdir}: found {len(files)} difference images, need {Nexp}")
    images = []
    for f in files[:Nexp]:
        with fits.open(os.path.join(section_outdir, f)) as hdul:
            data = hdul[0].data.astype(float).ravel()
            inv_var = hdul[1].data.astype(float).ravel() if len(hdul) > 1 else np.ones_like(data)
            shape = hdul[0].data.shape
            images.append((data, inv_var, shape))
    return images


def build_prf_matrix(
    psf_model: GriddedPSFModel,
    positions: np.ndarray,
    offset: Tuple[float, float],
    image_shape: Tuple[int, int],
    global_origin: Tuple[float, float] = (0.0, 0.0),
    stamp_size: int = 21
) -> csr_matrix:
    """Return sparse CSR matrix (Npix, Nsrc). Only non-zero entries stored."""
    ny, nx = image_shape
    Npix = ny * nx
    Nsrc = len(positions)

    # Collect all non-zero values, row indices, column indices
    data_list = []
    row_list = []
    col_list = []

    half = stamp_size // 2

    for s in range(Nsrc):
        xs, ys = positions[s]
        xs_g = xs + global_origin[0]
        ys_g = ys + global_origin[1]

        x0 = max(0, int(xs) - half)
        y0 = max(0, int(ys) - half)
        x1 = min(nx, x0 + stamp_size)
        y1 = min(ny, y0 + stamp_size)

        xx_local, yy_local = np.meshgrid(np.arange(x0, x1), np.arange(y0, y1))
        flat_idx = (yy_local.ravel() * nx + xx_local.ravel()).astype(int)

        xx_abs = xx_local.ravel() + global_origin[0] + offset[0]
        yy_abs = yy_local.ravel() + global_origin[1] + offset[1]

        psf_stamp = psf_model.evaluate(x=xx_abs, y=yy_abs, flux=1.0, x_0=xs_g, y_0=ys_g)

        data_list.append(psf_stamp)
        row_list.append(flat_idx)
        col_list.append(np.full(len(flat_idx), s, dtype=int))

    data = np.concatenate(data_list)
    rows = np.concatenate(row_list)
    cols = np.concatenate(col_list)

    return csr_matrix((data, (rows, cols)), shape=(Npix, Nsrc), dtype=float)


def compute_prf_gradients(
    psf_model: GriddedPSFModel,
    positions: np.ndarray,
    offsets: List[Tuple[float, float]],
    image_shape: Tuple[int, int],
    global_origin: Tuple[float, float] = (0.0, 0.0),
    eps: float = 0.05,
    stamp_size: int = 21
) -> Tuple[List[csr_matrix], List[csr_matrix]]:
    ny, nx = image_shape
    Npix = ny * nx
    Nsrc = len(positions)
    n_exp = len(offsets)

    dMdx_list: List[csr_matrix] = []
    dMdy_list: List[csr_matrix] = []

    half = stamp_size // 2

    for k, offset in enumerate(offsets):
        data_x = []
        rows_x = []
        cols_x = []
        data_y = []
        rows_y = []
        cols_y = []

        for s in range(Nsrc):
            xs, ys = positions[s]
            xs_g = xs + global_origin[0]
            ys_g = ys + global_origin[1]

            x0 = max(0, int(xs) - half)
            y0 = max(0, int(ys) - half)
            x1 = min(nx, x0 + stamp_size)
            y1 = min(ny, y0 + stamp_size)

            xx_local, yy_local = np.meshgrid(np.arange(x0, x1), np.arange(y0, y1))
            flat_idx = (yy_local.ravel() * nx + xx_local.ravel()).astype(int)

            xx_abs = xx_local.ravel() + global_origin[0] + offset[0]
            yy_abs = yy_local.ravel() + global_origin[1] + offset[1]

            M0 = psf_model.evaluate(x=xx_abs, y=yy_abs, flux=1.0, x_0=xs_g, y_0=ys_g)
            Mpx = psf_model.evaluate(x=xx_abs, y=yy_abs, flux=1.0, x_0=xs_g + eps, y_0=ys_g)
            Mpy = psf_model.evaluate(x=xx_abs, y=yy_abs, flux=1.0, x_0=xs_g, y_0=ys_g + eps)

            grad_x = (Mpx - M0) / eps
            grad_y = (Mpy - M0) / eps

            data_x.append(grad_x)
            rows_x.append(flat_idx)
            cols_x.append(np.full(len(flat_idx), s, dtype=int))

            data_y.append(grad_y)
            rows_y.append(flat_idx)
            cols_y.append(np.full(len(flat_idx), s, dtype=int))

        dMdx_list.append(csr_matrix((np.concatenate(data_x), (np.concatenate(rows_x), np.concatenate(cols_x))),
                                    shape=(Npix, Nsrc), dtype=float))
        dMdy_list.append(csr_matrix((np.concatenate(data_y), (np.concatenate(rows_y), np.concatenate(cols_y))),
                                    shape=(Npix, Nsrc), dtype=float))

    return dMdx_list, dMdy_list


def process_section_var(label: str, config: dict, global_psf_model: GriddedPSFModel):
    outdir = config["output_dir"]
    section_label = label[1:] if label.startswith("_") else label
    section_outdir = f"{outdir}_{section_label}"
    var_subdir = os.path.join(outdir, config.get("var_output_subdir", "detected_variables"))
    os.makedirs(var_subdir, exist_ok=True)

    pos_root = config["variable_positions_root"]
    pos_file = os.path.join(section_outdir, config.get("var_output_subdir", "detected_variables"), pos_root)
    if not os.path.exists(pos_file):
        print(f"Section {label}: position file not found at {pos_file} — skipping")
        return

    positions = load_positions(pos_file)
    Nsrc = len(positions)
    if Nsrc == 0:
        print(f"Section {label}: no valid sources loaded — skipping")
        return

    section_diff_images = load_difference_images(section_outdir, config.get("n_images", 192))
    Nexp = len(section_diff_images)
    offsets = load_offsets(section_outdir, Nexp)

    state = VarFitState(
        flux_time=np.zeros((Nsrc, Nexp)),
        x=positions[:, 0].copy(),
        y=positions[:, 1].copy()
    )

    stamp_size = config.get("prf_stamp_size", 21)
    log_file = open(os.path.join(section_outdir, f"photometry_{label}.log"), "w")

    for it in range(config.get("var_n_iterations", 10)):
        log_file.write(f"=== Iteration {it} ===\n")
        log_file.flush()

        # Flux update (sparse M)
        M_list = []
        for k in range(Nexp):
            M = build_prf_matrix(global_psf_model, np.c_[state.x, state.y], offsets[k],
                                 section_diff_images[k][2], stamp_size=stamp_size)
            M_list.append(M)

            r = section_diff_images[k][0]
            w = section_diff_images[k][1]
            MTW = M.T.multiply(w[None, :])
            A = MTW @ M + 1e-8 * np.eye(Nsrc)
            b = MTW @ r
            delta_f = np.linalg.solve(A, b)
            state.flux_time[:, k] += delta_f * config.get("var_flux_damping", 0.3)

            log_file.write(f"Fluxes updated for exposure {k}\n")
            log_file.flush()

        state.flux_time = np.maximum(state.flux_time, 0.0)

        # Position update (sparse gradients)
        dMdx_list, dMdy_list = compute_prf_gradients(global_psf_model, np.c_[state.x, state.y], offsets,
                                                     section_diff_images[0][2], stamp_size=stamp_size)

        num_dx = num_dy = den_dx = den_dy = np.zeros(Nsrc)
        for k in range(Nexp):
            M = M_list[k]
            model = M @ state.flux_time[:, k]
            r = section_diff_images[k][0] - model
            f = state.flux_time[:, k]
            w = section_diff_images[k][1]
            dfdx = dMdx_list[k].multiply(f[None, :])
            dfdy = dMdy_list[k].multiply(f[None, :])
            num_dx += (w[:, None] * dfdx).multiply(r[:, None]).sum(axis=0).A.ravel()
            den_dx += (w[:, None] * dfdx).power(2).sum(axis=0).A.ravel()
            num_dy += (w[:, None] * dfdy).multiply(r[:, None]).sum(axis=0).A.ravel()
            den_dy += (w[:, None] * dfdy).power(2).sum(axis=0).A.ravel()

            log_file.write(f"Gradients calculated for exposure {k}\n")
            log_file.flush()

        dx = (num_dx / (den_dx + 1e-8)) * config.get("var_position_damping", 0.3)
        dy = (num_dy / (den_dy + 1e-8)) * config.get("var_position_damping", 0.3)
        dx = np.clip(dx, -0.3, 0.3)
        dy = np.clip(dy, -0.3, 0.3)
        state.x += dx
        state.y += dy

        log_file.write(f"  Position update: max |dx|,|dy| = {max(np.abs(dx).max(), np.abs(dy).max()):.6f}\n")
        log_file.flush()

    # Write final fluxes
    flux_file = os.path.join(var_subdir, f"{os.path.splitext(pos_root)[0]}{label}_fluxes.txt")
    header = "source_id," + ",".join([f"epoch_{i}" for i in range(Nexp)])
    out_data = np.c_[np.arange(Nsrc), state.flux_time.T]
    np.savetxt(flux_file, out_data, header=header, comments="", fmt=["%d"] + ["%.6f"]*Nexp)

    log_file.close()
    print(f"Section {label} photometry complete → {flux_file}")


def run_variable_photometry(config: dict):
    outdir = config["output_dir"]
    nsplit = config.get("image_splits", 1)
    Nexp = config.get("n_images", 192)

    psf_model = GriddedPSFModel.read(config["psf_file"])

    sections = [f"_{i}_{j}" for i in range(nsplit) for j in range(nsplit)]

    worker = partial(process_section_var, config=config, global_psf_model=psf_model)

    nproc = config.get("n_processes", 1)
    if nproc > 1:
        with Pool(nproc) as pool:
            pool.map(worker, sections)
    else:
        for lab in sections:
            worker(lab)

    print("All sections finished — variable photometry complete.")


if __name__ == "__main__":
    import json
    if len(sys.argv) < 2:
        print("Usage: python -m dazzle.var_photometry <config.json>")
        sys.exit(1)
    with open(sys.argv[1]) as f:
        config = json.load(f)
    run_variable_photometry(config)
