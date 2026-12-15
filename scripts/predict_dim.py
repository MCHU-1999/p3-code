"""Predict building outlines on a folder of small LiDAR / point cloud files (.las/.laz) with Pix2Poly.

Each file is expected to hold the points of one building, clipped to its bounding box.
The building is centered in the model's 56 m x 56 m window; buildings larger than that are
covered by a grid of windows centered on the building, and parts cut by window borders are
merged. All outlines are written to one GeoJSON file, tagged with the source file name.

Run from the repo root (config: config/predict_dim.yaml):
    python scripts/predict_dim.py input_dir=/path/to/dim_classified
"""

import glob
import json
import math
import os
import time

import hydra
import numpy as np
import laspy
import torch
from shapely.geometry import Polygon, mapping
from tqdm import tqdm

from pixelspointspolygons.predict import Pix2PolyPredictor
from pixelspointspolygons.misc.shared_utils import setup_hydraconf

# shared tiling helpers (scripts/ is on sys.path when running scripts/predict_dim.py)
from predict_copc import normalize_tile, pixel_to_map, merge_across_borders


def load_points(path, drop_noise):
    las = laspy.read(path)
    xyz = np.vstack((las.x, las.y, las.z)).T  # float64, map coordinates
    if drop_noise and "classification" in las.point_format.dimension_names:
        xyz = xyz[~np.isin(np.asarray(las.classification), [7, 18])]  # ASPRS noise classes
    try:
        crs = las.header.parse_crs()
    except Exception:  # pyproj missing or unreadable CRS
        crs = None
    return xyz, crs


def make_windows(xyz, window_m, min_points):
    """Cover the building's bounding box with the smallest grid of windows, centered on it.
    Returns the grid origin and a list of (ix, iy, point_indices)."""
    mn, mx = xyz[:, :2].min(axis=0), xyz[:, :2].max(axis=0)
    n = np.maximum(np.ceil((mx - mn) / window_m), 1).astype(int)
    origin = (mn + mx) / 2 - n * window_m / 2
    cell = np.floor((xyz[:, :2] - origin) / window_m).astype(int)
    cell = np.clip(cell, 0, n - 1)  # points exactly on the max edge
    windows = []
    for ix in range(n[0]):
        for iy in range(n[1]):
            idx = np.flatnonzero((cell[:, 0] == ix) & (cell[:, 1] == iy))
            if len(idx) >= min_points:
                windows.append((ix, iy, idx))
    return origin, windows


@hydra.main(config_path="../config", config_name="predict_dim", version_base="1.3")
def main(cfg):

    setup_hydraconf(cfg)

    if cfg.experiment.model.name != "pix2poly" or cfg.experiment.encoder.use_images:
        raise ValueError("This script supports LiDAR-only Pix2Poly experiments (e.g. experiment=p2p_lidar).")
    files = sorted(glob.glob(os.path.join(cfg.input_dir, cfg.pattern)))
    if not files:
        raise FileNotFoundError(f"No files matching {cfg.pattern} in {cfg.input_dir}")
    if cfg.keep not in ("all", "largest"):
        raise ValueError("keep must be 'all' or 'largest'")

    outfile = cfg.output_file or os.path.abspath(cfg.input_dir).rstrip("/") + "_buildings.geojson"

    predictor = Pix2PolyPredictor(cfg, local_rank=0, world_size=1)
    logger = predictor.logger
    predictor.setup_model()
    predictor.load_checkpoint()

    # ---- cut every file into windows ----
    window_m = cfg.experiment.encoder.in_size * cfg.gsd
    jobs = []      # (file index, ix, iy, x0, y0, normalized points)
    origins = []   # grid origin per file
    crs = None
    for f_idx, path in enumerate(files):
        xyz, file_crs = load_points(path, cfg.drop_noise)
        if crs is None:
            crs = file_crs
        elif file_crs is not None and file_crs != crs:
            logger.warning(f"{os.path.basename(path)} has a different CRS than the first file; output uses the first one")
        origin, windows = make_windows(xyz, window_m, cfg.min_points)
        origins.append(origin)
        if not windows:
            logger.warning(f"{os.path.basename(path)}: fewer than {cfg.min_points} points, skipped")
        for ix, iy, idx in windows:
            x0, y0 = origin[0] + ix * window_m, origin[1] + iy * window_m
            jobs.append((f_idx, ix, iy, x0, y0, normalize_tile(xyz[idx], x0, y0, cfg)))
    logger.info(f"{len(files)} files -> {len(jobs)} windows of {window_m:.0f} m x {window_m:.0f} m")

    # ---- inference ----
    per_file = [[] for _ in files]
    t0 = time.time()
    with torch.no_grad():
        for start in tqdm(range(0, len(jobs), cfg.batch_size), desc="Predicting"):
            batch = jobs[start:start + cfg.batch_size]
            lidar = torch.nested.nested_tensor([j[5] for j in batch], layout=torch.jagged).to(predictor.device)
            batch_polygons = predictor.batch_to_polygons(None, lidar, predictor.model, predictor.tokenizer)

            for (f_idx, ix, iy, x0, y0, _), polys in zip(batch, batch_polygons):
                for p in polys:
                    p = p.cpu().numpy() if torch.is_tensor(p) else np.asarray(p)
                    if len(p) < 3:
                        continue
                    geom = Polygon(pixel_to_map(p, x0, y0, cfg))
                    if not geom.is_valid:
                        geom = geom.buffer(0)
                    for part in getattr(geom, "geoms", [geom]):
                        if not part.is_empty and part.area > 0:
                            per_file[f_idx].append({"geom": part, "tile": (ix, iy)})
    logger.info(f"Inference took {time.time() - t0:.1f} s")

    # ---- per file: merge window borders, select, collect ----
    out = []
    for f_idx, path in enumerate(files):
        feats = per_file[f_idx]
        if cfg.merge_border_polygons and len({f["tile"] for f in feats}) > 1:
            feats = merge_across_borders(feats, window_m, origins[f_idx], cfg.merge_tolerance)
        feats = sorted(feats, key=lambda f: f["geom"].area, reverse=True)
        if cfg.keep == "largest":
            feats = feats[:1]
        name = os.path.splitext(os.path.basename(path))[0]
        if not feats:
            logger.warning(f"{name}: no building detected")
        for rank, f in enumerate(feats):
            out.append({
                "type": "Feature",
                "geometry": mapping(f["geom"]),
                "properties": {
                    "file": name,
                    "rank": rank,  # 0 = largest polygon of this file
                    "area_m2": round(f["geom"].area, 2),
                    "merged": len(f.get("merged_from_tiles", [])) > 1,
                },
            })

    fc = {"type": "FeatureCollection", "features": out}
    if crs is not None:
        # non-standard but understood by QGIS / GDAL; GeoJSON otherwise assumes WGS84
        epsg = crs.to_epsg()
        fc["crs"] = {"type": "name", "properties": {"name": f"urn:ogc:def:crs:EPSG::{epsg}" if epsg else crs.to_string()}}
    else:
        logger.warning("No CRS found in the input files (or pyproj is missing); output has no CRS tag.")
    with open(outfile, "w") as fp:
        json.dump(fc, fp)
    logger.info(f"Saved {len(out)} polygons from {len(files)} files to {outfile}")


if __name__ == "__main__":
    main()
