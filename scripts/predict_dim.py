"""Predict building outlines on a folder of small LiDAR / point cloud files (.las/.laz) with Pix2Poly.

Each file is expected to hold the points of one building, clipped to its bounding box.
The bounding box is stretched (independently in x and y) to fill the model's 56 m x 56 m window,
minus a small margin, so every building is seen in exactly one window with no empty space around it.
Predicted outlines are mapped back with the inverse stretch, so they come out at the building's
true size and position. All outlines are written to one GeoJSON file, tagged with the source file name.

Run from the repo root (config: config/predict_dim.yaml):
    python scripts/predict_dim.py input_dir=/path/to/dim_classified
"""

import glob
import json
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

# shared helpers (scripts/ is on sys.path when running scripts/predict_dim.py)
from predict_copc import normalize_tile, pixel_to_map

# fraction of the window the stretched bounding box fills (keeps walls off the window edge)
MARGIN = 0.9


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


def fit_to_window(xyz, window_m):
    """Stretch x and y independently around the bounding-box center so the box fills
    MARGIN * window_m on both axes. Returns the stretched points, the center and the
    per-axis scale; the inverse is center + (p - center) / scale."""
    mn, mx = xyz[:, :2].min(axis=0), xyz[:, :2].max(axis=0)
    center = (mn + mx) / 2
    extent = np.maximum(mx - mn, 1e-6)
    scale = MARGIN * window_m / extent
    out = xyz.copy()
    out[:, :2] = center + (xyz[:, :2] - center) * scale
    return out, center, scale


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

    # ---- one stretched window per file ----
    window_m = cfg.experiment.encoder.in_size * cfg.gsd
    jobs = []  # (file index, center, scale, normalized points)
    crs = None
    for f_idx, path in enumerate(files):
        xyz, file_crs = load_points(path, cfg.drop_noise)
        if crs is None:
            crs = file_crs
        elif file_crs is not None and file_crs != crs:
            logger.warning(f"{os.path.basename(path)} has a different CRS than the first file; output uses the first one")
        if len(xyz) < cfg.min_points:
            logger.warning(f"{os.path.basename(path)}: fewer than {cfg.min_points} points, skipped")
            continue
        stretched, center, scale = fit_to_window(xyz, window_m)
        x0, y0 = center - window_m / 2
        jobs.append((f_idx, center, scale, normalize_tile(stretched, x0, y0, cfg)))
        logger.info(f"{os.path.basename(path)}: {len(xyz)} points, scale x {scale[0]:.2f}, y {scale[1]:.2f}")
    logger.info(f"{len(files)} files -> {len(jobs)} windows")

    # ---- inference ----
    per_file = [[] for _ in files]
    t0 = time.time()
    with torch.no_grad():
        for start in tqdm(range(0, len(jobs), cfg.batch_size), desc="Predicting"):
            batch = jobs[start:start + cfg.batch_size]
            lidar = torch.nested.nested_tensor([j[3] for j in batch], layout=torch.jagged).to(predictor.device)
            batch_polygons = predictor.batch_to_polygons(None, lidar, predictor.model, predictor.tokenizer)

            for (f_idx, center, scale, _), polys in zip(batch, batch_polygons):
                x0, y0 = center - window_m / 2
                for p in polys:
                    p = p.cpu().numpy() if torch.is_tensor(p) else np.asarray(p)
                    if len(p) < 3:
                        continue
                    xy = pixel_to_map(p, x0, y0, cfg)        # stretched map coordinates
                    xy = center + (xy - center) / scale       # undo the stretch
                    geom = Polygon(xy)
                    if not geom.is_valid:
                        geom = geom.buffer(0)
                    for part in getattr(geom, "geoms", [geom]):
                        if not part.is_empty and part.area > 0:
                            per_file[f_idx].append(part)
    logger.info(f"Inference took {time.time() - t0:.1f} s")

    # ---- per file: select, collect ----
    out = []
    for f_idx, path in enumerate(files):
        geoms = sorted(per_file[f_idx], key=lambda g: g.area, reverse=True)
        if cfg.keep == "largest":
            geoms = geoms[:1]
        name = os.path.splitext(os.path.basename(path))[0]
        if not geoms:
            logger.warning(f"{name}: no building detected")
        for rank, g in enumerate(geoms):
            out.append({
                "type": "Feature",
                "geometry": mapping(g),
                "properties": {
                    "file": name,
                    "rank": rank,  # 0 = largest polygon of this file
                    "area_m2": round(g.area, 2),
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
