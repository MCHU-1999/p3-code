"""Predict building polygons on one large LiDAR file (e.g. a COPC .laz tile) with Pix2Poly.

The pretrained models only see 224 x 224 px windows at 0.25 m GSD (56 m x 56 m), so the
point cloud is cut into a grid of 56 m tiles, each tile is normalized exactly like the
P3 training data, tiles are run through the model in batches, and the predicted polygons
are transformed back to the file's map coordinates and written to one GeoJSON file.

Run from the repo root (config: config/predict_copc.yaml):
    python scripts/predict_copc.py input_file=/path/to/tile.copc.laz
"""

import json
import os
import time

import hydra
import laspy
import numpy as np
import torch
from shapely.geometry import Polygon, mapping
from shapely.ops import unary_union
from shapely.strtree import STRtree
from tqdm import tqdm

from pixelspointspolygons.predict import Pix2PolyPredictor
from pixelspointspolygons.misc.shared_utils import setup_hydraconf


# --------------------------------------------------------------------------- #
# Point cloud -> tiles
# --------------------------------------------------------------------------- #

def load_points(cfg, logger):
    las = laspy.read(cfg.input_file)
    xyz = np.vstack((las.x, las.y, las.z)).T  # float64, map coordinates
    logger.info(f"Loaded {len(xyz):,} points from {cfg.input_file}")

    if cfg.drop_noise and "classification" in las.point_format.dimension_names:
        keep = ~np.isin(np.asarray(las.classification), [7, 18])
        logger.info(f"Dropped {np.count_nonzero(~keep):,} noise points (classes 7, 18)")
        xyz = xyz[keep]

    try:
        crs = las.header.parse_crs()
    except Exception:  # pyproj missing or no CRS in header
        crs = None
    return xyz, crs


def make_tiles(xyz, tile_m, min_points):
    """Assign every point to a cell of a regular tile_m grid anchored at the data's min corner.
    Returns the grid origin and a list of (ix, iy, point_indices)."""
    origin = xyz[:, :2].min(axis=0)
    cell = np.floor((xyz[:, :2] - origin) / tile_m).astype(np.int64)
    # group point indices by cell
    order = np.lexsort((cell[:, 1], cell[:, 0]))
    cell_sorted = cell[order]
    breaks = np.flatnonzero(np.any(np.diff(cell_sorted, axis=0) != 0, axis=1)) + 1
    tiles = []
    for idx in np.split(order, breaks):
        if len(idx) >= min_points:
            ix, iy = cell[idx[0]]
            tiles.append((int(ix), int(iy), idx))
    return origin, tiles


def normalize_tile(pts, x0, y0, cfg):
    """Same transform as P3Dataset.load_lidar_points: map meters -> pixel coords in [0, in_size],
    y flipped so row 0 is the tile's north edge, z min-max scaled to [0, in_voxel_size.z]."""
    size = cfg.experiment.encoder.in_size
    z_max = cfg.experiment.encoder.in_voxel_size.z

    out = np.empty_like(pts, dtype=np.float32)
    out[:, 0] = (pts[:, 0] - x0) / cfg.gsd
    out[:, 1] = size - (pts[:, 1] - y0) / cfg.gsd
    z = pts[:, 2]
    z_range = z.max() - z.min()
    out[:, 2] = (z - z.min()) / z_range * z_max if z_range > 0 else 0.0
    out[:, 0] = np.clip(out[:, 0], 0, size)
    out[:, 1] = np.clip(out[:, 1], 0, size)
    return torch.from_numpy(out)


def pixel_to_map(poly_px, x0, y0, cfg):
    """Inverse of normalize_tile for polygon vertices (x_px, y_px) -> (X, Y) in map coordinates."""
    size = cfg.experiment.encoder.in_size
    xy = np.asarray(poly_px, dtype=np.float64)
    X = x0 + xy[:, 0] * cfg.gsd
    Y = y0 + (size - xy[:, 1]) * cfg.gsd
    return np.column_stack((X, Y))


# --------------------------------------------------------------------------- #
# Merge buildings cut by tile borders
# --------------------------------------------------------------------------- #

def merge_across_borders(features, tile_m, origin, tol):
    """Union polygons from *different* tiles that touch a shared tile border and lie within
    `tol` meters of each other. Polygons away from borders are left untouched."""

    def near_border(f):
        x0 = origin[0] + f["tile"][0] * tile_m
        y0 = origin[1] + f["tile"][1] * tile_m
        minx, miny, maxx, maxy = f["geom"].bounds
        return (minx - x0 < tol or miny - y0 < tol or
                x0 + tile_m - maxx < tol or y0 + tile_m - maxy < tol)

    border = [i for i, f in enumerate(features) if near_border(f)]
    if not border:
        return features

    buffered = [features[i]["geom"].buffer(tol) for i in border]
    tree = STRtree(buffered)

    parent = list(range(len(border)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a, geom in enumerate(buffered):
        for b in tree.query(geom):
            b = int(b)
            if b <= a or features[border[a]]["tile"] == features[border[b]]["tile"]:
                continue
            if geom.intersects(buffered[b]):
                parent[find(a)] = find(b)

    groups = {}
    for a in range(len(border)):
        groups.setdefault(find(a), []).append(a)

    border_set = set(border)
    merged = [f for i, f in enumerate(features) if i not in border_set]
    for members in groups.values():
        if len(members) == 1:
            merged.append(features[border[members[0]]])
            continue
        geom = unary_union([buffered[m] for m in members]).buffer(-tol)
        tiles = sorted({features[border[m]]["tile"] for m in members})
        for part in getattr(geom, "geoms", [geom]):
            if not part.is_empty and part.area > 0:
                merged.append({"geom": part, "tile": tiles[0], "merged_from_tiles": tiles})
    return merged


# --------------------------------------------------------------------------- #
# Output
# --------------------------------------------------------------------------- #

def write_geojson(features, crs, outfile):
    fc = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "geometry": mapping(f["geom"]),
                "properties": {
                    "id": i,
                    "tile_x": f["tile"][0],
                    "tile_y": f["tile"][1],
                    "area_m2": round(f["geom"].area, 2),
                    "merged": len(f.get("merged_from_tiles", [])) > 1,
                },
            }
            for i, f in enumerate(features)
        ],
    }
    if crs is not None:
        # non-standard but understood by QGIS / GDAL; GeoJSON otherwise assumes WGS84
        epsg = crs.to_epsg()
        name = f"urn:ogc:def:crs:EPSG::{epsg}" if epsg else crs.to_string()
        fc["crs"] = {"type": "name", "properties": {"name": name}}
    with open(outfile, "w") as fp:
        json.dump(fc, fp)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

@hydra.main(config_path="../config", config_name="predict_copc", version_base="1.3")
def main(cfg):

    setup_hydraconf(cfg)

    if cfg.experiment.model.name != "pix2poly" or cfg.experiment.encoder.use_images:
        raise ValueError("This script supports LiDAR-only Pix2Poly experiments (e.g. experiment=p2p_lidar).")
    if not os.path.isfile(cfg.input_file):
        raise FileNotFoundError(cfg.input_file)

    outfile = cfg.output_file
    if outfile is None:
        stem = os.path.basename(cfg.input_file).split(".")[0]
        outfile = os.path.join(os.path.dirname(os.path.abspath(cfg.input_file)), f"{stem}_buildings.geojson")

    predictor = Pix2PolyPredictor(cfg, local_rank=0, world_size=1)
    logger = predictor.logger

    # ---- model ----
    predictor.setup_model()
    predictor.load_checkpoint()

    # ---- data ----
    tile_m = cfg.experiment.encoder.in_size * cfg.gsd
    xyz, crs = load_points(cfg, logger)
    origin, tiles = make_tiles(xyz, tile_m, cfg.min_points)
    logger.info(f"{len(tiles)} tiles of {tile_m:.0f} m x {tile_m:.0f} m with >= {cfg.min_points} points")
    if crs is None:
        logger.warning("No CRS found in the LAS header; output coordinates are in the file's units without a CRS tag.")

    # ---- inference ----
    features = []
    t0 = time.time()
    with torch.no_grad():
        for start in tqdm(range(0, len(tiles), cfg.batch_size), desc="Predicting"):
            batch_tiles = tiles[start:start + cfg.batch_size]
            corners = [(origin[0] + ix * tile_m, origin[1] + iy * tile_m) for ix, iy, _ in batch_tiles]

            lidar = [normalize_tile(xyz[idx], x0, y0, cfg) for (_, _, idx), (x0, y0) in zip(batch_tiles, corners)]
            lidar = torch.nested.nested_tensor(lidar, layout=torch.jagged).to(predictor.device)

            batch_polygons = predictor.batch_to_polygons(None, lidar, predictor.model, predictor.tokenizer)

            for (ix, iy, _), (x0, y0), polys in zip(batch_tiles, corners, batch_polygons):
                for p in polys:
                    p = p.cpu().numpy() if torch.is_tensor(p) else np.asarray(p)
                    if len(p) < 3:
                        continue
                    geom = Polygon(pixel_to_map(p, x0, y0, cfg))
                    if not geom.is_valid:
                        geom = geom.buffer(0)
                    if geom.is_empty or geom.area <= 0:
                        continue
                    for part in getattr(geom, "geoms", [geom]):
                        features.append({"geom": part, "tile": (ix, iy)})

    logger.info(f"Predicted {len(features)} polygons in {time.time() - t0:.1f} s")

    if cfg.merge_border_polygons:
        n = len(features)
        features = merge_across_borders(features, tile_m, origin, cfg.merge_tolerance)
        logger.info(f"Border merge: {n} -> {len(features)} polygons")

    write_geojson(features, crs, outfile)
    logger.info(f"Saved {len(features)} building polygons to {outfile}")


if __name__ == "__main__":
    main()
