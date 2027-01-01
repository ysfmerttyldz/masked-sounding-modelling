"""Run the trained networks and read their regional depth at any position.

All scripts are started from the folder `code`. They need the prepared inputs
data/g5.npz, data/swot5.npz and data/donors.npy (see README, step 1).
"""
import os

import netCDF4
import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree

import msn                      # network, inputs and training (the file used in the paper)

WINDOW_DEG = 0.6                # distance between the centres of neighbouring windows
MIN_KM, MAX_KM = 25, 133        # distance to a training sounding: the improvement is shown from 25 km on, and the blind test south of 20 N ends at 133 km
NORTH = 20                      # northern limit of the recommended area
LAT5, LON5 = -80 + (np.arange(1920) + .5) / 12, -180 + (np.arange(4320) + .5) / 12
OTHER_INPUTS = ("control_standard", "control_smooth", "msn_fstd", "msn_fsm")


def load_network(path):
    """Full method (with attention) or plain U-Net, recognised from the file."""
    if os.path.basename(path).startswith(OTHER_INPUTS):
        raise ValueError(f"{path} was trained with other inputs. Use standard.py or smooth.py for it, see docs/reproduce.md")
    state = torch.load(path, map_location=msn.dev)
    net = msn.Net(28, att="pos" in state).to(msn.dev, memory_format=torch.channels_last)
    net.load_state_dict(state)
    return net.eval()


def window_cells(lat, lon):
    """The four windows around every point and their weights.

    The weights change linearly between the window centres, so that the result has
    no steps. Returns the centres, the order of the (point, window) pairs, the start
    of each window in this order, and the weights of the pairs.
    """
    r = WINDOW_DEG
    u = (lat + 80) / r - .5
    key, weight = [], []
    for da in (0, 1):
        a = np.floor(u).astype(np.int64) + da
        wa = np.where(da, u - np.floor(u), 1 - u + np.floor(u))
        n = np.round(360 * np.cos(np.radians((a + .5) * r - 80)) / r).astype(np.int64)      # windows in this row
        v = (lon + 180) / 360 * n - .5
        for db in (0, 1):
            key.append(a * 10000 + (np.floor(v).astype(np.int64) + db) % n)
            weight.append(wa * np.where(db, v - np.floor(v), 1 - v + np.floor(v)))
    key, inv = np.unique(np.concatenate(key), return_inverse=True)
    order = np.argsort(inv, kind="stable")
    start = np.r_[0, np.cumsum(np.bincount(inv))]
    clat = (key // 10000 + .5) * r - 80
    clon = (key % 10000 + .5) * 360 / np.round(360 * np.cos(np.radians(clat)) / r) - 180
    return np.c_[clat, clon], order, start, np.concatenate(weight)


def window_position(centre, lat, lon):
    """Row and column of points in a window (azimuthal equidistant, 10 km cells)."""
    f0, f1, dl = np.radians(centre[0]), np.radians(lat), np.radians(lon - centre[1])
    c = np.arccos(np.clip(np.sin(f0) * np.sin(f1) + np.cos(f0) * np.cos(f1) * np.cos(dl), -1, 1))
    k = np.where(c < 1e-9, 1, c / np.maximum(np.sin(c), 1e-12)) * 6371
    y = k * (np.cos(f0) * np.sin(f1) - np.sin(f0) * np.cos(f1) * np.cos(dl))
    x = k * np.cos(f1) * np.sin(dl)
    return [y / 10 + 80, x / 10 + 80]


def map_axes(f):
    """Name of the depth variable, latitude and longitude of an open map."""
    name = [k for k in f.variables if f[k].ndim == 2][0]
    axis = lambda *names: np.asarray(f[[k for k in f.variables if k in names][0]][:], "f8")
    lat, lon = axis("lat", "y", "latitude"), axis("lon", "x", "longitude")
    assert lat[0] < lat[-1] and lon[0] < -179, "latitude must increase and longitude must start at -180"
    return name, lat, lon


def average5(path, south=-80, north=80):
    """Averages of a map on the 5 arc-minute grid. Cells without a value are NaN."""
    with netCDF4.Dataset(path) as f:
        name, lat, lon = map_axes(f)
        total, count = np.zeros((1920, 4320)), np.zeros((1920, 4320))
        col = np.floor((lon + 180) * 12).astype(int) % 4320
        rows = np.where((lat > max(south, -80)) & (lat < min(north, 80)))[0]
        for a in range(rows[0], rows[-1] + 1, 300):
            v = np.ma.filled(f[name][a:min(a + 300, rows[-1] + 1)], np.nan).astype("f4")
            r5 = np.floor((lat[a:a + len(v)] + 80) * 12).astype(int)
            good = np.isfinite(v)
            for r in np.unique(r5):
                q = r5 == r
                total[r] += np.bincount(col, np.where(good[q], v[q], 0).sum(0), 4320)
                count[r] += np.bincount(col, good[q].sum(0), 4320)
    return np.where(count > 0, total / np.maximum(count, 1), np.nan).astype("f4")


def sounding_distance(ship, lat, lon):
    """Distance (km) to the nearest 5 arc-minute cell with a training sounding."""
    xyz = lambda a, o: np.stack([np.cos(np.radians(a)) * np.cos(np.radians(o)), np.cos(np.radians(a)) * np.sin(np.radians(o)), np.sin(np.radians(a))], 1)
    i, j = np.where(ship < 0)
    chord = cKDTree(xyz(LAT5[i], LON5[j])).query(xyz(np.asarray(lat, "f8"), np.asarray(lon, "f8")), workers=4)[0]
    return 2 * 6371 * np.arcsin(np.clip(chord / 2, 0, 1))


def recommended(lat, distance, depth):
    """Where the correction is recommended. `depth` is the regional depth of our network."""
    return (np.asarray(lat) > -75) & (np.asarray(lat) < NORTH) & (distance > MIN_KM) & (distance <= MAX_KM) & (depth < 0)


def read_windows(maps, lat, lon, batch, log=0):
    """Weighted mean of the four windows around every point. `maps` gives the maps of some centres."""
    lat, lon = np.asarray(lat, "f8"), np.asarray(lon, "f8")
    centres, order, start, weight = window_cells(lat, lon)
    out = np.zeros(len(lat))
    for q in range(0, len(centres), batch):
        m = maps(centres[q:q + batch])
        for h, s in enumerate(range(q, min(q + batch, len(centres)))):
            k = order[start[s]:start[s + 1]]
            p = k % len(lat)                        # every point occurs at most once in a window
            out[p] += weight[k] * map_coordinates(m[h], window_position(centres[s], lat[p], lon[p]), order=1, mode="nearest")
        if log and (q // batch) % log == 0:
            print(q, "of", len(centres), "windows", flush=True)
    return out.astype("f4")


def regional_depth(net, data, lat, lon, batch=20, log=0):
    """Regional depth G*z of our network (m, negative below sea level) at the points."""
    return read_windows(lambda c: msn.predict(net, data, c, None, B=batch)[0], lat, lon, batch, log)


@torch.no_grad()
def published_regional_depth(data, grid5, lat, lon, batch=20):
    """Regional depth G*d of a published map, given as its averages on the 5 arc-minute grid.

    Gaps must be filled before, because an empty cell would otherwise count as a depth of 0 m."""
    g = torch.tensor(grid5, device=msn.dev)

    def maps(centres):
        i, j, ok = data.idx(torch.tensor(centres, dtype=torch.float32, device=msn.dev))
        z = torch.where(ok, data.full[i, j], 9e4)
        land = (z > 0) & (z < 8e4)
        x = torch.where(land, z, g[i, j]).float()
        if torch.isnan(x[ok]).any():
            raise ValueError("the map has gaps in this area, fill them first (see correct_map.py)")
        x = torch.nan_to_num(x)                    # only cells beyond 80 degrees are left
        return msn.gauss(F.pad(x[:, None], (80,) * 4, mode="replicate"), msn.SIG)[:, 0, 80:-80, 80:-80].cpu().numpy()

    return read_windows(maps, lat, lon, batch)
