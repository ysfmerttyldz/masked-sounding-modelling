"""Run the trained networks and read their regional depth at any position.

All scripts are started from the folder `code`. They need the prepared inputs
data/g5.npz, data/swot5.npz and data/donors.npy (see README, step 1).
"""
import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import map_coordinates

import msn                      # network, inputs and training (the file used in the paper)

WINDOW_DEG = 0.6                # one window is centred in every cell of 0.6 degrees


def load_network(path):
    """Full method (with attention) or plain U-Net, recognised from the file."""
    state = torch.load(path, map_location=msn.dev)
    net = msn.Net(28, att="pos" in state).to(msn.dev, memory_format=torch.channels_last)
    net.load_state_dict(state)
    return net.eval()


def window_cells(lat, lon):
    """Group the points by cells of 0.6 degrees. Returns the centres and the points of each."""
    r = WINDOW_DEG
    a = np.floor((lat + 80) / r).astype(np.int64)
    b = np.floor((lon + 180) / (r / np.cos(np.radians((a + .5) * r - 80)))).astype(np.int64)
    key, inv = np.unique(a * 10000 + b, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    start = np.r_[0, np.cumsum(np.bincount(inv))]
    clat = (key // 10000 + .5) * r - 80
    clon = (key % 10000 + .5) * r / np.cos(np.radians(clat)) - 180
    return np.c_[clat, clon], order, start


def window_position(centre, lat, lon):
    """Row and column of points in a window (azimuthal equidistant, 10 km cells)."""
    f0, f1, dl = np.radians(centre[0]), np.radians(lat), np.radians(lon - centre[1])
    c = np.arccos(np.clip(np.sin(f0) * np.sin(f1) + np.cos(f0) * np.cos(f1) * np.cos(dl), -1, 1))
    k = np.where(c < 1e-9, 1, c / np.maximum(np.sin(c), 1e-12)) * 6371
    y = k * (np.cos(f0) * np.sin(f1) - np.sin(f0) * np.cos(f1) * np.cos(dl))
    x = k * np.cos(f1) * np.sin(dl)
    return [y / 10 + 80, x / 10 + 80]


def regional_depth(net, data, lat, lon, batch=20, log=0):
    """Regional depth G*z of our network (m, negative below sea level) at the points."""
    lat, lon = np.asarray(lat, "f8"), np.asarray(lon, "f8")
    centres, order, start = window_cells(lat, lon)
    out = np.full(len(lat), np.nan, "f4")
    for q in range(0, len(centres), batch):
        maps = msn.predict(net, data, centres[q:q + batch], None, B=batch)[0]
        for h, s in enumerate(range(q, min(q + batch, len(centres)))):
            k = order[start[s]:start[s + 1]]
            out[k] = map_coordinates(maps[h], window_position(centres[s], lat[k], lon[k]), order=1, mode="nearest")
        if log and (q // batch) % log == 0:
            print(q, "of", len(centres), "windows", flush=True)
    return out


@torch.no_grad()
def published_regional_depth(data, grid5, lat, lon, batch=20):
    """Regional depth G*d of a published map, given as its averages on the 5 arc-minute grid."""
    lat, lon = np.asarray(lat, "f8"), np.asarray(lon, "f8")
    g = torch.tensor(grid5, device=msn.dev)
    centres, order, start = window_cells(lat, lon)
    out = np.full(len(lat), np.nan, "f4")
    for q in range(0, len(centres), batch):
        c = torch.tensor(centres[q:q + batch], dtype=torch.float32, device=msn.dev)
        i, j, ok = data.idx(c)
        z = torch.where(ok, data.full[i, j], 9e4)
        land = (z > 0) & (z < 8e4)
        x = torch.nan_to_num(torch.where(land, z, g[i, j]).float())
        low = msn.gauss(F.pad(x[:, None], (80,) * 4, mode="replicate"), msn.SIG)[:, 0, 80:-80, 80:-80].cpu().numpy()
        for h, s in enumerate(range(q, min(q + batch, len(centres)))):
            k = order[start[s]:start[s + 1]]
            out[k] = map_coordinates(low[h], window_position(centres[s], lat[k], lon[k]), order=1, mode="nearest")
    return out
