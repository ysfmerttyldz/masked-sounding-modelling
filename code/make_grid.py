"""Regional depth of the plain U-Net on a global grid of 5 arc minutes, 75 S to 75 N.

usage: python make_grid.py out.nc [weights]
"""
import sys

import netCDF4
import numpy as np
from scipy.spatial import cKDTree

import msn
from apply import load_network, regional_depth

out = sys.argv[1]
weights = sys.argv[2] if len(sys.argv) > 2 else "../weights/plain_unet_1.pt"
ship = np.load("data/g5.npz")["ship"]                   # mean sounding of each cell, positive on land
lat, lon = -80 + (np.arange(1920) + .5) / 12, -180 + (np.arange(4320) + .5) / 12
LA, LO = np.meshgrid(lat, lon, indexing="ij")
keep = abs(lat) < 75
sea = ~(ship > 0) & keep[:, None]

z = np.full(ship.shape, np.nan, "f4")
z[sea] = regional_depth(load_network(weights), msn.Data(), LA[sea], LO[sea], log=200)

sphere = lambda a, o: np.stack([np.cos(np.radians(a)) * np.cos(np.radians(o)), np.cos(np.radians(a)) * np.sin(np.radians(o)), np.sin(np.radians(a))], 1)
known = ship < 0
chord = cKDTree(sphere(LA[known], LO[known])).query(sphere(LA[sea], LO[sea]), workers=4)[0]
dist = np.full(ship.shape, np.nan, "f4")
dist[sea] = 2 * 6371 * np.arcsin(np.clip(chord / 2, 0, 1))
use = ((dist > 25) & (LA < 20)).astype("i1")

o = netCDF4.Dataset(out, "w")
o.title = "Regional depth of the seafloor from masked sounding modelling (plain U-Net)"
o.comment = "Use it only where recommended = 1. Replace the regional part of a map with the same Gaussian filter (half gain at 135 km)."
o.createDimension("lat", int(keep.sum())); o.createDimension("lon", 4320)
for n, v in (("lat", lat[keep]), ("lon", lon)):
    o.createVariable(n, "f8", (n,))[:] = v
for n, v, t, u in (("regional_depth", np.round(z, 1), "regional depth, negative below sea level", "m"), ("distance", np.round(dist, 1), "distance to the nearest cell with a training sounding", "km")):
    w = o.createVariable(n, "f4", ("lat", "lon"), zlib=True, complevel=6, fill_value=np.nan)
    w[:] = v[keep]; w.long_name = t; w.units = u
w = o.createVariable("recommended", "i1", ("lat", "lon"), zlib=True); w[:] = use[keep]
w.long_name = "1 between 75 S and 20 N and more than 25 km from a training sounding"
o.close()
print("grid written", out)
