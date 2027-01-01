"""Regional depth of the plain U-Net on a global grid of 5 arc minutes, 75 S to 75 N.

usage: python make_grid.py out.nc [weights]

The sea is taken from the published map bench/SIO_DNN.nc, because the soundings
contain no land heights in the interior of Antarctica.
"""
import sys

import netCDF4
import numpy as np

import msn
from apply import LAT5, LON5, average5, load_network, recommended, regional_depth, sounding_distance

out = sys.argv[1]
weights = sys.argv[2] if len(sys.argv) > 2 else "../weights/plain_unet_1.pt"
ship = np.load("data/g5.npz")["ship"]                   # mean sounding of each cell, positive on land
LA, LO = np.meshgrid(LAT5, LON5, indexing="ij")
keep = abs(LAT5) < 75
sea = (average5("bench/SIO_DNN.nc") < 0) & ~(ship > 0) & keep[:, None]

z = np.full(ship.shape, np.nan, "f4")
z[sea] = regional_depth(load_network(weights), msn.Data(), LA[sea], LO[sea], log=200)
dist = np.full(ship.shape, np.nan, "f4")
dist[sea] = sounding_distance(ship, LA[sea], LO[sea])
use = (sea & recommended(LA, dist, z)).astype("i1")

o = netCDF4.Dataset(out, "w")
o.title = "Regional depth of the seafloor from masked sounding modelling (plain U-Net)"
o.version = "1.0.2"
o.comment = "Use it only where recommended = 1. Replace the regional part of a map with the same Gaussian filter (half gain at a wavelength of 135 km, standard deviation 25.3 km)."
o.createDimension("lat", int(keep.sum())); o.createDimension("lon", 4320)
for n, v in (("lat", LAT5[keep]), ("lon", LON5)):
    c = o.createVariable(n, "f8", (n,)); c[:] = v
    c.standard_name, c.units = {"lat": ("latitude", "degrees_north"), "lon": ("longitude", "degrees_east")}[n]
for n, v, t, u in (("regional_depth", np.round(z, 1), "regional depth, negative below sea level", "m"), ("distance", np.round(dist, 1), "distance to the nearest cell with a training sounding", "km")):
    w = o.createVariable(n, "f4", ("lat", "lon"), zlib=True, complevel=6, fill_value=np.nan)
    w[:] = v[keep]; w.long_name = t; w.units = u
w = o.createVariable("recommended", "i1", ("lat", "lon"), zlib=True); w[:] = use[keep]
w.long_name = "1 at sea between 75 S and 20 N, 25 to 133 km from a training sounding, with a regional depth below sea level"
o.close()
print("grid written", out, "recommended cells", int(use.sum()))
