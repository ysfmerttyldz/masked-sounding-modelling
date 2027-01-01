"""Correct the regional depth of a published map in one area.

    d_new = d - G*d + G*z        (equation 2 of the paper)

usage: python correct_map.py map.nc out.nc LATMIN LATMAX LONMIN LONMAX [weights]

The map must be a global grid with depths below sea level as negative numbers,
with latitude and longitude increasing and longitude from -180. The correction
is recommended between 75 S and 20 N and more than 25 km from a sounding.
Elsewhere keep the published depth.
"""
import sys

import netCDF4
import numpy as np

import msn
from apply import load_network, published_regional_depth, regional_depth

src, dst = sys.argv[1:3]
la0, la1, lo0, lo1 = map(float, sys.argv[3:7])
weights = sys.argv[7] if len(sys.argv) > 7 else "../weights/plain_unet_1.pt"
assert -75 <= la0 < la1 <= 75 and -180 <= lo0 < lo1 <= 180

f = netCDF4.Dataset(src)
name = [k for k in f.variables if f[k].ndim == 2][0]
axis = lambda *names: np.asarray(f[[k for k in f.variables if k in names][0]][:], "f8")
lat, lon = axis("lat", "y", "latitude"), axis("lon", "x", "longitude")
assert lat[0] < lat[-1] and lon[0] < -179, "latitude must increase and longitude must start at -180"

# averages of the map on the 5 arc-minute grid, as far as the windows reach
total, count = np.zeros((1920, 4320)), np.zeros((1920, 4320))
col = np.floor((lon + 180) * 12).astype(int) % 4320
rows = np.where((lat > max(la0 - 11, -80)) & (lat < min(la1 + 11, 80)))[0]
for a in range(rows[0], rows[-1] + 1, 300):
    v = np.ma.filled(f[name][a:min(a + 300, rows[-1] + 1)], np.nan).astype("f4")
    r5 = np.floor((lat[a:a + len(v)] + 80) * 12).astype(int)
    good = np.isfinite(v)
    for r in np.unique(r5):
        q = r5 == r
        total[r] += np.bincount(col, np.where(good[q], v[q], 0).sum(0), 4320)
        count[r] += np.bincount(col, good[q].sum(0), 4320)
grid5 = np.where(count > 0, total / np.maximum(count, 1), np.nan).astype("f4")

i, j = np.where((lat >= la0) & (lat <= la1))[0], np.where((lon >= lo0) & (lon <= lo1))[0]
depth = np.ma.filled(f[name][i[0]:i[-1] + 1, j[0]:j[-1] + 1], np.nan).astype("f4")
LA, LO = np.meshgrid(lat[i], lon[j], indexing="ij")
sea = np.isfinite(depth) & (depth < 0)

data = msn.Data()
ours = regional_depth(load_network(weights), data, LA[sea], LO[sea], log=50)
theirs = published_regional_depth(data, grid5, LA[sea], LO[sea])
new = depth.copy()
new[sea] += ours - theirs

o = netCDF4.Dataset(dst, "w")
o.createDimension("lat", len(i)); o.createDimension("lon", len(j))
o.createVariable("lat", "f8", ("lat",))[:] = lat[i]
o.createVariable("lon", "f8", ("lon",))[:] = lon[j]
for key, values, text in (("z", new, "depth with the corrected regional part (m)"), ("change", new - depth, "change of the published depth (m)")):
    w = o.createVariable(key, "f4", ("lat", "lon"), zlib=True, fill_value=np.nan)
    w[:] = values; w.long_name = text
o.close()
print("sea points", int(sea.sum()), "median absolute change", round(float(np.median(abs((new - depth)[sea]))), 1), "m")
