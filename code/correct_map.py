"""Correct the regional depth of a published map in one area.

    d_new = d - G*d + G*z        (equation 2 of the paper)

usage: python correct_map.py map.nc out.nc LATMIN LATMAX LONMIN LONMAX [weights] [--all] [--keep tid.nc]

The map must be a global grid with depths below sea level as negative numbers,
with latitude and longitude increasing and longitude from -180. Only points in
the recommended area are changed: between 75 S and 20 N, 25 to 133 km from a
training sounding, and with a predicted regional depth below sea level. The
option --all corrects every sea point, which is not recommended. Gaps of the
map are filled with bench/SIO_DNN.nc before the filtering, as in the paper.

The training soundings are older than some maps, so a newer map can contain
measured depths in the recommended area. With --keep, points that the type
identifier grid of GEBCO (NetCDF) marks as measured (10 to 17) are not changed.
The grid must belong to the same version as the map.
"""
import sys

import netCDF4
import numpy as np

import msn
from apply import average5, load_network, map_axes, published_regional_depth, recommended, regional_depth, sounding_distance

everywhere = "--all" in sys.argv
args = [a for a in sys.argv[1:] if a != "--all"]
tid = args.pop(args.index("--keep") + 1) if "--keep" in args else None
args = [a for a in args if a != "--keep"]
src, dst = args[:2]
la0, la1, lo0, lo1 = map(float, args[2:6])
weights = args[6] if len(args) > 6 else "../weights/plain_unet_1.pt"
assert -75 <= la0 < la1 <= 75 and -180 <= lo0 < lo1 <= 180

# averages of the map on the 5 arc-minute grid, as far as the windows reach
grid5 = average5(src, la0 - 11, la1 + 11)
inside = (np.arange(1920) >= np.floor((max(la0 - 11, -80) + 80) * 12)) & (np.arange(1920) < np.ceil((min(la1 + 11, 80) + 80) * 12))
gaps = ~np.isfinite(grid5) & inside[:, None]
if gaps.any():
    grid5 = np.where(gaps, average5("bench/SIO_DNN.nc", la0 - 11, la1 + 11), grid5)
    print(int(gaps.sum()), "empty cells of 5 arc minutes filled with SIO_DNN")

f = netCDF4.Dataset(src)
name, lat, lon = map_axes(f)
i, j = np.where((lat >= la0) & (lat <= la1))[0], np.where((lon >= lo0) & (lon <= lo1))[0]
depth = np.ma.filled(f[name][i[0]:i[-1] + 1, j[0]:j[-1] + 1], np.nan).astype("f4")
LA, LO = np.meshgrid(lat[i], lon[j], indexing="ij")
sea = np.isfinite(depth) & (depth < 0)

data = msn.Data()
ours = np.full(depth.shape, np.nan, "f4")
ours[sea] = regional_depth(load_network(weights), data, LA[sea], LO[sea], log=50)
distance = np.full(depth.shape, np.nan, "f4")
distance[sea] = sounding_distance(np.load("data/g5.npz")["ship"], LA[sea], LO[sea])
advised = sea & recommended(LA, distance, ours)
use = sea if everywhere else advised
measured = np.zeros(sea.shape, bool)
if tid:
    with netCDF4.Dataset(tid) as g:                     # nearest cell of the type identifier grid
        n, y, x = map_axes(g)
        p, q = (np.clip(np.round((v - c[0]) / (c[1] - c[0])).astype(int), 0, len(c) - 1) for v, c in ((lat[i], y), (lon[j], x)))
        kind = np.ma.filled(g[n][p[0]:p[-1] + 1, q[0]:q[-1] + 1], 0)[np.ix_(p - p[0], q - q[0])]
    measured = sea & (kind >= 10) & (kind <= 17)
    print("measured points that are kept", int((use & measured).sum()))
    use, advised = use & ~measured, advised & ~measured
new = depth.copy()
if use.any():
    new[use] += ours[use] - published_regional_depth(data, grid5, LA[use], LO[use])

o = netCDF4.Dataset(dst, "w")
o.createDimension("lat", len(i)); o.createDimension("lon", len(j))
for n, v, s, u in (("lat", lat[i], "latitude", "degrees_north"), ("lon", lon[j], "longitude", "degrees_east")):
    c = o.createVariable(n, "f8", (n,)); c[:] = v
    c.standard_name, c.units = s, u
for key, values, text in (("z", new, "depth with the corrected regional part (m)"), ("change", new - depth, "change of the published depth (m)")):
    w = o.createVariable(key, "f4", ("lat", "lon"), zlib=True, fill_value=np.nan)
    w[:] = values; w.long_name = text
w = o.createVariable("recommended", "i1", ("lat", "lon"), zlib=True); w[:] = advised
w.long_name = "1 where the correction is recommended"
o.close()
print("sea points", int(sea.sum()), "recommended", int(advised.sum()), "corrected", int(use.sum()))
if use.any():
    print("median absolute change", round(float(np.median(abs((new - depth)[use]))), 1), "m")
if everywhere and (use & ~advised).any():
    print("WARNING:", int((use & ~advised).sum()), "corrected points are outside the recommended area")
