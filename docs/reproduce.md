# Data preparation, training and tests

This guide gives the full order of the scripts. To use the trained networks, the [README](../README.md) is enough.

## 1. Prepare the data

The data of other authors are not included and have their own terms of use. All scripts are started from the folder `code`, which needs the folders `data`, `bench` and `raw`.

```bash
cd code
mkdir data bench raw
cp ../inputs/*.npy data/
python get.py topo_ship.nc grav_SWOT_01.nc vgg_SWOT_01.nc topo_low.nc UON_DNN.nc SIO_DNN.nc MEAN.nc GEBCO.xyz
mv bench/topo_ship.nc data/
```

`get.py` downloads the files of the public benchmark from Figshare (https://doi.org/10.6084/m9.figshare.30971977) and checks them. About 6.6 GB are needed. Three further files go to `raw`: the marine gravity `grav_34.1.nc`, the sediment thickness `GlobSed-v3.nc` and the crustal age `age.2020.1.GTS2012.1m.nc`. They come from Sandwell et al. (2021, Advances in Space Research), Straume et al. (2019, Geochemistry, Geophysics, Geosystems) and Seton et al. (2020, Geochemistry, Geophysics, Geosystems).

```bash
python prep.py            # 5 arc-minute inputs, data/g5.npz
python prep4.py           # SWOT gravity, data/swot5.npz
```

These two files and `data/donors.npy` are enough to run a network. For the public test, continue with

```bash
python bdist.py           # test points and their distance to the training soundings
python bench1.py UON_DNN
python bench1.py SIO_DNN topo_low
python meanprep.py MEAN data/mean_pub.npz
python bmodel.py
python cells3.py
```

The blind test needs the GEBCO_2026 grid and its type identifier grid as GeoTIFF, saved as `gebco26/depth.zip` and `gebco26/tid.zip`. The cells of the blind test are given in `inputs/new26_blind.npy`, as positions in the output of `newpts.py`. The blocks of half A of the public test are given in `inputs/halfA.npy`. The code that selected these two files is not included. The raw soundings of the new cruises are downloaded from PANGAEA by `pang_list.py`, `pang_count.py`, `pang_cover.py` and `pang_get.py`.

## 2. Train the networks

Training has two steps. In the first, no sounding within 600 km of the development sites is used, and in the second all training soundings are used. The boosted trees that `gen3.py` needs are trained first with `models.py PART` for parts 0 to 3. The development sites are made with `gen3.py dev PART 10` and `masks.py dev PART` for parts 0 to 9.

| Network | First step | Second step |
|---|---|---|
| Full method, main | `dev4.py main 5000 B=16` | `final4.py` |
| Full method, repeats (s = 11, 12) | `dev4.py r$s 5000 B=16 seed=$s` | `final5.py $s` |
| Plain U-Net (s = 0, 1) | `dev5.py simple5k_$s 5000 B=16 'mask="random"' reg=False att=False seed=$s` | `final_simple.py $s` |
| Plain U-Net without circles | `nogap.py dev5.py gsimple5k_$s 5000 B=16 'mask="none"' reg=False att=False seed=$s` | `nogap.py final_nogap.py $s` |
| Nothing hidden | `nohide.py dev5.py gsees5k_$s 5000 B=16 'mask="none"' reg=False att=False seed=$s` | `nohide.py final_nohide.py $s` |
| Standard training | `standard.py dev5.py std5k_$s 5000 B=16 'mask="none"' reg=False att=False seed=$s` | `standard.py final_standard.py $s` |
| Smooth map, soundings hidden | `smooth.py hide dev5.py smB5k_$s 5000 B=16 'mask="random"' reg=False att=False seed=$s` | `smooth.py hide final_smooth.py smB $s random` |
| Smooth map, nothing hidden | `smooth.py all dev5.py smA5k_$s 5000 B=16 'mask="none"' reg=False att=False seed=$s` | `smooth.py all final_smooth.py smA $s none` |

The test scripts expect the weights in `data` under the names in `weights/names.json`, for example `masked_sounding_main.pt` as `data/msn_final_s0.pt`. A new training does not give exactly the same weights, because some GPU operations are not deterministic.

## 3. Which script belongs to which result

These are the scripts of the study as they were used, so they are short and dense, and some read the output of others. Scripts that are not listed are checks or helpers. The main result of the public test comes from `full.py`. The earlier script `bench6.py` also reads `data/f4pts.npz`, a result of a first network that is not included, so it cannot be run from this archive.

| Result | Scripts |
|---|---|
| Model, loss and training | `msn.py` |
| Gaps on held-out sites, ablations | `gen3.py`, `masks.py`, `dev4.py`, `dev6.py`, `dev4rep.py`, `conf4.py`, `conf4rep.py` |
| Public test set | `full.py`, `full75.py`, `score_net.py`, `score_rep.py`, `bench6.py`, `bench9.py` |
| Squared errors per block, also for the comparisons | `block_errors.py` |
| Blind test | `newpts.py`, `newpts2.py`, `blindpred.py`, `blinddepth.py`, `blindpub.py`, `blindscore.py` |
| New cruises | `rawmb.py`, `pang_cells.py`, `pang_pred.py`, `pang_score.py`, `pang_nets.py` |
| Interpolation, spline, kriging, trees, regression kriging, bias | `interpolation.py`, `classic*.py`, `reskrig*.py`, `rk_*.py`, `trees*.py`, `bias.py`, `pang_classic.py` |
| Ways of training, spread of the targets | `std_test.py`, `sm_test.py`, `nohide_test.py`, `nogaps_test.py`, `targets.py`, `targets_control.py` |
| Latitude, oceans and settings | `ci_all.py`, `basin.py`, `northsouth.py`, `groups.py`, `match.py` |
| One system for the whole ocean | `regional.py`, `local.py`, `fuse_prep.py`, `fuse1.py`, `system.py` |
| Transparent Earth | `te_*.py` (needs the code and weights of its authors) |
| Figures | `figs8.py` |
