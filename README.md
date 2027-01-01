# Masked sounding modelling of the regional depth of the seafloor

Code, trained weights and results of the paper by Yusuf Mert Yıldız (Hacettepe University). The method learns from hidden soundings to predict the regional depth, which is the part of the depth that changes over hundreds of kilometres. It then replaces this part in a published map and keeps the detail of the map:

    d_new = d - G*d + G*z

Here d is the published depth, z is the depth predicted by the network, and G is a Gaussian filter with half gain at 135 km.

**Where to use it.** We recommend the correction only between 75°S and 20°N, and only more than 25 km from a sounding. Closer to soundings the improvement is small. Between 20°N and 75°N an improvement is not shown, and north of 75°N the published mean is better than the main network. For use we recommend the plain U-Net (`plain_unet_1.pt`), which is simpler than the full method and performs similarly in the tests.

## Contents

| Folder or file | Content |
|---|---|
| `reproduce.py` | Recomputes the main results from `results/block_errors.csv` in about a minute |
| `code/` | Scripts for data preparation, training, tests and figures |
| `code/apply.py`, `correct_map.py`, `make_grid.py` | Easy access to the trained networks |
| `weights/` | 15 trained networks; `names.json` gives the file name that the scripts expect |
| `inputs/` | Fixed choices: sites, folds, track patterns, half A of the public test set, blind test cells |
| `results/` | Squared errors per block and our regional depth, at the points of the three tests and on a global grid |

## 1. Check the main results

    pip install numpy
    python reproduce.py

This gives an improvement of the mean of five published models beyond 25 km of 16.0% on half B of the public test set, 11.9% on the blind test and 16.4% on the new cruises (6.9% without the cruise SO308/1). The ends of the intervals can differ from the paper by a few tenths, because the random draws are different. Points at 75° latitude or higher are not in this file.

## 2. Use the regional depth without running a network

`results/regional_depth_global.nc` holds the regional depth of the plain U-Net on a grid of 5 arc minutes between 75°S and 75°N, the distance to the nearest cell with a training sounding, and a field `recommended`, which is 1 where we recommend the correction. To correct a map, filter it with the same Gaussian filter, subtract the result and add `regional_depth`. Land should keep its height during the filtering. Interpolate linearly between the cells of the grid. Used in this way, the grid reduces the error of the mean of five models beyond 25 km from 136.8 to 119.9 m on the blind test and from 187.9 to 165.5 m on the new cruises, which is the same as with the network itself.

The files `regional_depth_blind.npz` and `regional_depth_cruises.npz` hold our regional depth at the test points with their positions. `regional_depth_public.npz` follows the order of the points in `GEBCO.xyz` of the public benchmark.

## 3. Prepare the data

The data of other authors are not included and have their own terms of use. All scripts are started from the folder `code`, which needs the folders `data`, `bench` and `raw`.

    cd code
    mkdir data bench raw
    cp ../inputs/*.npy data/
    python get.py topo_ship.nc grav_SWOT_01.nc vgg_SWOT_01.nc topo_low.nc UON_DNN.nc SIO_DNN.nc MEAN.nc GEBCO.xyz
    mv bench/topo_ship.nc data/

`get.py` downloads the files of the public benchmark from Figshare (https://doi.org/10.6084/m9.figshare.30971977) and checks them. About 6.6 GB are needed. Three further files go to `raw`: the marine gravity `grav_34.1.nc`, the sediment thickness `GlobSed-v3.nc` and the crustal age `age.2020.1.GTS2012.1m.nc`. Their sources are given in the paper.

    python prep.py            # 5 arc-minute inputs, data/g5.npz
    python prep4.py           # SWOT gravity, data/swot5.npz

These two files and `data/donors.npy` are enough to run a network. For the public test, continue with

    python bdist.py           # test points and their distance to the training soundings
    python bench1.py UON_DNN
    python bench1.py SIO_DNN topo_low
    python meanprep.py MEAN data/mean_pub.npz
    python bmodel.py
    python cells3.py

The blind test needs the GEBCO_2026 grid and its type identifier grid as GeoTIFF, saved as `gebco26/depth.zip` and `gebco26/tid.zip`. The raw soundings of the new cruises are downloaded from PANGAEA by `pang_list.py`, `pang_count.py`, `pang_cover.py` and `pang_get.py`.

## 4. Run a trained network

An NVIDIA GPU is needed. We used an RTX 3060 with 12 GB.

    python correct_map.py bench/MEAN.nc new.nc -42 -40 -130 -127

This corrects the regional depth of a map in one area (latitudes first, then longitudes) with the plain U-Net. `make_grid.py` writes the global grid of section 2. In Python:

    import msn
    from apply import load_network, regional_depth
    z = regional_depth(load_network("../weights/plain_unet_1.pt"), msn.Data(), lat, lon)

The test scripts expect the weights in `data` under the names in `weights/names.json`, for example `masked_sounding_main.pt` as `data/msn_final_s0.pt`.

## 5. Train the networks

Training has two steps. In the first, no sounding within 600 km of the development sites is used, and in the second all training soundings are used. The development sites are made with `gen3.py dev PART 10` and `masks.py dev PART` for parts 0 to 9.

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

A new training does not give exactly the same weights, because some GPU operations are not deterministic.

## 6. Which script belongs to which result

These are the scripts of the study as they were used, so they are short and dense, and some read the output of others. Scripts that are not listed are checks or helpers.

| Result | Scripts |
|---|---|
| Model, loss and training | `msn.py` |
| Gaps on held-out sites, ablations | `gen3.py`, `masks.py`, `dev4.py`, `dev6.py`, `dev4rep.py`, `conf4.py`, `conf4rep.py` |
| Public test set | `bench6.py`, `bench9.py`, `score_net.py`, `score_rep.py`, `full.py`, `full75.py` |
| Blind test | `newpts.py`, `newpts2.py`, `blindpred.py`, `blinddepth.py`, `blindpub.py`, `blindscore.py` |
| New cruises | `rawmb.py`, `pang_cells.py`, `pang_pred.py`, `pang_score.py`, `pang_nets.py` |
| Spline, kriging, trees, regression kriging, bias | `classic*.py`, `reskrig*.py`, `rk_*.py`, `trees*.py`, `bias.py`, `pang_classic.py` |
| Ways of training, spread of the targets | `std_test.py`, `sm_test.py`, `nohide_test.py`, `nogaps_test.py`, `targets.py`, `targets_control.py` |
| Latitude, oceans and settings | `ci_all.py`, `basin.py`, `northsouth.py`, `groups.py`, `match.py` |
| One system for the whole ocean | `regional.py`, `local.py`, `fuse_prep.py`, `fuse1.py`, `system.py` |
| Transparent Earth | `te_*.py` (needs the code and weights of its authors) |
| Figures | `figs8.py` |

## Data and licence

The results are derived from the public benchmark on Figshare, the GEBCO_2026 grid and multibeam data sets at PANGAEA. Please cite these sources as in the paper.

Licence: to be added by the author.
