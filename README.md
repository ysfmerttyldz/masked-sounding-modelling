<h1 align="center">Masked Sounding Modelling</h1>

<p align="center"><b>Correcting Regional Depth Errors in Seafloor Maps Between Ship Tracks</b></p>

<p align="center">Yusuf Mert Yıldız<br>Hacettepe University<br><i>Independent research</i></p>

<p align="center">
  <a href="https://ysfmerttyldz.github.io/masked-sounding-modelling/"><img alt="Project page" src="https://img.shields.io/badge/project-page-1f6fc5"></a>
  <a href="https://huggingface.co/ysfmerttyldz/masked-sounding-modelling"><img alt="Model on Hugging Face" src="https://img.shields.io/badge/hugging_face-model-1f6fc5"></a>
  <a href="https://doi.org/10.5281/zenodo.25871215"><img alt="DOI: 10.5281/zenodo.25871215" src="https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25871215-1f6fc5"></a>
  <a href="LICENSE"><img alt="Code licence: MIT" src="https://img.shields.io/badge/code-MIT-1f6fc5"></a>
  <a href="LICENSE-CC-BY-4.0.txt"><img alt="Weights and results licence: CC BY 4.0" src="https://img.shields.io/badge/weights_and_results-CC_BY_4.0-1f6fc5"></a>
  <img alt="Python 3.14" src="https://img.shields.io/badge/python-3.14-555555">
  <img alt="PyTorch 2.11" src="https://img.shields.io/badge/pytorch-2.11-555555">
</p>

<p align="center">
  <a href="#results">Results</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#where-to-use-it">Where to use it</a> ·
  <a href="#trained-networks">Trained networks</a> ·
  <a href="docs/reproduce.md">Full guide</a> ·
  <a href="#citation">Citation</a>
</p>

Most of the seafloor has never been measured by a ship, and its depth is predicted from satellite gravity. Recent global models lose accuracy far from ships, mainly because of the **regional depth**, which is the average level of a wide area. Masked sounding modelling hides a part of the ship soundings and trains a network to recover them from the remaining soundings, gravity and geological maps. The network then replaces only the regional depth of a published map, so the detail of the map is kept.

<p align="center"><img src="figures/method.png" width="850" alt="Training on hidden soundings, and replacement of the regional depth of a published map"></p>

The correction is

$$d_{\mathrm{new}} = d - G{\ast}d + G{\ast}\hat{z}$$

where $d$ is the published depth, $\hat{z}$ is the depth predicted by the network, except in cells with a training sounding or land, where the known value is used, and $G$ is a Gaussian filter that reduces waves with a **wavelength** of 135 km to half. Its standard deviation is 25.3 km, so 135 km is not the width of the kernel.

## Results

Our regional depth reduces the error of the mean of five published models in all three tests. The table gives the RMSE below 75° latitude at points more than 25 km from a training sounding, with 95% intervals over blocks of 3°. The full method is the main result of the paper, because it was fixed before the tests. The plain U-Net is simpler, and its first training, `plain_unet_1`, is used for the global grid. Bold marks the lowest error of each test, and the second lowest is underlined.

| Test | Mean of five models ↓ | Full method ↓ | Improvement | Plain U-Net ↓ | Improvement |
|:--|:-:|:-:|:-:|:-:|:-:|
| Public test set, half B | 174 m | <ins>146 m</ins> | 16.0% [9.9, 21.7] | **142 m** | **18.4%** [12.4, 23.8] |
| Blind test | 137 m | <ins>121 m</ins> | 11.9% [8.3, 15.5] | **120 m** | **12.3%** [8.8, 15.8] |
| New cruises | 188 m | **157 m** | **16.4%** [11.3, 21.6] | <ins>166 m</ins> | 11.9% [3.8, 19.9] |
| New cruises without SO308/1 | 113 m | <ins>105 m</ins> | 6.9% [2.0, 11.8] | **104 m** | **7.8%** [0.4, 14.0] |

The figure shows the error of the mean of five models before the correction and after it with the full method.

<p align="center"><img src="figures/errors.png" width="650" alt="RMSE of the mean of five models and of our network: 137 and 121 m on the blind test, 188 and 157 m on the new cruises, 174 and 146 m on half B of the public test set"></p>

The improvement is larger farther from the soundings, whereas simpler sources of the regional depth, such as kriging or boosted trees, do not improve the published mean on the public and blind tests. `reproduce.py` also prints these comparisons. In panel b below, our network has 16.3% on half B instead of 16.0%, because this bar uses only the cells that were selected for the comparison with kriging.

<p align="center"><img src="figures/results.png" width="850" alt="Improvement in the three tests, and comparison with other sources of the regional depth"></p>

The improvement is not the same everywhere. It is shown south of 20°N, but not farther north.

<p align="center"><img src="figures/map.png" width="850" alt="Change of the RMSE on the map and improvement by latitude"></p>

<details>
<summary><b>More results: new cruises and ways of training</b></summary>
<br>

On the cruise SO308/1 in the southern Indian Ocean, our regional depth brings the map closer to the measured depth. Most of the gain on the new cruises comes from this cruise, and on two of the nine cruises the error increases slightly.

<p align="center"><img src="figures/cruise.png" width="850" alt="Section of the cruise SO308/1 and RMSE of nine cruises"></p>

Hiding the soundings is important. When nothing is hidden, the same type of network does not improve the published mean on any of the three tests. The result is less clear on the new cruises without SO308/1, where two of these networks also improve the mean. On these eight cruises, the network that learns from hidden soundings but sees only a smooth map achieves 11 to 12%, compared with 8% for the plain U-Net. This difference is not significant, and on the other two tests the smooth map is worse.

<p align="center"><img src="figures/train.png" width="850" alt="Improvement of the published mean by the way of training"></p>

</details>

## Quick start

**Check the results.** This script prints the main results, the comparison with other sources of the regional depth and the ways of training. It needs only NumPy and takes about a minute. The ends of the intervals can differ from the paper by a few tenths, because the random draws are different.

```bash
pip install numpy
python reproduce.py
```

**Use the regional depth without a network.** The file [`results/regional_depth_global.nc`](results/regional_depth_global.nc) holds the regional depth of the plain U-Net between 75°S and 75°N on a grid of 5 arc minutes. Filter your map with the same Gaussian filter (standard deviation 25.3 km), subtract the result, and add `regional_depth`, interpolated linearly. Land should keep its height during the filtering. The field `recommended` is 1 where we recommend the correction, and other cells should not be used. Used in this way, the grid achieves the same error as the network itself.

**Correct a map with a trained network.** This needs an NVIDIA GPU and the input data, which are prepared as described in the [full guide](docs/reproduce.md). The example corrects the area between 42°S and 40°S and between 130°W and 127°W. Only points in the recommended area are changed, unless the option `--all` is given, so a step can appear at the edge of this area. The correction has a median size of about 30 m there, but it can exceed 100 m, and a smooth transition is advisable for a continuous map. Gaps of the map are filled with the SIO model before the filtering, as in the paper. With the option `--keep tid.nc`, points that the type identifier grid of GEBCO marks as measured are not changed.

```bash
pip install -r requirements.txt
cd code
python correct_map.py bench/MEAN.nc corrected.nc -42 -40 -130 -127
```

The regional depth at any position is also available in Python, from the folder `code`:

```python
import msn
from apply import load_network, regional_depth

network = load_network("../weights/plain_unet_1.pt")
depth = regional_depth(network, msn.Data(), lat=[-41.0], lon=[-128.5])
```

## Where to use it

> [!IMPORTANT]
> We recommend the correction only between **75°S and 20°N**, and only **25 to 133 km** from a training sounding. This is about 7% of the ocean below 75° latitude.

> [!WARNING]
> The recommended area is based only on the soundings that were used in training. Newer maps such as GEBCO_2026 contain measured depths in this area, and the correction would change them. Use the option `--keep` for these maps, or exclude the measured cells yourself when you use the global grid.

Closer to soundings the improvement is small, and south of 20°N the blind test contains no point farther than 133 km. The limit at 20°N was chosen on the same test data, so it is exploratory. Between 20°N and 75°N no improvement is shown, and north of 75°N the method increases the error, so the published depth should be kept in both regions. Caution is also needed where the sediment is thicker than 1 km. The gain is also uneven. Most of it comes from a small number of blocks, and the median improvement of a block is about 4%. Beyond 25 km, the error increases in 38% of the blocks of half B and in 39% of the blocks of the blind test. The corrected maps are not suitable for navigation.

## Trained networks

For use we recommend the plain U-Net, which is simpler than the full method and performs similarly in the tests.

| File in `weights/` | Network | Trainings |
|:--|:--|:-:|
| `plain_unet_*` | **Plain U-Net, recommended for use** | 2 |
| `masked_sounding_*` | Full method with attention, track patterns and regional loss; `main` gives the main results | 3 |
| `plain_unet_no_circles_*` | Plain U-Net trained without circular gaps | 2 |
| `control_standard_training_*` | Gravity, geology and the wide map as input, nothing hidden | 2 |
| `control_nothing_hidden_*` | Soundings as input, nothing hidden | 2 |
| `control_smooth_map_hidden_*` | Smooth map of the visible soundings as input | 2 |
| `control_smooth_map_nothing_hidden_*` | Smooth map of all soundings as input | 2 |

The networks `control_standard_*` and `control_smooth_*` need other inputs, so `load_network` refuses them. They are used with `standard.py` and `smooth.py`. The plain U-Net gives no uncertainty, because its second output was not trained.

## Repository

```text
reproduce.py      main results from the squared errors per block
code/             data preparation, training, tests and figures
  apply.py          regional depth at any position
  correct_map.py    correction of a map in one area
  make_grid.py      global grid of the regional depth
weights/          15 trained networks
inputs/           sites, folds, track patterns and cells of the blind test
results/          errors per block, and our regional depth at the test points and on a grid
figures/          figures of this page
docs/             full guide from the raw data to the tests
```

In `results/`, the files for the blind test and the new cruises contain the positions of the points, and `regional_depth_public.npz` follows the order of `GEBCO.xyz` in the public benchmark. Most scripts in `code/` are given as they were used in the study. The tests of the paper use one window per cell of 0.6°, which leaves small steps between the cells. `apply.py` and the global grid therefore use the weighted mean of four overlapping windows. This removes the steps, and the error on the blind test and the new cruises does not increase. The [full guide](docs/reproduce.md) lists which script belongs to which result.

## Data

The data of other authors are not included. The training soundings, gravity, published models and public test points come from the [public benchmark on Figshare](https://doi.org/10.6084/m9.figshare.30971977), the blind test from the GEBCO_2026 grid, and the new cruises from multibeam data sets at PANGAEA. Please cite these sources when you use the results.

| Cruise | Data set | Cruise | Data set | Cruise | Data set |
|:--|:--|:--|:--|:--|:--|
| SO308/1 | [PANGAEA.977768](https://doi.org/10.1594/PANGAEA.977768) | SO308/2 | [PANGAEA.977770](https://doi.org/10.1594/PANGAEA.977770) | M205 | [PANGAEA.979686](https://doi.org/10.1594/PANGAEA.979686) |
| M211 | [PANGAEA.988014](https://doi.org/10.1594/PANGAEA.988014) | M217/1 | [PANGAEA.997178](https://doi.pangaea.de/10.1594/PANGAEA.997178) | M217/3 | [PANGAEA.998355](https://doi.pangaea.de/10.1594/PANGAEA.998355) |
| PS145/2 | [PANGAEA.974531](https://doi.org/10.1594/PANGAEA.974531) | PS146 | [PANGAEA.981060](https://doi.org/10.1594/PANGAEA.981060) | PS151 | [PANGAEA.989350](https://doi.org/10.1594/PANGAEA.989350) |

## Citation

The paper "Correcting Regional Depth Errors in Seafloor Maps Between Ship Tracks" was submitted to Journal of Geophysical Research: Solid Earth in January 2027. Until it is published, please cite the archive of this repository at Zenodo. The DOI below stands for all versions, and the page at Zenodo also gives the DOI of each single version.

```bibtex
@misc{yildiz2027software,
  author    = {Y{\i}ld{\i}z, Yusuf Mert},
  title     = {Masked Sounding Modelling: code, trained weights and results for correcting regional depth errors in seafloor maps},
  year      = {2027},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25871215},
  url       = {https://doi.org/10.5281/zenodo.25871215}
}
```

## Licence

The code is released under the [MIT Licence](LICENSE). The trained weights and the files in `inputs/` and `results/` are released under [CC BY 4.0](LICENSE-CC-BY-4.0.txt). The figures belong to the paper and are not covered by these licences. Data of other authors keep their own terms.
