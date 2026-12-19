# LiWGAN: a light method to improve the performance of generative adversarial networks

Experiments for the paper:

> N. A. Mashudi, N. Ahmad and N. Mohd Noor, "LiWGAN: A light method to improve the performance of generative
> adversarial network," *IEEE Access*, vol. 10, pp. 93155–93167, 2022.
> [doi:10.1109/ACCESS.2022.3203065](https://doi.org/10.1109/ACCESS.2022.3203065)

LiWGAN generates facemask images with a light-weight GAN that trains quickly on a single GPU and from a few
thousand images. It uses the generator with skip-layer channel-wise excitation (SLE) and the self-supervised
discriminator of Liu et al. (2021), as implemented in the
[lightweight-gan](https://github.com/lucidrains/lightweight-gan) package by Phil Wang (MIT licence).
This repository contains the code that prepares the data, runs the experiments of the paper through that
package, times them and collects the results.

## Experiments

| Notebook | What it measures |
|---|---|
| [01_training_time.ipynb](https://colab.research.google.com/github/KBMYA/liwgan/blob/main/notebooks/01_training_time.ipynb) | Training time for batch sizes 8, 16 and 32 at 256 × 256, and for 256 × 256 and 1024 × 1024 at batch size 8 (10,000 steps, gradients accumulated over 4 batches) |
| [02_fid_training_set_size.ipynb](https://colab.research.google.com/github/KBMYA/liwgan/blob/main/notebooks/02_fid_training_set_size.ipynb) | Fréchet inception distance (FID) between real and generated images when training on 1,000, 2,000, 3,000 and 5,000 images |

Each run adds a row to `experiments.csv` (settings, number of images, training time and time per step), and
the FID scores are gathered into `fid_scores.csv`. The training subsets are drawn at random with a fixed seed,
so they can be recreated exactly.

## Data

The experiments use the images of people wearing face masks (the `with_mask` folder) from the
[Face Mask Detection Dataset](https://www.kaggle.com/datasets/omkargurav/face-mask-dataset) on Kaggle
(7,553 images in total, with and without masks). Download it from Kaggle under its own terms. The images are
not included in this repository, because they show real people. Put the `with_mask` folder on Google Drive,
by default at `MyDrive/LiWGAN/with_mask/`, and set `DATA_DIR` in the first cell of each notebook if yours differs.

## How to run

Open the notebooks in Google Colab with a GPU runtime (Runtime > Change runtime type > GPU). The first cell
installs the packages and mounts Google Drive. Checkpoints are saved every 1,000 steps; if Colab disconnects,
run the same cells again and training continues from the last checkpoint.

The experiments in the paper were run in 2021 with the lightweight-gan version available then. Newer versions
may change default settings, so results can differ slightly.

## Repository structure

```
liwgan/
  experiments.py   subsets, running and timing experiments, reading FID scores, generating samples
notebooks/
  01_training_time.ipynb
  02_fid_training_set_size.ipynb
```

## References

* B. Liu, Y. Zhu, K. Song and A. Elgammal, "Towards faster and stabilized GAN training for high-fidelity
  few-shot image synthesis," in *International Conference on Learning Representations (ICLR)*, 2021.
* P. Wang, lightweight-gan, <https://github.com/lucidrains/lightweight-gan>.

## Citation

```bibtex
@article{mashudi2022liwgan,
  author  = {Mashudi, Nurul Amirah and Ahmad, Norulhusna and Mohd Noor, Norliza},
  title   = {{LiWGAN}: A Light Method to Improve the Performance of Generative Adversarial Network},
  journal = {IEEE Access},
  volume  = {10},
  pages   = {93155--93167},
  year    = {2022},
  doi     = {10.1109/ACCESS.2022.3203065}
}
```

## Licence

The code in this repository is released under the MIT Licence (see `LICENSE`).

## Contact

Nurul Amirah Mashudi, amirahmashudi@gmail.com
