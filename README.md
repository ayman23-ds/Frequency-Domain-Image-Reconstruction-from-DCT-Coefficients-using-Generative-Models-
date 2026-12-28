# Frequency-Domain Image Reconstruction from DCT Coefficients using Generative Models

Code of the MSc thesis *Frequency-Domain Image Reconstruction from DCT Coefficients using Generative Models* (University of Pavia, 2026).

📄 **[Full thesis (PDF)](https://drive.google.com/file/d/1AyzdlpLwHCvDvzD9SmHF9UAKnmdf2_j8/view?usp=sharing)**

The discrete cosine transform (DCT) represents each 8 × 8 block of a JPEG image by 64 frequency coefficients. The DC coefficient describes only the mean intensity of the block. This project reconstructs face images from their **DC coefficients alone**, a setting in which 63 of the 64 coefficients of every block are missing. Many images share the same DC coefficients, so the problem is ill-posed:

- the low-frequency AC coefficients can be partly estimated from the DC map;
- the high-frequency coefficients are largely undetermined and must be generated.

<p align="center">
  <img src="assets/dct_full_example.jpg" width="100%"><br>
  <em>Luma channel, its 8 × 8 DCT blocks, and the reconstructions from all 64 coefficients and from the DC coefficient only.</em>
</p>

## Method

The framework works in the DCT domain and has two phases.

<p align="center">
  <img src="assets/framework_overview.png" width="100%">
</p>

**Phase I: reference reconstruction.**
- A conditional variational autoencoder (CVAE) predicts the 189 AC coefficients (63 per color component) from the DC map. Its prior is learned and conditioned on the DC map, and the mean of the prior is used at inference, so this step is deterministic.
- A CNN refiner improves the resulting image. Its DCT gives the reference AC coefficients `A_ref`.

**Phase II: generative residual synthesis.**
- A two-stage diffusion model generates the residual `R = A − A_ref`.
  - Stage 1 generates the low- and mid-frequency residual.
  - Stage 2 generates the high-frequency residual, conditioned on Stage 1.
- The residual is added back with one weight per band, `Â_b = A_ref,b + w_b R̂_b`. The weights move the result between accuracy and perceptual quality at inference time, without retraining.
- The observed DC coefficients are kept unchanged in every output.

<p align="center">
  <img src="assets/frequency_bands.png" width="60%"><br>
  <em>Frequency bands by ℓ = u + v: low (ℓ ≤ 2), mid (3 ≤ ℓ ≤ 6), high (ℓ ≥ 7).</em>
</p>

<details>
<summary>Architectures of the CVAE and the refiner</summary>

<p align="center">
  <img src="assets/cvae_architecture.png" width="100%">
</p>
<p align="center">
  <img src="assets/refiner_architecture.png" width="100%">
</p>
</details>

## Results

**FFHQ 256 × 256** (test set, 5,000 images). FID: 10,000 reconstructions against 10,000 training images.

| Method                     | PSNR (dB) ↑ | SSIM ↑    | LPIPS ↓    | FID ↓     |
|----------------------------|-------------|-----------|------------|-----------|
| DC-only                    | 22.434      | 0.555     | 0.592      | –         |
| Bicubic                    | 24.074      | 0.655     | 0.534      | –         |
| U-Net regression           | 25.275      | 0.697     | 0.316      | –         |
| Vanilla CVAE               | 23.157      | 0.625     | 0.365      | –         |
| Conditional-prior CVAE     | 25.420      | 0.698     | 0.263      | 27.66     |
| Phase I (CVAE + refiner)   | **26.000**  | **0.722** | 0.2405     | 24.40     |
| Full framework             | 25.237      | 0.684     | **0.1755** | **17.08** |

**CelebA-HQ 256 × 256** (test set, 2,500 images) and **FFHQ 128 × 128** (test set, 5,000 images):

| Method                   | CelebA-HQ PSNR | SSIM      | LPIPS     | FID       | FFHQ 128 PSNR | SSIM       | LPIPS      | FID       |
|--------------------------|----------------|-----------|-----------|-----------|---------------|------------|------------|-----------|
| DC-only                  | 23.36          | 0.614     | 0.589     | –         | 20.040        | 0.4628     | 0.5918     | –         |
| Bicubic                  | 25.43          | 0.726     | 0.448     | –         | 21.466        | 0.5721     | 0.5795     | –         |
| Conditional-prior CVAE   | 27.33          | 0.775     | 0.210     | 24.30     | 23.129        | 0.6657     | 0.1906     | 68.87     |
| Phase I (CVAE + refiner) | **28.06**      | **0.798** | 0.187     | 20.09     | **23.643**    | **0.6967** | 0.1759     | 35.63     |
| Full framework           | 27.29          | 0.768     | **0.136** | **10.72** | 22.893        | 0.6537     | **0.1321** | **33.37** |

Phase I gives the highest PSNR and SSIM. Phase II reduces LPIPS by about 27% and FID by 30–47% at 256 × 256, for a loss of about 0.76 dB in PSNR.

<p align="center">
  <img src="assets/qualitative_ffhq256.jpg" width="100%"><br>
  <em>FFHQ 256 × 256.</em>
</p>

<details>
<summary>More examples</summary>

<p align="center">
  <img src="assets/qualitative_celebahq256.jpg" width="100%"><br>
  <em>CelebA-HQ 256 × 256.</em>
</p>
<p align="center">
  <img src="assets/qualitative_ffhq128.jpg" width="100%"><br>
  <em>FFHQ 128 × 128.</em>
</p>
<p align="center">
  <img src="assets/cvae_vs_phase1_ffhq256.jpg" width="70%"><br>
  <em>CVAE output and Phase I output: the refiner removes the block boundaries.</em>
</p>
<p align="center">
  <img src="assets/stylegan2_ffhq256.jpg" width="80%"><br>
  <em>Reconstruction from the DC maps of faces generated by StyleGAN2.</em>
</p>
<p align="center">
  <img src="assets/k_information_ffhq128.jpg" width="100%"><br>
  <em>Phase I with k known AC coefficients per block (FFHQ 128 × 128).</em>
</p>
</details>

## Repository structure

```
configs/                 one YAML file per setting (ffhq256, celebahq256, ffhq128)
scripts/
  prepare_data.py        extract and store the DCT coefficients
  train_cvae.py          Phase I: conditional-prior CVAE
  train_refiner.py       Phase I: CNN refiner
  compute_stats.py       normalization statistics of the diffusion stages
  train_diffusion.py     Phase II: diffusion Stage 1 or Stage 2
  infer.py               reconstruct images from their DC coefficients
  evaluate.py            PSNR, SSIM, LPIPS, blockiness, FID
src/dcrec/
  data/                  JPEG DCT extraction, block (I)DCT, scaling, dataset
  models/                CVAE, refiner, denoising U-Net
  diffusion/             cosine schedule, v-prediction loss, DDIM sampler
  losses.py  metrics.py  pipeline.py (Algorithm 1)
notebooks/               Colab notebook
assets/                  figures
```

## Installation

```bash
git clone https://github.com/ayman23-ds/Frequency-Domain-Image-Reconstruction-from-DCT-Coefficients-using-Generative-Models-.git
cd Frequency-Domain-Image-Reconstruction-from-DCT-Coefficients-using-Generative-Models-
pip install -r requirements.txt
```

The code was run on a single NVIDIA A100 (40 GB) with bf16 mixed precision. It also runs on CPU, which is enough for inference on a few images.

## Data

Download [FFHQ](https://github.com/NVlabs/ffhq-dataset) or CelebA-HQ and split the images into three folders. The thesis uses:

| Dataset   | Train  | Validation | Test  |
|-----------|--------|------------|-------|
| FFHQ      | 60,000 | 5,000      | 5,000 |
| CelebA-HQ | 25,000 | 2,500      | 2,500 |

Each image is resized to the target resolution (bicubic) and encoded as JPEG at quality 100 with 4:4:4 chroma sampling. The DCT coefficients are then read with `jpegio` and stored once as 16-bit arrays:

```bash
python scripts/prepare_data.py --config configs/ffhq256.yaml \
    --train path/to/train --val path/to/val --test path/to/test
```

<p align="center">
  <img src="assets/dct_extraction.png" width="80%">
</p>

## Training

The components are trained in sequence. Each one is frozen before the next is trained.

```bash
CFG=configs/ffhq256.yaml
python scripts/train_cvae.py        --config $CFG
python scripts/train_refiner.py     --config $CFG
python scripts/compute_stats.py     --config $CFG
python scripts/train_diffusion.py   --config $CFG --stage 1
python scripts/train_diffusion.py   --config $CFG --stage 2
```

The two diffusion stages are independent and can be trained at the same time.

All settings are in the config file and follow Section 4.1 of the thesis.

Checkpoints are written to `checkpoints/<setting>/`:

```
cvae.pt  refiner.pt  stage1.pt  stage2.pt
stats/residual_stats.pt  stats/cond_stats.pt
```

Training can be resumed with `--resume` (`--resume last` or `--resume best` for the diffusion stages). If the validation loss of a diffusion stage diverges, training stops and prints the command to resume from the best checkpoint with half the learning rate.

## Inference

Reconstruct a folder of images from their DC coefficients (the AC coefficients are discarded):

```bash
python scripts/infer.py --config configs/ffhq256.yaml --input my_images/ --out outputs/demo
```

Or use images of the test split and also save the DC-only input, the Phase I output and the ground truth:

```bash
python scripts/infer.py --config configs/ffhq256.yaml --split test --num 16 --save-all
```

The defaults are those of the thesis: DDIM with 50 steps, guidance scales `g1 = 2` and `g2 = 1`, and band weights of 0.5. Change them with `--g1`, `--g2` and `--band-weights LOW MID HIGH`:
- `--band-weights 0 0 0` gives the Phase I output, with the highest PSNR.
- Larger weights give more detail and lower LPIPS.

## Evaluation

```bash
python scripts/evaluate.py --config configs/ffhq256.yaml
python scripts/evaluate.py --config configs/ffhq256.yaml --fid-real path/to/train
```

The first command reports PSNR, SSIM, LPIPS (AlexNet) and blockiness on the test split for the DC-only image, the CVAE, Phase I and the full framework.

With `--fid-real`, FID is computed between 10,000 reconstructions of the validation and test splits and 10,000 randomly chosen training images.

## Author

**Ahmed Ayman** · [LinkedIn](https://www.linkedin.com/in/ahmed-ayman-b69219354/)

MSc in Computer Engineering (Machine Learning and Data Science), University of Pavia.
Supervisor: Prof. Claudio Cusano. Co-supervisor: Dr. Greta Cabassa.

## Citation

```bibtex
@mastersthesis{ayman2026dctreconstruction,
  author = {Ahmed Ayman},
  title  = {Frequency-Domain Image Reconstruction from {DCT} Coefficients using Generative Models},
  school = {University of Pavia},
  year   = {2026},
  url    = {https://drive.google.com/file/d/1AyzdlpLwHCvDvzD9SmHF9UAKnmdf2_j8/view?usp=sharing},
  note   = {Supervisor: Prof. Claudio Cusano, co-supervisor: Dr. Greta Cabassa}
}
```

## License

The code is released under the MIT License. FFHQ and CelebA-HQ have their own licenses, which apply to the images in `assets/`.
