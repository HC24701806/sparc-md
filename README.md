# Physically Aware Post-Training for Diffusion-Based Protein Dynamics

Molecular dynamics (MD) has been proven to be an effective tool for simulating protein ensembles, kinetics, and state transitions. Inspired by the autoregressive nature of classical MD, autoregressive diffusion models have been proposed to offer significant speedups for simulating microsecond-scale protein dynamics. Unfortunately, they also suffer from error accumulation and structural degradation over time. To address this, we introduce SPARC-MD, a state-of-the-art, all-atom MD diffusion model trained with a novel physically aware post-training method. Our method (1) achieves near state-of-the-art performance on ensemble accuracy with only teacher forcing and MSE loss, (2) mitigates autoregressive error accumulation by simulating inference-style errors with short rollouts, and (3) enforces local geometric constraints by backpropagating a physical loss gradient through the denoising steps of the inference sampler. SPARC-MD achieves state-of-the-art performance on the ATLAS benchmark with substantial improvements in protein flexibility and distributional accuracy while being $1.57\times$ faster than previous methods. Our method also decreases the magnitude of energy fluctuations by 70\% and drift by 67\% compared to baseline methods while increasing the fraction of locally structurally valid states by $2.13\times$. All in all, SPARC-MD efficiently generates protein trajectories that reproduce ensemble characteristics and satisfy local structural constraints, thus taking an important step towards biologically accurate diffusion MD.

## Setup and Installation

On a Linux x86-64 machine with an NVIDIA GPU, create and activate the `sparcmd` Conda environment. Install the dependencies and set `ROOT` to the directory where you want to store data and runs.

```bash
conda create -n sparcmd -c nvidia -c conda-forge python=3.11 pip cuda-toolkit=12.9
conda activate sparcmd
export CUDA_HOME="$CONDA_PREFIX"
python -m pip install --index-url https://download.pytorch.org/whl/cu129 \
    torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0
python -m pip install -r sparcmd/requirements.txt
python -m pip check

export ROOT=/path/to/data-and-runs
mkdir -p "$ROOT"
```

For training and benchmark evaluation, use a C++ compiler supported by CUDA 12.9. Install CUTLASS and set `CUTLASS_PATH` before running either launcher.

```bash
git clone https://github.com/NVIDIA/cutlass.git "$ROOT/cutlass"
export CUTLASS_PATH="$ROOT/cutlass"
```

## Inference

Supply an input PDB and a [trained SPARC-MD checkpoint](https://huggingface.co/hc06/sparcmd).

```bash
./sparcmd/inference.sh /path/to/input.pdb /path/to/sparcmd.pt
```

The launcher writes a PDB and an XTC trajectory under `sparcmd/outputs/`. Set `TOTAL_LEN` to control the number of frames, including the initial frame, and `TIME_INTERVAL` to control frame spacing in nanoseconds.

## Prepare ATLAS

For training and benchmark evaluation, download the Protenix data archive before preparing ATLAS.

```bash
mkdir -p "$ROOT/pdb"
wget -O "$ROOT/release_data.tar.gz" https://af3-dev.tos-cn-beijing.volces.com/release_data.tar.gz
tar -xzf "$ROOT/release_data.tar.gz" -C "$ROOT/pdb"
```

Install `aria2c` before downloading ATLAS. The encoder expects its initialization weights at `$ROOT/protenix-v2.pt`. Downloading and preprocessing ATLAS can take a day or more.

```bash
mkdir -p "$ROOT/ATLAS/downloads"
cp data/ATLAS/*.csv "$ROOT/ATLAS/"
python data/ATLAS/download_ATLAS.py \
    --pdb-list data/ATLAS/2024_11_18_ATLAS_pdb.txt \
    --dest "$ROOT/ATLAS/downloads"
./sparcmd/scripts/prepare_data.sh
```

The encoder uses one GPU. Select it with `CUDA_VISIBLE_DEVICES` (default `0`). Missing protein sequences are sent to the Protenix MSA service for alignment. The encoder caches results under `$ATLAS_ROOT` (default `$ROOT/ATLAS`) and writes progress to `$ROOT/state/atlas_encode/report.json`. It reserves 150 GiB of free disk space by default. Set `ENCODE_RESERVE_GIB` to adjust this threshold.

Reruns reuse valid embeddings, including those from earlier encoders. To regenerate all embeddings with the new settings, move the existing `embeddings/` directory aside first.

## Training

Authenticate with Weights & Biases using `wandb login` or set `WANDB_API_KEY`, then run the training launcher.

```bash
./sparcmd/train.sh
```

The launcher defaults to four GPUs and runs base training followed by post-training. See [train.sh](sparcmd/train.sh) for the training parameters. Checkpoints are saved under `$ROOT/sparcmd_runs/`. To resume, pass both `CKPT` and `EMA_CKPT`. Set `START_NEW_RUN=true` to write to a new run directory.

## Evaluation

After preparing ATLAS, evaluate an EMA checkpoint on the test split.

```bash
CKPT=/path/to/sparcmd.pt ./sparcmd/eval.sh
```

The launcher writes `eval_metrics.csv` and prints its path.

## Trajectory diagnostics

Run per-system diagnostics on a trained checkpoint.

```bash
CKPT=/path/to/sparcmd.pt SYSTEMS="system_1,system_2,system_3" ./sparcmd/tests/run_trajectory_metrics.sh
```

Results are saved under `metrics/`. Set `SYSTEMS` to a comma-separated list to choose which systems to score.

## Physical scoring

Install [MolProbity](https://github.com/rlabduke/MolProbity) under `$ROOT/molprobity` or set `MOLPROBITY_ROOT`. Obtain [CHARMM](https://brooks.chem.lsa.umich.edu/register/), build it as a shared library, and install pyCHARMM into the active Python environment.

```bash
export CHARMM_DIR=/path/to/charmm
(cd "$CHARMM_DIR" && ./configure --as-library --prefix "$CHARMM_DIR" && make -C build/cmake install)
python -m pip install "$CHARMM_DIR/tool/pycharmm"
export CHARMM_LIB_DIR="$CHARMM_DIR/lib"
```

Run the physical scoring launcher with a checkpoint for generated trajectories or with `CKPT=""` for the ATLAS reference trajectories. Results are saved under `phys/`.

```bash
CKPT=/path/to/sparcmd.pt ./sparcmd/tests/run_trajectory_phys.sh
```

## Acknowledgements

This work is built off [Protenix](https://github.com/bytedance/Protenix), a structure predictor model by ByteDance.

## Citation

```bibtex
@misc{cong2026physicallyawareposttrainingdiffusionbased,
      title={Physically Aware Post-Training for Diffusion-Based Protein Dynamics},
      author={Haolin Cong and Kevin Han and Xiaoyu Wu and Niloofar Mireshghallah},
      year={2026},
      eprint={2612.46024},
      archivePrefix={arXiv},
      primaryClass={cs.AI},
      url={https://arxiv.org/abs/2612.46024},
}
```
