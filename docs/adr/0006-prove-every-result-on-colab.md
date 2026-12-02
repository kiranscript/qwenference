# Prove every result on Colab

Every published number, speed and parity alike, comes from a session: a fresh Colab VM started by the committed runner, in which both engines are measured on the same GPU. The local GPU is for development only. Nothing measured on it is published or used to set a test bound.

A result is only as good as a skeptic's ability to rerun it. Anyone can get a Colab T4 for free and an L4 for compute units, then run the same command on the same GPU model within minutes. Nobody can rerun a result from one laptop. The local RTX 3050 A is a rare laptop part with its own power limit, and it is easily mistaken for the Ampere RTX 3050 Laptop GPU, as happened while writing this spec. Release 1 therefore publishes the T4 and the L4. The local GPU shares the L4's architecture (sm_89), so kernels written on it run the same code paths as on the L4, but tuning decisions are confirmed in sessions.

What a session does, in order:

1. Provisions a fresh VM with `colab run` (or the same script from a notebook) and installs Python dependencies from the committed lock file, not Colab's preinstalled torch.
2. Downloads the pinned files, checks their sha256 and remakes the Q4_0 with the command in ADR 0004, refusing to continue if any hash differs.
3. Builds llama.cpp at the pinned commit with default build options and the image's `nvcc`, for the VM's GPU.
4. Runs tier-3 and tier-4 parity (ADR 0002) on that GPU.
5. Runs the requested cells under the run protocol (ADR 0005), writing each run's JSON as soon as it finishes, then copies the results into the repo and releases the VM, including when something fails.

Colab gives us no control over clocks, power limits or the image, so the session records them instead: GPU clocks, power, temperature and throttle reasons throughout, plus the GPU's UUID, the driver, the CUDA and `nvcc` versions and the Colab image. VMs differ from each other, so each GPU's grid is run in two sessions on separate VMs. A cell is a win or a loss only if both sessions agree, and otherwise it is a tie (ADR 0005). A free-tier session can be cut off, so a cell's runs always come from one session, and a cell left unfinished is rerun whole in the next one.

## Considered Options

We considered publishing local-GPU cells next to the Colab ones, as earlier drafts of the Release 1 spec did. Iterating locally is quicker, but nobody else can rerun those cells, and a laptop's speed depends on its own power limit and cooling.

We considered Kaggle, because it also gives free GPUs. It doesn't offer the L4, A100 or H100, while Colab offers all of them and the T4 through one CLI, so one runner covers both releases.

We considered paid clouds such as Lambda or RunPod. They give more control over clocks and images, but every skeptic would pay to check a result, and none offers a free GPU.
