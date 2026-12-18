# Galaxy CTM

Galaxy CTM classifies galaxy morphologies in [Galaxy10 DECals](https://astronn.readthedocs.io/en/stable/galaxy10.html) using a [Continuous Thought Machine (CTM)](https://arxiv.org/abs/2505.05522). The ResNet backbone extracts spatial features. At each internal tick, neuron-level models process activation histories, and pairwise neural synchronisation drives attention over those features and produces ten class logits. The model scores each tick by one minus the normalised entropy of its class distribution. Evaluation selects the highest-certainty tick independently for each image.

The main training entry point is [`code/ctm_u1.py`](code/ctm_u1.py). It uses a randomly initialised `resnet34-1` backbone, a 128-dimensional CTM state, eight attention heads, and a ten-tick activation history.

## Dependencies and data

Use Python 3.11, as recorded in the experiment logs. Install a matched pair of PyTorch and TorchVision builds for your platform using the [PyTorch installation selector](https://pytorch.org/get-started/locally/), then install the remaining training dependencies. The astroNN 1.1 loader uses TensorFlow and HDF5 through its dependencies.

```sh
python3.11 -m venv .venv
. .venv/bin/activate
# Install torch and torchvision using the command from the PyTorch selector.
python -m pip install 'astroNN==1.1.0' 'setuptools<81' numpy huggingface_hub
```

`load_galaxy10()` downloads `Galaxy10_DECals.h5` on first use and caches it under `~/.astroNN/datasets/`. The dataset contains 17,736 images at 256 × 256 pixels with three channels in g, r, z order. The script converts the full dataset to floating-point tensors in memory, shuffles it, and takes the first 15,962 images for training and the remaining 1,774 for evaluation. Allow several GB of host RAM beyond the 2.54 GB download. The default batch size of 256 is intended for a CUDA GPU with sufficient memory. Lowering it changes the experiment configuration.

Install `fvcore` for `code/ctm_u1_gflops.py`. The analysis notebook uses Jupyter, Matplotlib, Seaborn, and scikit-learn. The [vendored CTM requirements](continuous-thought-machines/requirements.txt) cover the upstream demos and tasks.

## Training

Run from the repository root. The script includes a machine-specific import path. Setting `PYTHONPATH` makes the vendored CTM importable from this checkout. If the hard-coded path exists and points to a different CTM copy on your machine, remove that `sys.path.insert` line before running.

```sh
PYTHONPATH="$PWD/continuous-thought-machines${PYTHONPATH:+:$PYTHONPATH}" \
  python -u code/ctm_u1.py | tee run-resnet34-1.log
```

The script uses PyTorch seed 158, random horizontal and vertical flips and rotations for training, and unaugmented evaluation images. It trains for 100 epochs using AdamW at an initial learning rate of `3e-4`, cosine annealing, and mixed precision on CUDA. It starts with two internal ticks and switches to five after epoch 20, carrying over model weights and restarting the optimiser and learning-rate schedule. The loss averages cross-entropy at the minimum-loss tick and at the highest-certainty tick. The script reports loss and accuracy each epoch and writes final weights to `ctm_gz10_fast.pt` in the working directory. Move that file before another run if you want to retain it.

## Inference

Run the following with the same `PYTHONPATH` as training. Use the configuration that produced the checkpoint. The example uses the five-tick `resnet34-1` configuration from the current trainer. Import the vendored model directly because importing the training script starts training.

```python
import torch
from astroNN.datasets import load_galaxy10
from models.ctm import ContinuousThoughtMachine

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = ContinuousThoughtMachine(
    iterations=5, d_model=128, d_input=128, heads=8,
    n_synch_out=32, n_synch_action=32, synapse_depth=2,
    memory_length=10, deep_nlms=True, memory_hidden_dims=32,
    do_layernorm_nlm=False, backbone_type="resnet34-1",
    positional_embedding_type="none", out_dims=10, dropout=0.1,
    prediction_reshaper=[-1],
).to(device)
checkpoint = torch.load("ctm_gz10_fast.pt", map_location=device, weights_only=True)
model.load_state_dict(checkpoint["model"])
model.eval()

# Use the first held-out image under the training split.
images, _ = load_galaxy10()
split = int(0.9 * len(images))
index = torch.randperm(len(images), generator=torch.Generator().manual_seed(158))[split]
batch = torch.as_tensor(images[index.item()]).permute(2, 0, 1)
batch = batch.unsqueeze(0).to(device=device, dtype=torch.float32) / 255.0

with torch.inference_mode():
    logits, certainties, _ = model(batch)
    ticks = certainties[:, 1, :].argmax(dim=1)
    selected_logits = logits.gather(
        2, ticks[:, None, None].expand(-1, logits.size(1), 1)
    ).squeeze(2)
    print(selected_logits.argmax(dim=1).tolist())
```

The output is a zero-based [Galaxy10 DECals class ID](https://astronn.readthedocs.io/en/stable/galaxy10.html). For another DECals image, use the same channel order and pixel scaling and omit training augmentation. Use CUDA autocast to match the trainer's evaluation precision on CUDA.

## Reproducing results

1. Run the current trainer for the `resnet34-1` experiment. For the earlier backbone runs, use `code/ctm_u1.py` from commit `ee7e5ad` for `resnet18-4` or `376a04d` for `resnet18-2`, and save each run's checkpoint separately. Record the dataset checksum, package versions, GPU, and CUDA/cuDNN versions. The script enables cuDNN benchmarking, so a fixed seed alone does not guarantee identical metrics.
2. Compare epoch-wise loss and accuracy against the checked-in logs. The table gives the recorded final epoch, so compare against epoch 100 rather than the best epoch. The `resnet54-1` and `resnet50-1` logs record failed runs.

   | Backbone | Recorded epoch-100 test accuracy | Log |
   | --- | ---: | --- |
   | `resnet18-2` | 83.09% | [log_u1.txt](log_u1.txt) |
   | `resnet18-4` | 85.40% | [log_u1_18_4.txt](log_u1_18_4.txt) |
   | `resnet34-1` | 81.29% | [log_u1_34_1.txt](log_u1_34_1.txt) |

3. Run `code/ctm_u1_gflops.py` with the same environment and import-path setup to regenerate the FLOP estimates in [`log_gflops.txt`](log_gflops.txt). That script uses `resnet18-2` and reports estimates for two and five internal ticks.
4. Use [`code/nb1.ipynb`](code/nb1.ipynb) for the confusion matrix and case visualisations. Its saved configuration expects a five-tick `resnet18-3` model, a local `ctm_gz10_fast2.pt` checkpoint, and split seed 42. To analyse a fresh run, update the import path, checkpoint path, model configuration, and split seed to match that run.

The checkout includes logs and rendered figures. Exact manuscript replication still requires the manuscript-to-run mapping, original checkpoints or complete run configurations, dependency versions, and the figure-generation inputs. The notebook's original checkpoint and the manuscript are absent from this checkout.

## License and upstream attribution

Galaxy CTM code is licensed under the [Apache License, Version 2.0](LICENSE).

The vendored [Sakana AI Continuous Thought Machines source](https://github.com/SakanaAI/continuous-thought-machines) carries [Apache License 2.0](continuous-thought-machines/LICENSE). The Galaxy trainer imports its model and classification loss directly. [`code/ctm_u3.py`](code/ctm_u3.py) adapts the upstream MNIST tutorial to Galaxy10, and [the MNIST tutorial export](code/%23%20%25%25%20%5Bmarkdown%5D.py) also derives from that tutorial. Preserve applicable upstream license and attribution notices and identify modifications when redistributing adapted files. [Upstream MNIST tutorial](https://github.com/SakanaAI/continuous-thought-machines/blob/main/examples/01_mnist.ipynb).
