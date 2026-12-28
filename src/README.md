# Code

Run the commands from the repository root. Python 3.12 and the root
[requirements](../requirements.txt) are sufficient for `make check`.

| Command | What it does |
|---|---|
| `make reproduce` | Runs every analysis on the saved measurements and prints its tables |
| `make verify` | Checks the results against the evidence files and the numbers in the paper |
| `make test` | Runs the regression tests of the code and of the paper |
| `make check` | Runs all three on CPU |
| `make paper` | Builds the paper PDF with TeX Live and `latexmk` |

The [analysis modules](analysis/) compute the matching points, the rank
changes, the controls and the comparison of prompt batches. Run a module
without arguments to check its saved summary.

## Measure a checkpoint

[main.py](main.py) loads a [model](models/) and [task prompts](data/), runs
[activation interventions](patching/), and computes [spectral measures](spectral/).
Use a separate Python 3.12 environment with the
[GPU dependencies](../requirements-gpu.txt). The experiments used float32 weights
and CUDA. This example downloads a public checkpoint and writes a task score and
a prompt-by-component matrix under `outputs/`.

```bash
python -m pip install -r requirements-gpu.txt
python -m src.main --model pythia-70m --task ioi --checkpoints 64 \
  --M 100 --seed 0 --device cuda --output-dir outputs/ioi-70m
```

Here `--seed` selects the prompt sample, and the model name selects the training
run. Seed 1234 denotes the original release, and the further training seeds run
from 1 to 9.

The [experiment scripts](experiments/) measure the checkpoints at steps 1,000 to
9,000, the state of the early MLPs and the component interventions. The scripts
in [interventions/](interventions/) measure the three prompt batches and the
selections at the landmarks of the rank. They download each checkpoint at a
recorded revision.

```bash
python src/experiments/step_measurements.py --output outputs/steps
```
