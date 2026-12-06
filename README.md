# HydroCD

Code accompanying *Upstream traceability of water quality deterioration across China’s high-frequency monitoring network* by Ke Yu and colleagues. This repository contains the two-stage training implementation, event and analysis scripts, eight model configurations, a synthetic CPU example, and tools to check the reported results and redraw figures. The companion Zenodo deposit contains the processed data and figure workbooks used by those tools.

## Run the public checks

Extract the two archives side by side. The code looks for the `zenodo/` directory next to the code directory. Set `HYDROCD_DATA_ROOT` to the extracted data directory if it is elsewhere. Run the commands from the code directory.

The reference workflow was tested on Windows with CPython 3.10.11 and CPU PyTorch 2.8.0. The checks were also run on macOS arm64 with CPython 3.12.14 and the pinned dependencies. On macOS, create a virtual environment and install `requirements.txt` from PyPI.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

For a Windows CPU environment, download the wheels on a connected machine with the same operating system, architecture and Python version.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip download --only-binary=:all: --no-deps --index-url https://download.pytorch.org/whl/cpu -d wheelhouse torch==2.8.0
python -m pip download --only-binary=:all: --index-url https://pypi.org/simple --find-links wheelhouse -d wheelhouse "torch==2.8.0+cpu" -r requirements.txt
```

With `wheelhouse/` available, install and run the checks.

```powershell
python -m pip install --no-compile --no-index --find-links wheelhouse -r requirements.txt
python -m pip check
python -B -m unittest -v test_s6
python -B demo.py --output demo_result.json
python -B reproduce.py --output reproduced
python -B verify.py --output statistics.json
```

`demo.py` runs both training stages on synthetic data. `reproduce.py` draws 11 figures from the released workbooks, reads the Supplementary Fig. 2 schematic and writes previews of the measured curves in Figs. 2d, 3d and 5b. The plots use portable layouts. The portable Fig. 4c shows the overall and variable-specific seasonal comparisons. Regional comparisons are in sheet `c` of `Fig4.xlsx`. `verify.py` checks the event inventories, reconstructs chain depths, recalculates statistics from the archived permutation counts and checks the figure data. It also compares the three exported curves with their station-level checksums.

## Analysis and access

Nationwide event detection uses observations at or before 08:00 Beijing time on 1 March 2025. The archived model fits and support estimates are used for retained events. The released case curves use the plotting windows documented in the companion data README.

The archived scripts in `code/` document the original analysis. Rerunning those analyses requires the original observations, model inputs and checkpoints. Some scripts also require archived helper modules, map layers and geospatial libraries. With authorised inputs, `strict_events.py` applies the cutoff before event detection. Pass an observation CSV with Beijing local times in `tm` without a time-zone offset, a station CSV with `station_id` and `type_id`, and an authorised output directory. Use `--help` for the arguments. Requests to verify the study against the full national archive may be directed to the corresponding author.

For the support decomposition in Eq. (S6), the extractor aligns local, upstream and residual terms to the sign of the standardized target, retains their nonnegative parts and divides each by their sum. If the sum is zero, the three shares are zero and the dominant term is uncertain. The tests also cover the archived convention of using a positive orientation when `abs(Y) <= 1e-8`. The signed diagnostic uses `max(abs(Y), 1e-8)` as its denominator.

## Citation

Cite the article and the versioned records for the code and data used in the analysis.
