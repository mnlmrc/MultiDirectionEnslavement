# Multi-Direction Enslavement (MDE)

Analysis code for the Multi-Direction Enslavement project. Participants produce
forces with one finger in different directions. The code reads the raw force
recordings and computes the mean force of every finger, to measure how much the
other fingers are "enslaved" by the one being moved.

## Installation

Requires Python ≥ 3.11.

```bash
python -m venv venv
source venv/bin/activate
pip install -e .
```

Dependencies (installed automatically): numpy, pandas, scipy, matplotlib,
seaborn, python-dotenv.

## Configuration

The data are not stored in this repository. Copy the template and set the paths for your machine:

```bash
cp .env.example .env
```

| `.env` variable | In code (`MDE.globals`) | Meaning |
|---|---|---|
| `MDE_BASE_DIR` | `baseDir` | Root folder of the project data (required) |
| `MDE_FORCE_DIR` | `forceDir` | Force subfolder, inside `Raw/` and `Analysis/` (default `force`) |
| `MDE_FS` | `FS` | Dexter sampling rate in Hz (default 200) |
| `MDE_PARTICIPANTS` | `participants` | Participant numbers, comma-separated (default 101) |

`.env` is not tracked by git. [MDE/globals.py](MDE/globals.py) loads it; variables already set in the shell take precedence.

## Data format

Each participant has these raw files in `forceDir`:

- `mde_<subj>.dat`: tab-separated, one row per trial for all blocks. Includes
  `BN` (block), `TN` (trial), `hand`, `finger`, `direction`, `angle`,
  `forceLevel`, `RT`, `ET` and other columns.
- `mde_<subj>_<BB>.mov`: one file per block (e.g. `mde_101_01.mov`) with
  the time series. Each trial starts with a `Trial <n>` line. The columns are
  `trialNum`, `state`, `timeReal`, `time`, `deviceTime`, `timeEMG`,
  `fx1..fx5`, `fy1..fy5` and `enslavement`.

If a block was restarted, the `.dat` file keeps every run but the `.mov` file
holds only the last one. `load_dat` keeps only the last run of each `(BN, TN)`.

## Usage

```python
import MDE.force as force

# mean Fx/Fy of each finger in the last 600 ms of the execution state (state 3),
# one row per trial
df = force.analyse_subj(101)

# other windows or states
df = force.analyse_subj(101, state=3, win=300)
```

`analyse_subj` returns a DataFrame with one row per trial. The columns are
`subj`, the trial descriptors from the `.dat` file, `fx1..fx5` and
`fy1..fy5` (N), and `nSamples`, the number of samples in the window. If a trial
never reached the requested state, its forces are NaN.

Lower-level functions in [MDE/force.py](MDE/force.py):

| Function | Purpose |
|---|---|
| `load_mov(filename)` | Read a `.mov` file into one array |
| `load_dat(subj)` | Read a `.dat` file, dropping trials of restarted blocks |
| `split_trials(mov)` | Split a `.mov` array into `{trial number: samples}` |
| `get_state_window(trial, state, win)` | Samples in the last `win` ms of a state |
| `analyse_trial` / `analyse_block` / `analyse_subj` | Mean finger forces per trial, block or participant |

## Repository layout

```
MDE/            analysis package
  force.py      loading and analysis of force data
  globals.py    settings, loaded from .env
  util.py       utilities (empty)
  vis.py        plotting (empty)
scripts/
  force.py      command-line entry point (work in progress)
```

## Status

Work in progress. `scripts/force.py` does not run yet: `segment_force` is not
defined, `MDE.globals` is not imported, and `gl.participants` does not exist.

## License

MIT. See [LICENSE](LICENSE).
