"""
Single-trial surface GLM, "least squares all" (LSA), with optional motion censoring (spike regressors).
Same model as surfaceGLM.py except that every encoding and maintenance event gets its own regressor
(16 trials x 2 phases = 32 per run); the test response stays one regressor per run.
- Shifts event onsets by 4 TR (run_start is the 5th scanner trigger; see ONSET_SHIFT)
- Builds design matrices (SPM HRF + polynomial drift + motion regressors), one regressor per event
- Loads fsaverage/fsnative surface time series (R/L), concatenates hemispheres [R, L]
- Optionally adds one spike regressor per censored volume (FD threshold)
- Fits nilearn.run_glm per run
- Saves single-trial betas, one file per session (runs fitted separately, then concatenated along
  trials), in the layout of the GLMsingle betas:
  lsa_beta/beta_trialwise_by_type_sub{N}_ses{S}.npz with keys PFace, PScene, WMFace, WMScene,
  each (n_vertices, n_trials) float32, trials in chronological order within run, runs in order.
  Sessions whose file already exists are skipped.
"""

# =========================
# User settings
# =========================
subID = input("subID: ")
motion_censoring = 1  # set 0 to skip censoring (spike regressors)
brain_space = "fsaverage"  # or "fsnative"

TR = 1.4
n_volumes = 319
nRuns = 8
nSes = 4
motion_threshold = 0.5  # FD threshold
TYPES = ["PFace", "PScene", "WMFace", "WMScene"]  # event types that get one regressor per event

# run_start is stamped at the 5th scanner trigger (experiment/run_experiment.m), i.e. 4 TR
# after the start of the first saved volume. Event onsets are relative to run_start, so
# 4 TR are added to every onset right after the event files are read.
ONSET_SHIFT = 4 * TR  # 5.6 s

# =========================
# Imports
# =========================
import time
from pathlib import Path

import numpy as np
import pandas as pd

from nilearn import surface
from nilearn.glm.first_level import run_glm, make_first_level_design_matrix


# =========================
# Helper functions
# =========================
def spike_regressors(censored_indices):
    """One-hot regressors, one column per censored volume. Shape (n_volumes, n_censored).

    A spike regressor absorbs its volume completely, so that volume no longer contributes
    to any other beta. Rows are not deleted because the AR(1) noise model of run_glm
    needs evenly spaced samples.
    """
    spikes = np.zeros((n_volumes, len(censored_indices)))
    spikes[censored_indices, np.arange(len(censored_indices))] = 1.0
    return spikes


def ensure_dir(path: Path):
    """Create directory if it does not exist."""
    path.mkdir(parents=True, exist_ok=True)


# =========================
# Main
# =========================
start_time = time.time()

subID_int = int(subID)
frame_times = np.arange(n_volumes) * TR

cwd = Path.cwd()
fs_dir = cwd / brain_space
space_suffix = f"space-{brain_space}"

# Output dir
output_dir = cwd / "lsa_beta"
ensure_dir(output_dir)

# Determine run counts per session (special-case: sub-09)
if subID_int == 9:
    run_counts = {1: 8, 2: 8, 3: 7, 4: 9}
else:
    run_counts = {ses: nRuns for ses in range(1, nSes + 1)}

# Enumerate all runs in order
all_runs = [(ses, run) for ses, max_run in run_counts.items() for run in range(1, max_run + 1)]
n_total_runs = len(all_runs)

# =========================
# Read event files (assumes event_sub{subID}_run{k}.csv is sequentially numbered)
# =========================
event_files = [cwd / "event" / f"event_sub{subID}_run{i}.csv" for i in range(1, nSes * nRuns + 1)]
events = [pd.read_csv(f) for f in event_files]
for ev in events:
    ev["onset"] = ev["onset"] + ONSET_SHIFT
    # One regressor per event of TYPES (PFace_01 ... PFace_08; csv rows are chronological within
    # each type). Other events (TestResp) keep their name, i.e. one regressor per run.
    number = ev.groupby("trial_type").cumcount() + 1  # 1, 2, ... within each type
    single = ev["trial_type"].isin(TYPES)
    ev.loc[single, "trial_type"] += "_" + number[single].astype(str).str.zfill(2)

# =========================
# Build design matrices
# =========================
design_matrices = []
motion_columns = ["trans_x", "trans_y", "trans_z", "rot_x", "rot_y", "rot_z"]

for i, (ses, run) in enumerate(all_runs):
    motion_df = pd.read_csv(
        cwd / "tsv" / f"sub-0{subID}_ses-0{ses}_task-prm_run-0{run}_desc-confounds_timeseries.tsv",
        sep="\t",
    )
    motion = motion_df[motion_columns].values

    dm = make_first_level_design_matrix(
        frame_times,
        events[i],
        hrf_model="spm",
        drift_model="polynomial",
        drift_order=3,
        add_regs=motion,
        add_reg_names=motion_columns,
    )
    design_matrices.append(dm)

# =========================
# Prepare functional file lists (surface)
# =========================
file_namesR = [
    fs_dir / f"sub-0{subID}_ses-0{ses}_task-prm_run-{run:02d}_hemi-R_{space_suffix}_bold.func.gii"
    for ses, run in all_runs
]
file_namesL = [
    fs_dir / f"sub-0{subID}_ses-0{ses}_task-prm_run-{run:02d}_hemi-L_{space_suffix}_bold.func.gii"
    for ses, run in all_runs
]

# =========================
# Run-wise GLM
# =========================
for i, (ses, run) in enumerate(all_runs):
    out_file = output_dir / f"beta_trialwise_by_type_sub{subID}_ses{ses}.npz"
    if out_file.exists():
        print(f"{out_file.name} already exists, skipped (run {run})")
        continue
    if run == 1:
        beta_ses = {t: [] for t in TYPES}  # collects the betas of this session

    motion_file = cwd / "tsv" / f"sub-0{subID}_ses-0{ses}_task-prm_run-{run:02d}_desc-confounds_timeseries.tsv"
    if not motion_file.exists():
        raise FileNotFoundError(f"Missing motion file: {motion_file}")

    motion_data = pd.read_csv(motion_file, sep="\t")
    fd = motion_data["framewise_displacement"].fillna(0)
    censor_mask = fd > motion_threshold

    # Load surface functional data
    func_right = surface.load_surf_data(file_namesR[i])
    func_left = surface.load_surf_data(file_namesL[i])

    censored_indices = np.where(censor_mask)[0]

    # Force float64 + concatenate hemispheres
    func_right = func_right.astype(np.float64)
    func_left = func_left.astype(np.float64)
    func_concat = np.concatenate([func_right, func_left])  # [R, L], as the GLMsingle betas

    # Fit GLM
    print(f"fitting run #{i + 1} (ses {ses}, run {run})...")
    X = design_matrices[i].values
    # Motion censoring (spike regressors) toggle. The spike columns go last, so the first
    # rows of theta keep the layout of the design matrix.
    if motion_censoring == 1:
        X = np.hstack([X, spike_regressors(censored_indices)])
    Y = func_concat.T
    labels, estimates = run_glm(Y, X, n_jobs=6)

    # Collect the betas of this run (regressors, vertices)
    beta_run = np.full((X.shape[1], Y.shape[1]), np.nan, dtype=np.float32)
    for lab, res in estimates.items():
        mask = (labels == lab)  # Voxels belonging to this label
        beta_run[:, mask] = res.theta

    # Keep the single-trial betas only: (vertices, trials) per type, trials in chronological order
    columns = list(design_matrices[i].columns)
    for t in TYPES:
        idx = [k for k, name in enumerate(columns) if name.startswith(f"{t}_")]
        beta_ses[t].append(beta_run[idx].T)

    # Save after the last run of the session
    if run == run_counts[ses]:
        np.savez(out_file, **{t: np.concatenate(beta_ses[t], axis=1) for t in TYPES})
        print(f"saved {out_file.name}")

elapsed_time = time.time() - start_time
print(f"elapsed time: {elapsed_time:.3f} seconds")