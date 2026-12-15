"""
ROI-wise decoding & CCGP with permutation nulls (surface beta).

- Load GLMsingle betas per session (npz), average over 10 samples per rep
- Optionally exclude specific poor runs
- ROI loop (parallel, demo=0; run with OMP_NUM_THREADS=1):
    - ROI mask from HCP-MMP1 annot (or Glasser_mask_new.json); each task gets only its ROI's columns
    - Standardize within each run: one mean and SD over the run's trials (4 conditions) and the ROI's vertices
    - GroupKFold by run
    - Train/test with PCA(train only) + L2 LogisticRegression (C = 1), one fit per label column
      (true labels and all permutations); GPU = 1 fits all columns at once with Apple MLX
      (Newton-CG, fit_logistic_gpu; MLX is in ~/miniconda3 base, not in environment.yml)
    - Permutation nulls (within-run shuffling), all drawn before any fit; seeds fixed per ROI (1000 * subID + ROI index)
    - XOR2 / CCGP2 nulls (labels shuffled in one phase only), as in condition_decoding_runwise.py
    - Save summary CSV (columns as condition_decoding_runwise.py)

DEMO special mode (demo=1):
- Fixed params: subID=2, exclude=0, atlas=2
- File pattern: beta_condition_specific_sub{subID}_ses{ses}_demo.npz
- No ROI loop, no 2nd ProcessPoolExecutor
- Use X = beta_array (no ROI masking)
- Permutations reduced to 10
- Print to terminal only:
    Feature_Decoding_Accuracy
    XOR_Decoding_Accuracy
    CCGP_Feature_Decoding_Accuracy
    Tradeoff index = log(XOR/CCGP_Feature)
- No saving

NOTE (spawn-safe on macOS):
- All ProcessPoolExecutor usage is inside main()
- Workers do not rely on globals; everything passed via args
"""

# =========================
# Imports (top-level; safe)
# =========================
import json
import warnings
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
import pandas as pd
import nibabel as nib

from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold


# =========================
# Load and preprocess betas (per session)
# =========================
def load_and_process_beta(ses: int, subID: int, base_dir: Path, demo: int):
    """
    Load betas for one session and average within last dimension (=10).

    Expected file:
      demo=0: single_beta/beta_condition_specific_sub{subID}_ses{ses}.npz
      demo=1: single_beta/beta_condition_specific_sub{subID}_ses{ses}_demo.npz

    Returns:
        beta_FP, beta_SP, beta_FWM, beta_SWM (each: vox x (runs*reps))
    """
    if demo == 1:
        filename = base_dir / f"beta_condition_specific_sub{subID}_ses{ses}_demo.npz"
    else:
        filename = base_dir / f"beta_condition_specific_sub{subID}_ses{ses}.npz"

    if not filename.exists():
        print(f"File {filename} not found. Skipping.")
        return None

    beta_npz = np.load(filename)

    def _avg10(arr):
        return arr.reshape(arr.shape[0], -1, 10).mean(axis=2)

    beta_FP = _avg10(beta_npz["arr_0"])
    beta_SP = _avg10(beta_npz["arr_1"])
    beta_FWM = _avg10(beta_npz["arr_2"])
    beta_SWM = _avg10(beta_npz["arr_3"])

    print(f"Loaded {filename}")
    return beta_FP, beta_SP, beta_FWM, beta_SWM


# =========================
# Permutation helpers
# =========================
def permute_within_run_all4(condition_list, run_list, n_perm):
    """Within each run, permute labels among all 4 conditions."""
    out = np.empty((n_perm, len(condition_list)), dtype=condition_list.dtype)
    runs = np.unique(run_list)
    for p in range(n_perm):
        shuf = condition_list.copy()
        for r in runs:
            idx = np.where(run_list == r)[0]
            shuf[idx] = np.random.permutation(condition_list[idx])
        out[p] = shuf
    return out


def permute_within_run_split12_34(condition_list, run_list, n_perm):
    """Within each run, permute only within {1,2} and within {3,4} separately."""
    out = np.empty((n_perm, len(condition_list)), dtype=condition_list.dtype)
    runs = np.unique(run_list)
    for p in range(n_perm):
        shuf = condition_list.copy()
        for r in runs:
            idx_run = np.where(run_list == r)[0]
            idx_12 = idx_run[np.isin(condition_list[idx_run], [1, 2])]
            idx_34 = idx_run[np.isin(condition_list[idx_run], [3, 4])]
            shuf[idx_12] = np.random.permutation(condition_list[idx_12])
            shuf[idx_34] = np.random.permutation(condition_list[idx_34])
        out[p] = shuf
    return out


def permute_within_run_split13_24(condition_list, run_list, n_perm):
    """Within each run, permute only within {1,3} and within {2,4} separately."""
    out = np.empty((n_perm, len(condition_list)), dtype=condition_list.dtype)
    runs = np.unique(run_list)
    for p in range(n_perm):
        shuf = condition_list.copy()
        for r in runs:
            idx_run = np.where(run_list == r)[0]
            idx_13 = idx_run[np.isin(condition_list[idx_run], [1, 3])]
            idx_24 = idx_run[np.isin(condition_list[idx_run], [2, 4])]
            shuf[idx_13] = np.random.permutation(condition_list[idx_13])
            shuf[idx_24] = np.random.permutation(condition_list[idx_24])
        out[p] = shuf
    return out


def permute_within_run_subset(condition_list, run_list, n_perm, subset):
    """Within each run, permute labels only among rows whose condition is in <subset>;
    all other labels are kept."""
    out = np.empty((n_perm, len(condition_list)), dtype=condition_list.dtype)
    runs = np.unique(run_list)
    for p in range(n_perm):
        shuf = condition_list.copy()
        for r in runs:
            idx_run = np.where(run_list == r)[0]
            idx = idx_run[np.isin(condition_list[idx_run], subset)]
            shuf[idx] = np.random.permutation(condition_list[idx])
        out[p] = shuf
    return out


# =========================
# Classifier: one L2 logistic regression per label column
# (same as subcategory_decoding_LSA.py)
# =========================
def fit_logistic_gpu(X, Y, n_newton=40, n_cg=60, tol=1e-2):
    """L2 logistic regression (C = 1, intercept penalized as in liblinear) for all label columns at once,
    by Newton-CG on the GPU (Apple MLX; imported only here).

    X: (trials, features); Y: (trials, columns), classes 0/1.
    Returns W: (features + 1, columns), last row = intercept. Warns if the largest |gradient| stays above tol.
    """
    import mlx.core as mx
    X = mx.array(np.hstack([X, np.ones((len(X), 1))]).astype(np.float32))
    S = mx.array((2 * Y - 1).astype(np.float32))                   # classes as -1/+1
    W = mx.zeros((X.shape[1], S.shape[1]), dtype=mx.float32)
    zero = mx.zeros_like(S)
    loss = lambda W, SZ: 0.5 * mx.sum(W * W, axis=0) + mx.sum(mx.logaddexp(zero, -SZ), axis=0)
    SZ = S * (X @ W)
    f = loss(W, SZ)
    for _ in range(n_newton):
        p = mx.sigmoid(SZ)
        G = W - X.T @ (S * (1 - p))                                 # gradient
        max_grad = float(mx.max(mx.abs(G)))
        if max_grad < tol:
            break
        D = p * (1 - p)
        # Newton direction: solve (I + X' D X) step = G by conjugate gradient, all columns at once
        step = mx.zeros_like(G); R = G; Q = R; rs = mx.sum(R * R, axis=0); rs0 = rs
        for k in range(n_cg):
            H = Q + X.T @ (D * (X @ Q))
            a = rs / (mx.sum(Q * H, axis=0) + 1e-20)
            step = step + a * Q; R = R - a * H
            rs_new = mx.sum(R * R, axis=0); Q = R + (rs_new / (rs + 1e-20)) * Q; rs = rs_new
            if k % 3 == 2 and float(mx.max(rs / (rs0 + 1e-20))) < 1e-4:
                break
        # Backtracking line search, per column (Armijo)
        dSZ = S * (X @ step); slope = mx.sum(G * step, axis=0); t = mx.ones_like(f)
        for _ in range(12):
            f_new = loss(W - t * step, SZ - t * dSZ)
            bad = f_new > f - 1e-4 * t * slope + 1e-5 * mx.abs(f)
            if not bool(mx.any(bad)):
                break
            t = mx.where(bad, t * 0.5, t)
        W = W - t * step
        SZ = S * (X @ W)
        f = loss(W, SZ)
        mx.eval(W, SZ, f)
    if max_grad >= tol:
        warnings.warn(f"fit_logistic_gpu: largest |gradient| {max_grad:.3g} >= {tol}")
    return np.array(W)


def fit_predict(X_train, Y_train, X_tests, use_gpu=0):
    """Fit one L2 logistic regression (C = 1, liblinear) per label column and predict the test sets.

    X_train: (trials, features), PCA scores; Y_train: (trials, columns), classes 0/1, one column
    per label set (true labels and permutations); X_tests: list of (trials, features).
    Returns a list of (trials, columns) predicted classes, one per test set.
    use_gpu = 1: fit all columns at once with fit_logistic_gpu instead of liblinear.
    """
    if use_gpu == 1:
        W = fit_logistic_gpu(X_train, Y_train)
        return [(np.hstack([X, np.ones((len(X), 1))]) @ W >= 0).astype(int) for X in X_tests]
    preds = [np.empty((len(X), Y_train.shape[1]), dtype=int) for X in X_tests]
    for c in range(Y_train.shape[1]):
        clf = LogisticRegression(solver="liblinear").fit(X_train, Y_train[:, c])
        for pred, X in zip(preds, X_tests):
            pred[:, c] = clf.predict(X)
    return preds


# =========================
# Core decoding (single "unit": ROI or whole-brain)
# =========================
def run_decoding_unit(
    X: np.ndarray,
    condition_list: np.ndarray,
    run_list: np.ndarray,
    nRuns_total: int,
    n_reps: int,
    nFolds: int,
    decodingPCA_n_components,
    n_permutations: int,
    use_gpu: int = 0
):
    """
    IMPORTANT:
    - This function standardizes X in-place.
      If you need to preserve original X, pass X.copy().
    - All permutations are drawn before any fit: liblinear draws a seed from the global NumPy RNG
      at every fit, so drawing them in between would make them depend on the number of fits.
    - Each classifier is fitted once for the true labels and all permutations (label matrix
      [true | permutations], fit_predict); use_gpu = 1 fits them all at once on the GPU (Apple MLX).
    """

    # ---- standardize within each run across 4 conditions ----
    for run_idx in range(nRuns_total):
        trial_indices = []
        for cond_idx in range(4):
            for rep_idx in range(n_reps):
                trial_idx = cond_idx * nRuns_total * n_reps + run_idx * n_reps + rep_idx
                trial_indices.append(trial_idx)
        block = X[trial_indices]
        X[trial_indices] = (block - block.mean()) / block.std()   # one mean and SD per run (all trials and vertices)

    cv = GroupKFold(n_splits=nFolds)
    N = n_permutations

    # ---- permutations (all drawn here, see docstring) ----
    all_shuf_4 = permute_within_run_all4(condition_list, run_list, N)            # blocks 1
    all_shuf_12_34 = permute_within_run_split12_34(condition_list, run_list, N)  # block 2
    all_shuf_13_24 = permute_within_run_split13_24(condition_list, run_list, N)  # block 3
    shuf_P = permute_within_run_subset(condition_list, run_list, N, [1, 2])      # block 4: P shuffled only
    shuf_WM = permute_within_run_subset(condition_list, run_list, N, [3, 4])     # block 4: WM shuffled only

    def labels(shuf, rows):
        """(rows, 1 + N) condition labels: column 0 true, columns 1..N permutations."""
        return np.column_stack([condition_list[rows], shuf[:, rows].T])

    def acc(pred, y):
        """Accuracy per label column."""
        return (pred == y).mean(axis=0)

    names = ["Feature", "Task", "XOR", "PtoWM", "WMtoP", "FtoS", "StoF",
             "FeatureInP", "FeatureInWM", "TaskInF", "TaskInS",
             "XOR_Pshuf", "XOR_WMshuf", "PtoWM_Pshuf", "WMtoP_Pshuf", "PtoWM_WMshuf", "WMtoP_WMshuf"]
    accs = {k: [] for k in names}                                                 # true labels, per fold
    nulls = {k: np.zeros((N, nFolds), dtype=np.float32) for k in names}           # permutations x fold

    def store(name, fold_idx, a):
        accs[name].append(a[0])
        nulls[name][:, fold_idx] = a[1:]

    for fold_idx, (train_idx, test_idx) in enumerate(cv.split(X, condition_list, groups=run_list)):
        # ==========
        # Block 1: Feature, Task, XOR (all 4 conditions)
        # ==========
        pca = PCA(n_components=decodingPCA_n_components)
        X_train_pca = pca.fit_transform(X[train_idx])
        X_test_pca = pca.transform(X[test_idx])
        Y_tr, Y_te = labels(all_shuf_4, train_idx), labels(all_shuf_4, test_idx)
        for name, pos in (("Feature", [2, 4]), ("Task", [3, 4]), ("XOR", [2, 3])):
            (pred,) = fit_predict(X_train_pca, np.isin(Y_tr, pos).astype(int), [X_test_pca], use_gpu)
            store(name, fold_idx, acc(pred, np.isin(Y_te, pos).astype(int)))

        pca_scores = {}
        # ==========
        # Blocks 2 and 3: within one half, and cross-generalization to the other half.
        # The cross (CCGP) null uses the same classifier as the within null, so each is fitted once.
        # (train conditions, positive class, test conditions of the other half, its positive class)
        # ==========
        for shuf, within, cross, train_conds, pos, other_conds, other_pos in (
            (all_shuf_12_34, "FeatureInP", "PtoWM", [1, 2], 2, [3, 4], 4),
            (all_shuf_12_34, "FeatureInWM", "WMtoP", [3, 4], 4, [1, 2], 2),
            (all_shuf_13_24, "TaskInF", "FtoS", [1, 3], 3, [2, 4], 4),
            (all_shuf_13_24, "TaskInS", "StoF", [2, 4], 4, [1, 3], 3),
        ):
            tr = train_idx[np.isin(condition_list[train_idx], train_conds)]
            te = test_idx[np.isin(condition_list[test_idx], train_conds)]
            te_other = test_idx[np.isin(condition_list[test_idx], other_conds)]
            pca = PCA(n_components=decodingPCA_n_components)
            X_tr = pca.fit_transform(X[tr])
            X_te_other = pca.transform(X[te_other])
            pca_scores[within] = (X_tr, X_te_other)          # reused by CCGP2 (block 4)
            pred, pred_other = fit_predict(X_tr, (labels(shuf, tr) == pos).astype(int),
                                           [pca.transform(X[te]), X_te_other], use_gpu)
            store(within, fold_idx, acc(pred, (labels(shuf, te) == pos).astype(int)))
            store(cross, fold_idx, acc(pred_other, (labels(shuf, te_other) == other_pos).astype(int)))

        # ==========
        # Block 4: nulls that shuffle one phase only (XOR2, CCGP2)
        # ==========
        # XOR2: rows and PCA as in block 1
        for shuf, name in ((shuf_P, "XOR_Pshuf"), (shuf_WM, "XOR_WMshuf")):
            (pred,) = fit_predict(X_train_pca, np.isin(labels(shuf, train_idx), [2, 3]).astype(int),
                                  [X_test_pca], use_gpu)
            store(name, fold_idx, acc(pred, np.isin(labels(shuf, test_idx), [2, 3]).astype(int)))

        # CCGP2 (feature): rows and PCA of block 2 (reused). A classifier trained on the unshuffled phase
        # equals the true-label one, so only the shuffled phase's classifier is fitted; the other
        # direction reuses the true classifier's predictions (column 0) against the shuffled test labels.
        tr_P = train_idx[np.isin(condition_list[train_idx], [1, 2])]
        tr_WM = train_idx[np.isin(condition_list[train_idx], [3, 4])]
        te_P = test_idx[np.isin(condition_list[test_idx], [1, 2])]
        te_WM = test_idx[np.isin(condition_list[test_idx], [3, 4])]
        X_trP, X_teWM_P = pca_scores["FeatureInP"]
        X_trWM, X_teP_WM = pca_scores["FeatureInWM"]

        # P shuffled: P -> WM fitted on shuffled P labels; WM -> P = true WM classifier
        (pred,) = fit_predict(X_trP, (labels(shuf_P, tr_P) == 2).astype(int), [X_teWM_P], use_gpu)
        store("PtoWM_Pshuf", fold_idx, acc(pred, (labels(shuf_P, te_WM) == 4).astype(int)))
        (pred,) = fit_predict(X_trWM, (condition_list[tr_WM] == 4).astype(int)[:, None], [X_teP_WM], use_gpu)
        store("WMtoP_Pshuf", fold_idx, acc(pred, (labels(shuf_P, te_P) == 2).astype(int)))
        # WM shuffled: WM -> P fitted on shuffled WM labels; P -> WM = true P classifier
        (pred,) = fit_predict(X_trWM, (labels(shuf_WM, tr_WM) == 4).astype(int), [X_teP_WM], use_gpu)
        store("WMtoP_WMshuf", fold_idx, acc(pred, (labels(shuf_WM, te_P) == 2).astype(int)))
        (pred,) = fit_predict(X_trP, (condition_list[tr_P] == 2).astype(int)[:, None], [X_teWM_P], use_gpu)
        store("PtoWM_WMshuf", fold_idx, acc(pred, (labels(shuf_WM, te_WM) == 4).astype(int)))

    # =========================
    # Summaries
    # =========================
    def summary_stats(acc_list, null_mat):
        mean_acc = float(np.mean(acc_list))
        mean_null_per_perm = np.mean(null_mat, axis=1)
        p = float(np.mean(mean_null_per_perm >= mean_acc))
        mu = float(np.mean(mean_null_per_perm))
        sd = float(np.std(mean_null_per_perm))
        z = (mean_acc - mu) / sd if sd > 0 else np.nan
        return mean_acc, p, z, mean_null_per_perm

    def against(obs, null):
        """p, z of obs against a null distribution (one value per permutation)."""
        p = float(np.mean(null >= obs))
        mu, sd = float(np.mean(null)), float(np.std(null))
        return p, (obs - mu) / sd if sd > 0 else np.nan

    S = {k: summary_stats(accs[k], nulls[k]) for k in names[:11]}
    m = {k: np.mean(nulls[k], axis=1) for k in names}          # null mean over folds, per permutation

    CCGP_Feature = (S["PtoWM"][0] + S["WMtoP"][0]) / 2
    CCGP_Feature_null = (S["PtoWM"][3] + S["WMtoP"][3]) / 2
    CCGP_Feature_p, CCGP_Feature_z = against(CCGP_Feature, CCGP_Feature_null)

    CCGP_Task = (S["FtoS"][0] + S["StoF"][0]) / 2
    CCGP_Task_null = (S["FtoS"][3] + S["StoF"][3]) / 2
    CCGP_Task_p, CCGP_Task_z = against(CCGP_Task, CCGP_Task_null)

    # XOR2: XOR accuracy against the average of the two one-phase nulls (per permutation)
    XOR2_null = (m["XOR_Pshuf"] + m["XOR_WMshuf"]) / 2
    XOR2_p, XOR2_z = against(S["XOR"][0], XOR2_null)

    # CCGP2 (feature): per direction, average the two one-phase nulls; then average directions
    CCGP2_PtoWM = (m["PtoWM_Pshuf"] + m["PtoWM_WMshuf"]) / 2
    CCGP2_WMtoP = (m["WMtoP_Pshuf"] + m["WMtoP_WMshuf"]) / 2
    CCGP2_p, CCGP2_z = against(CCGP_Feature, (CCGP2_PtoWM + CCGP2_WMtoP) / 2)

    return (
        *S["Feature"][:3], *S["FeatureInP"][:3], *S["FeatureInWM"][:3],
        *S["Task"][:3], *S["TaskInF"][:3], *S["TaskInS"][:3],
        *S["XOR"][:3],
        CCGP_Feature, CCGP_Feature_p, CCGP_Feature_z,
        CCGP_Task, CCGP_Task_p, CCGP_Task_z,
        XOR2_p, XOR2_z, float(np.mean(m["XOR_Pshuf"])), float(np.mean(m["XOR_WMshuf"])),
        CCGP2_p, CCGP2_z, float(np.mean(CCGP2_PtoWM)), float(np.mean(CCGP2_WMtoP)),
        # mean of the ordinary (all-label) permutation nulls
        float(np.mean(S["Feature"][3])), float(np.mean(S["FeatureInP"][3])), float(np.mean(S["FeatureInWM"][3])),
        float(np.mean(S["Task"][3])), float(np.mean(S["TaskInF"][3])), float(np.mean(S["TaskInS"][3])),
        float(np.mean(S["XOR"][3])), float(np.mean(CCGP_Feature_null)), float(np.mean(CCGP_Task_null))
    )


# =========================
# ROI worker (spawn-safe: NO globals)
# =========================
def process_roi(args):
    (
        mask_name, X,
        condition_list, run_list,
        nRuns_total, n_reps, nFolds,
        decodingPCA_n_components, n_permutations, seed, use_gpu
    ) = args

    # Seed in the worker itself (a seed set in main() does not reach spawned workers)
    np.random.seed(seed)

    metrics = run_decoding_unit(
        X=X,
        condition_list=condition_list,
        run_list=run_list,
        nRuns_total=nRuns_total,
        n_reps=n_reps,
        nFolds=nFolds,
        decodingPCA_n_components=decodingPCA_n_components,
        n_permutations=n_permutations,
        use_gpu=use_gpu
    )

    return (mask_name,) + metrics


# =========================
# MAIN (spawn-safe)
# =========================
def main():
    # ---- keep default behavior for demo=0 (same prompts, same defaults) ----
    nSes = 4
    nRuns = 8
    nFolds = 8
    n_reps = 8
    n_proc = 8   # run with OMP_NUM_THREADS=1

    demo = int(float(input("demo? 0:No 1:Yes ")))
    use_gpu = int(input("GPU (Apple MLX)? 0:No 1:Yes [0] ") or 0)   # MLX: ~/miniconda3 base only

    # ---- DEMO special: force fixed params ----
    if demo == 1:
        subID = 2
        exclude = 0.0
        excluded_runID = []
        atlas = 2
    else:
        subID = int(input("SubID=? "))
        exclude = float(input("exclude runs? 0:No 1:Yes "))
        if exclude == 1:
            if subID == 2:
                excluded_runID = [3]
            elif subID == 5:
                excluded_runID = [12]
            else:
                excluded_runID = []
        else:
            excluded_runID = []

        atlas = int(float(input("Atlas 1:small 2:big ")))

    decodingPCA_n_components = 0.95

    np.random.seed(subID)   # demo only; ROI workers are seeded with 1000 * subID + ROI index

    # permutations: demo only -> 10, else -> 1000
    n_permutations = 10 if demo == 1 else 1000

    base_dir = Path("single_beta")
    save_dir = Path("decoding_summary")
    save_dir.mkdir(parents=True, exist_ok=True)

    # ---- load betas per session (parallel is fine) ----
    with ProcessPoolExecutor(max_workers=n_proc) as executor:
        fn = partial(load_and_process_beta, subID=subID, base_dir=base_dir, demo=demo)
        results = list(executor.map(fn, range(1, nSes + 1)))

    all_beta_FP, all_beta_SP, all_beta_FWM, all_beta_SWM = [], [], [], []
    for res in results:
        if res is None:
            continue
        bFP, bSP, bFWM, bSWM = res
        all_beta_FP.append(bFP)
        all_beta_SP.append(bSP)
        all_beta_FWM.append(bFWM)
        all_beta_SWM.append(bSWM)

    if len(all_beta_FP) == 0:
        raise RuntimeError("No beta files were loaded (all sessions missing?).")

    beta_FP_concat = np.concatenate(all_beta_FP, axis=1)
    beta_SP_concat = np.concatenate(all_beta_SP, axis=1)
    beta_FWM_concat = np.concatenate(all_beta_FWM, axis=1)
    beta_SWM_concat = np.concatenate(all_beta_SWM, axis=1)

    # ---- exclude run columns ----
    excluded_cols = []
    for run in excluded_runID:
        start = (run - 1) * n_reps
        end = run * n_reps
        excluded_cols.extend(range(start, end))

    def exclude_columns(mat, cols):
        if len(cols) == 0:
            return mat
        keep = np.setdiff1d(np.arange(mat.shape[1]), np.array(cols, dtype=int))
        return mat[:, keep]

    beta_FP_concat = exclude_columns(beta_FP_concat, excluded_cols)
    beta_SP_concat = exclude_columns(beta_SP_concat, excluded_cols)
    beta_FWM_concat = exclude_columns(beta_FWM_concat, excluded_cols)
    beta_SWM_concat = exclude_columns(beta_SWM_concat, excluded_cols)

    nBeta_cond = beta_FP_concat.shape[1]
    nRuns_total = nSes * nRuns - len(excluded_runID)

    # ---- build decoding arrays ----
    beta_array = np.concatenate(
        [beta_FP_concat.T, beta_SP_concat.T, beta_FWM_concat.T, beta_SWM_concat.T],
        axis=0
    ).astype(np.float32)

    condition_list = np.concatenate([
        np.ones(nBeta_cond, dtype=int),
        np.full(nBeta_cond, 2, dtype=int),
        np.full(nBeta_cond, 3, dtype=int),
        np.full(nBeta_cond, 4, dtype=int),
    ])

    one_cond_run_list = np.repeat(np.arange(nRuns_total), n_reps)
    run_list = np.tile(one_cond_run_list, 4)

    n_groups = len(np.unique(run_list))
    if nFolds > n_groups:
        raise ValueError(f"nFolds={nFolds} is larger than #runs={n_groups} after exclusion.")

    # =========================
    # DEMO: NO ROI LOOP, NO SAVE
    # =========================
    if demo == 1:
        X = beta_array.astype(np.float32)  # as requested (no ROI masking)

        metrics = run_decoding_unit(
            X=X,
            condition_list=condition_list,
            run_list=run_list,
            nRuns_total=nRuns_total,
            n_reps=n_reps,
            nFolds=nFolds,
            decodingPCA_n_components=decodingPCA_n_components,
            n_permutations=n_permutations,
            use_gpu=use_gpu
        )

        # indices in return tuple
        Feature_Acc = metrics[0]
        XOR_Acc = metrics[18]
        CCGP_Feature_Acc = metrics[21]

        eps = 1e-12
        tradeoff = float(np.log((XOR_Acc + eps) / (CCGP_Feature_Acc + eps)))

        print("\n=== DEMO RESULTS ===")
        print("subject:", subID) 
        print(f"Feature_Decoding_Accuracy          = {Feature_Acc:.6f}")
        print(f"XOR_Decoding_Accuracy              = {XOR_Acc:.6f}")
        print(f"CCGP_Feature_Decoding_Accuracy     = {CCGP_Feature_Acc:.6f}")
        print(f"Tradeoff index log(XOR/CCGP_Feat)  = {tradeoff:.6f}")
        print("====================\n")
        return

    # =========================
    # NON-DEMO: ROI LOOP (parallel), behavior unchanged
    # =========================
    left_labels_array, _, _ = nib.freesurfer.read_annot("atlas_label/lh.HCP-MMP1.annot")
    right_labels_array, _, names = nib.freesurfer.read_annot("atlas_label/rh.HCP-MMP1.annot")
    left_labels_array = np.where(left_labels_array == 0, np.nan, left_labels_array)
    right_labels_array = np.where(right_labels_array == 0, np.nan, right_labels_array)

    if atlas == 1:
        names = [n.decode("utf-8").removeprefix("R_").removesuffix("_ROI") for n in names][1:]
        mask = list(range(1, 181))
        roi_items = list(zip(names, mask))
        out_tag = "smallROI"
    elif atlas == 2:
        with open("Glasser_mask_new.json", "r") as f:
            mask = json.load(f)
        roi_items = list(mask.items())
        out_tag = "bigROI"
    else:
        raise ValueError("atlas must be 1 (small) or 2 (big)")

    # Each task carries only its ROI's columns (betas are stacked [R, L]), not the whole beta array
    args_list = []
    for i, (name, roi_id) in enumerate(roi_items):
        roi_indice = np.concatenate([np.isin(right_labels_array, roi_id), np.isin(left_labels_array, roi_id)])
        args_list.append((
            name, beta_array[:, roi_indice].astype(np.float32),
            condition_list, run_list,
            nRuns_total, n_reps, nFolds,
            decodingPCA_n_components, n_permutations,
            1000 * subID + i, use_gpu
        ))

    if use_gpu == 1:   # one GPU: ROIs one by one in this process
        results = [process_roi(a) for a in args_list]
    else:
        with ProcessPoolExecutor(max_workers=n_proc) as executor:
            results = list(executor.map(process_roi, args_list))

    df_results = pd.DataFrame(results, columns=[
        "ROI",
        "Feature_Decoding_Accuracy", "Feature_Decoding_pval", "Feature_Decoding_zval",
        "Feature_Decoding_Accuracy(P)", "Feature_Decoding_pval(P)", "Feature_Decoding_zval(P)",
        "Feature_Decoding_Accuracy(WM)", "Feature_Decoding_pval(WM)", "Feature_Decoding_zval(WM)",
        "Task_Decoding_Accuracy", "Task_Decoding_pval", "Task_Decoding_zval",
        "Task_Decoding_Accuracy(F)", "Task_Decoding_pval(F)", "Task_Decoding_zval(F)",
        "Task_Decoding_Accuracy(S)", "Task_Decoding_pval(S)", "Task_Decoding_zval(S)",
        "XOR_Decoding_Accuracy", "XOR_Decoding_pval", "XOR_Decoding_zval",
        "CCGP_Feature_Decoding_Accuracy", "CCGP_Feature_Decoding_pval", "CCGP_Feature_Decoding_zval",
        "CCGP_Task_Decoding_Accuracy", "CCGP_Task_Decoding_pval", "CCGP_Task_Decoding_zval",
        "XOR2_Decoding_pval", "XOR2_Decoding_zval", "XOR2_nullmeanPshuffle", "XOR2_nullmeanWMshuffle",
        "CCGP2_Feature_Decoding_pval", "CCGP2_Feature_Decoding_zval", "CCGP2_nullmeanPtoWM", "CCGP2_nullmeanWMtoP",
        "Feature_Decoding_nullmean", "Feature_Decoding_nullmean(P)", "Feature_Decoding_nullmean(WM)",
        "Task_Decoding_nullmean", "Task_Decoding_nullmean(F)", "Task_Decoding_nullmean(S)",
        "XOR_Decoding_nullmean", "CCGP_Feature_Decoding_nullmean", "CCGP_Task_Decoding_nullmean"
    ])

    # runs excluded (sub2 / sub5 with exclude=1): "_exclude" suffix, as read by tradeoff_figure.subject_csv_path
    out_csv = save_dir / f"summary_{out_tag}_{subID}{'_exclude' if excluded_runID else ''}.csv"
    df_results.to_csv(out_csv, index=False)
    print("Saved:", out_csv)


if __name__ == "__main__":
    main()
