"""
Subcategory decoding with GLMsingle betas (10 one-second samples per phase, averaged as in
condition_decoding.py), per ROI.
Identical to subcategory_decoding_LSA.py except for the input betas and the output folder.

For each content (scene; face optional) and binary axis (scene: naturalness, openness, 6 pairs of
subcategories; face: race, sex, 6 pairs), on the trials cued to that content:
- P / WM: decoding of the axis in perception / maintenance
- CCGP: train in one phase, test in the other (P -> WM and WM -> P averaged)
- XOR: {P class 0, WM class 1} vs {P class 1, WM class 0}
- Standardize within run (mean and SD over the run's P and WM trials and the ROI's vertices)
- GroupKFold by run, PCA (95 %) fitted on the training set, L2 logistic regression (liblinear, C = 1)
- Permutation nulls within run in one phase only; XOR2 / CCGP2 nulls = mean of the P-shuffled
  and the WM-shuffled nulls
- Seeds fixed per ROI and content
Output: decoding_summary_subcategory/summary_subcategory_{smallROI|bigROI}_{subID}[_exclude].csv,
one row per ROI, content and axis, plus axis = "pairmean" per ROI and content: the 6 pairwise
accuracies averaged, against their nulls averaged over the pairs permutation by permutation.
Run from analysis/main. use_gpu = 1 needs Apple MLX (not in environment.yml).
"""
import json
import warnings
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import nibabel as nib
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

# =========================
# Parameters
# =========================
nSes = 4
nFolds = 8
n_components = 0.95
n_permutations = 1000
n_processors = 8                        # ROIs in parallel (CPU); use_gpu = 1 runs ROIs one by one
excluded_runID = {2: [3], 5: [12]}      # runs (1-32) dropped with "exclude runs" = 1
cv = GroupKFold(n_splits=nFolds)

# =========================
# Paths
# =========================
base_dir = Path("single_beta")  # GLMsingle betas, as in condition_decoding.py
save_dir = Path("decoding_summary_subcategory")


# =========================
# Load betas
# =========================
def load_beta(subID, content):
    """GLMsingle betas of one observer for one content ("Face" or "Scene"), averaged over the
    10 one-second samples of each phase, as in condition_decoding.py.

    Returns perception and maintenance betas, each (trials, vertices [R, L]), float32,
    trials in chronological order (row i is the same trial in both).
    """
    i_P, i_WM = (0, 2) if content == "Face" else (1, 3)   # arr_0..3 = FP, SP, FWM, SWM
    P, WM = [], []
    for ses in range(1, nSes + 1):
        d = np.load(base_dir / f"beta_condition_specific_sub{subID}_ses{ses}.npz")
        P.append(d[f"arr_{i_P}"].reshape(d[f"arr_{i_P}"].shape[0], -1, 10).mean(axis=2))
        WM.append(d[f"arr_{i_WM}"].reshape(d[f"arr_{i_WM}"].shape[0], -1, 10).mean(axis=2))
    return np.concatenate(P, axis=1).T, np.concatenate(WM, axis=1).T


# =========================
# Load subcategory labels
# =========================
def load_labels(subID, content):
    """Subcategory (1-4) of the cued image and run (0-31) of each trial cued to one content,
    in the trial order of load_beta."""
    df = pd.read_csv(f"../../experiment/rawdata/sub{subID}/rawdata_PRMdecoding_exp1_{subID}.csv")
    run = np.arange(len(df)) // 16  # the csv has no run column; trials are in order, 16 per run

    # The cue order must match the order of the perception events used in the GLM
    for r in np.unique(run):
        ev = pd.read_csv(f"../GLM/event/event_sub{subID}_run{r + 1}.csv").sort_values("onset")
        ev_P = ev[ev["trial_type"].isin(["PFace", "PScene"])]  # one perception event per trial
        cue = np.where(ev_P["trial_type"] == "PFace", 1, 2)    # 1 = face, 2 = scene, as in Cue
        if not np.array_equal(cue, df["Cue"].to_numpy()[run == r]):
            raise ValueError(f"cue order mismatch: sub{subID} run{r + 1}")

    cue_code = 1 if content == "Face" else 2
    cued = (df["Cue"] == cue_code).to_numpy()  # trials cued to this content
    return df[f"{content}Category"].to_numpy()[cued], run[cued]


# =========================
# Binary axes
# =========================
def make_axes(subcategory, content):
    """Binary axes of one content: {name: (y, use)}.

    subcategory: subcategory (1-4) of each trial, from load_labels.
    y: class (0 or 1) of each trial; use: trials that enter the axis (all trials for the first
    two axes, the trials of the two subcategories for a pair).
    """
    names = ("race", "sex") if content == "Face" else ("naturalness", "openness")
    every = np.ones(len(subcategory), dtype=bool)
    axes = {
        names[0]: (np.where(subcategory < 3, 0, 1), every),        # subcategories 1, 2 vs 3, 4
        names[1]: (np.where(subcategory % 2 == 1, 0, 1), every),   # subcategories 1, 3 vs 2, 4
    }
    for a, b in [(1, 2), (1, 3), (1, 4), (2, 3), (2, 4), (3, 4)]:
        axes[f"pair{a}{b}"] = (np.where(subcategory == b, 1, 0), (subcategory == a) | (subcategory == b))
    return axes


# =========================
# Atlas / ROI mask
# =========================
def load_rois(atlas):
    """ROIs and the HCP-MMP1 label of every vertex.

    atlas = 1: 180 parcels; atlas = 2: 22 regions (Glasser_mask_new.json).
    Returns rois, [(name, parcel labels)], and labels, (vertices [R, L],) as the betas.
    """
    lh, _, _ = nib.freesurfer.read_annot("atlas_label/lh.HCP-MMP1.annot")
    rh, _, names = nib.freesurfer.read_annot("atlas_label/rh.HCP-MMP1.annot")
    labels = np.concatenate([rh, lh])  # LSA betas are stacked [R, L]
    if atlas == 1:
        names = [n.decode("utf-8").removeprefix("R_").removesuffix("_ROI") for n in names][1:]
        rois = [(name, [i + 1]) for i, name in enumerate(names)]
    else:
        with open("Glasser_mask_new.json") as f:
            rois = list(json.load(f).items())
    return rois, labels


# =========================
# Decoding tools
# =========================
def permute_within_run(y, run, n_permutations, rng):
    """(n_permutations, trials) labels, permuted within each run.

    y, run: (trials,), class and run of the trials of one axis (the same trials in both phases).
    """
    out = np.empty((n_permutations, len(y)), dtype=y.dtype)
    for perm in range(n_permutations):
        for r in np.unique(run):
            idx = run == r
            out[perm, idx] = rng.permutation(y[idx])
    return out

def standardize_within_run(P, WM, run):
    """Standardize each run by the mean and SD over all its trials (both phases) and ROI vertices.

    P, WM: (trials, ROI vertices), the same trials in both; run: (trials,).
    """
    P, WM = P.copy(), WM.copy()
    for r in np.unique(run):
        idx = run == r
        block = np.concatenate([P[idx], WM[idx]])  # both phases together
        mean, sd = block.mean(), block.std()
        P[idx] = (P[idx] - mean) / sd
        WM[idx] = (WM[idx] - mean) / sd
    return P, WM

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
    preds =[np.empty((len(X), Y_train.shape[1]), dtype=int) for X in X_tests]
    for c in range(Y_train.shape[1]):
        clf = LogisticRegression(solver="liblinear").fit(X_train, Y_train[:, c])
        for pred, X in zip(preds, X_tests):
            pred[:, c] = clf.predict(X)
    return preds

def decode_axis(P, WM, y, run, n_permutations, rng, use_gpu=0):
    """P, WM, CCGP and XOR decoding of one binary axis, with permutation nulls.

    P, WM: (trials, ROI vertices), standardized, the same trials in both; y: (trials,), classes 0/1;
    run: (trials,). Cross-validation: GroupKFold by run, PCA (n_components) fitted on the training set.
    Nulls permute the labels within run in one phase only (P-shuffled or WM-shuffled).
    use_gpu: passed to fit_predict.
    """
    # Column c of Y_P and Y_WM is one label set for the two phases:
    # 0 = true; 1..N = P shuffled, WM true; N+1..2N = P true, WM shuffled
    N = n_permutations
    y_col = y.reshape(-1, 1)               # column vector (trials, 1)
    y_rep = np.tile(y_col, (1, N))         # (trials, N), true labels repeated
    Y_P = np.hstack([y_col, permute_within_run(y, run, N, rng).T, y_rep])   # labels of the P trials
    Y_WM = np.hstack([y_col, y_rep, permute_within_run(y, run, N, rng).T])  # labels of the WM trials
    P_cols, WM_cols = np.r_[0:N + 1], np.r_[0, N + 1:2 * N + 1]  # columns whose training labels differ

    correct = {k: np.zeros(2 * N + 1) for k in ("P", "WM", "PtoWM", "WMtoP", "XOR")}
    n_test = 0
    # Folds depend only on run; P and WM share rows, so the same train/test rows serve both phases
    for train, test in cv.split(P, y, groups=run):
        # Train on P, test on P (P decoding) and on WM (CCGP, P -> WM)
        pca = PCA(n_components=n_components).fit(P[train])
        pred_P, pred_PtoWM = fit_predict(pca.transform(P[train]), Y_P[train][:, P_cols],
                                         [pca.transform(P[test]), pca.transform(WM[test])], use_gpu)
        # The P classifier sees only P labels; in columns N+1..2N only WM is shuffled,
        # so these columns equal column 0: copy its prediction instead of refitting
        # ([:, :1] keeps column 0 2-D for hstack)
        pred_P = np.hstack([pred_P, np.repeat(pred_P[:, :1], N, axis=1)])
        pred_PtoWM = np.hstack([pred_PtoWM, np.repeat(pred_PtoWM[:, :1], N, axis=1)])

        # Train on WM, test on WM (WM decoding) and on P (CCGP, WM -> P)
        pca = PCA(n_components=n_components).fit(WM[train])
        pred_WM, pred_WMtoP = fit_predict(pca.transform(WM[train]), Y_WM[train][:, WM_cols],
                                          [pca.transform(WM[test]), pca.transform(P[test])], use_gpu)
        # The WM classifier sees only WM labels; in columns 1..N only P is shuffled,
        # so these columns equal column 0: copy its prediction instead of refitting
        pred_WM = np.hstack([pred_WM[:, :1], np.repeat(pred_WM[:, :1], N, axis=1), pred_WM[:, 1:]])
        pred_WMtoP = np.hstack([pred_WMtoP[:, :1], np.repeat(pred_WMtoP[:, :1], N, axis=1), pred_WMtoP[:, 1:]])

        # XOR: {P class 0, WM class 1} vs {P class 1, WM class 0}, both phases in train and test
        X_train = np.vstack([P[train], WM[train]])
        Y_XOR_train = np.vstack([Y_P[train], 1 - Y_WM[train]])
        Y_XOR_test = np.vstack([Y_P[test], 1 - Y_WM[test]])
        pca = PCA(n_components=n_components).fit(X_train)
        (pred_XOR,) = fit_predict(pca.transform(X_train), Y_XOR_train,
                                  [pca.transform(np.vstack([P[test], WM[test]]))], use_gpu)

        correct["P"] += (pred_P == Y_P[test]).sum(0)
        correct["PtoWM"] += (pred_PtoWM == Y_WM[test]).sum(0)
        correct["WM"] += (pred_WM == Y_WM[test]).sum(0)
        correct["WMtoP"] += (pred_WMtoP == Y_P[test]).sum(0)
        correct["XOR"] += (pred_XOR == Y_XOR_test).sum(0)
        n_test += len(test)

    acc = {k: v / (2 * n_test if k == "XOR" else n_test) for k, v in correct.items()}
    ccgp = (acc["PtoWM"] + acc["WMtoP"]) / 2
    observed = {"P": acc["P"][0], "WM": acc["WM"][0], "CCGP": ccgp[0], "XOR": acc["XOR"][0]}
    nulls = {  # name: (observed accuracy, null distribution)
        "P": (observed["P"], acc["P"][1:N + 1]),     # P shuffled (columns N+1..2N equal the observed P accuracy)
        "WM": (observed["WM"], acc["WM"][N + 1:]),   # WM shuffled (columns 1..N equal the observed WM accuracy)
        "CCGP2": (observed["CCGP"], (ccgp[1:N + 1] + ccgp[N + 1:]) / 2),          # mean of the two one-phase nulls
        "XOR2": (observed["XOR"], (acc["XOR"][1:N + 1] + acc["XOR"][N + 1:]) / 2),
    }
    return summarize(observed, nulls), (observed, nulls)   # raw values for the mean over the 6 pairs


def summarize(observed, nulls):
    """observed: {P, WM, CCGP, XOR}; nulls: {name: (observed accuracy, null per permutation)}."""
    out = dict(observed)
    for k, (obs, null) in nulls.items():
        out[f"{k}_nullmean"] = null.mean()
        out[f"{k}_p"] = np.mean(null >= obs)
        out[f"{k}_z"] = (obs - null.mean()) / null.std() if null.std() > 0 else np.nan
    return out


# =========================
# ROI worker (spawn-safe: everything passed via args)
# =========================
CONTENT_CODE = {"Scene": 0, "Face": 1}  # part of the seed, so scene results do not depend on include_face

def decode_roi(args):
    """All axes of one ROI. data: {content: (P, WM, subcategory, run)}, P and WM restricted to the ROI."""
    roi_index, roi_name, data, subID, use_gpu = args
    rows = []
    for content, (P, WM, subcategory, run) in data.items():
        rng = np.random.default_rng([subID, roi_index, CONTENT_CODE[content]])
        P, WM = standardize_within_run(P, WM, run)
        pairs = []   # (observed, nulls) of the 6 pairwise axes
        for axis, (y, use) in make_axes(subcategory, content).items():
            res, raw = decode_axis(P[use], WM[use], y[use], run[use], n_permutations, rng, use_gpu)
            rows.append(dict(ROI=roi_name, content=content, axis=axis, **res))
            if axis.startswith("pair"):
                pairs.append(raw)
        # Mean of the 6 pairwise decodings: observed accuracies averaged over pairs, and each null
        # averaged over pairs permutation by permutation
        observed = {k: np.mean([o[k] for o, _ in pairs]) for k in ("P", "WM", "CCGP", "XOR")}
        nulls = {k2: (observed[k], np.mean([n[k2][1] for _, n in pairs], axis=0))
                 for k, k2 in (("P", "P"), ("WM", "WM"), ("CCGP", "CCGP2"), ("XOR", "XOR2"))}
        rows.append(dict(ROI=roi_name, content=content, axis="pairmean", **summarize(observed, nulls)))
    print(f"done: {roi_name}", flush=True)
    return rows


# =========================
# MAIN (spawn-safe)
# =========================
def main():
    subID = int(input("SubID=? "))
    exclude = int(input("exclude runs? 0:No 1:Yes "))
    atlas = int(input("Atlas 1:small 2:big "))
    include_face = int(input("include face? 0:No 1:Yes [1] ") or 1)
    use_gpu = int(input("GPU (Apple MLX)? 0:No 1:Yes [0] ") or 0)

    drop = [r - 1 for r in excluded_runID.get(subID, [])] if exclude == 1 else []  # runs 0-31
    contents = ["Scene", "Face"] if include_face == 1 else ["Scene"]
    rois, labels = load_rois(atlas)

    data = {}
    for content in contents:
        subcategory, run = load_labels(subID, content)
        P, WM = load_beta(subID, content)
        if len(P) != len(subcategory):
            raise ValueError(f"{content}: {len(P)} betas but {len(subcategory)} trials")
        keep = ~np.isin(run, drop)
        data[content] = (P[keep], WM[keep], subcategory[keep], run[keep])

    args_list = []
    for i, (name, ids) in enumerate(rois):
        v = np.isin(labels, ids)  # vertices of the ROI
        args_list.append((i, name, {c: (P[:, v], WM[:, v], s, r) for c, (P, WM, s, r) in data.items()},
                          subID, use_gpu))

    if use_gpu == 1:  # one GPU: ROIs one by one
        results = [decode_roi(a) for a in args_list]
    else:             # run with OMP_NUM_THREADS=1
        with ProcessPoolExecutor(max_workers=n_processors) as executor:
            results = list(executor.map(decode_roi, args_list))

    rows = [row for roi_rows in results for row in roi_rows]  # flatten: one row per ROI x content x axis
    df = pd.DataFrame(rows)
    save_dir.mkdir(parents=True, exist_ok=True)
    tag = "smallROI" if atlas == 1 else "bigROI"
    suffix = "_exclude" if drop else ""
    out_csv = save_dir / f"summary_subcategory_{tag}_{subID}{suffix}.csv"
    df.to_csv(out_csv, index=False)
    print("Saved:", out_csv)


if __name__ == "__main__":
    main()
