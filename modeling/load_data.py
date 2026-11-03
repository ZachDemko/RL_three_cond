"""
load_data.py -- read RL_three_cond results files (.mat, v7.3) into a tidy
pandas DataFrame for modeling.

Why this exists: runTask.m saves MATLAB *tables* with save(..., '-v7.3').
Tables are MATLAB objects, and neither scipy.io nor h5py decode them
directly. The underlying columns are still plain arrays inside the HDF5
file, though, together with a cell array of variable names. This reader
pairs each table's data cell with its variable-name cell and then
identifies which block it is from its contents (trialType, showContextBand,
whether responses were recorded).

If MATLAB is handy, the more robust long-term fix is to also save a CSV
at the end of runTask.m, e.g.:
    writetable(allTrials, strrep(outFile, '.mat', '.csv'));

Output columns (one row per trial, in the order the participant saw them):
    subject, block, phase ('train'/'test'), trial (0-based across session),
    stim_left, stim_right, choice (chosen stim ID, NaN if no response),
    outcome (gain: 1/0, loss: 0/-1, NaN in test or no response),
    context (+1 gain, -1 loss, 0 test; the trialType label as saved),
    nonresponse (0/1), rt,
    true_context (+1/-1 from which single-context block the pair appeared in),
    label_mismatch (1 if trialType disagrees with true_context -- see the
        runTask.m mixed-block bug in README),
    outcome_shown (the feedback actually displayed; equals outcome unless
        label_mismatch, in which case the "nothing" icon = 0 was shown)

The model uses outcome_shown and true_context.
"""
import re
import numpy as np
import pandas as pd
import h5py

BLOCK_ORDER = ["gain", "loss", "mixed_withBands", "mixed_noBands", "test"]


def _as_str(f, ref):
    obj = f[ref]
    if isinstance(obj, h5py.Dataset) and obj.attrs.get("MATLAB_class", b"") == b"char":
        return "".join(chr(c) for c in obj[()].ravel())
    return None


def _decode_tables(path):
    """Return list of dicts {varname: np.ndarray (nrows x ncols)} for every
    MATLAB table found in the file."""
    with h5py.File(path, "r") as f:
        refs = f["#refs#"]
        name_cells, data_cells = [], []
        for key in refs:
            ds = refs[key]
            if not (isinstance(ds, h5py.Dataset) and ds.dtype == h5py.ref_dtype):
                continue
            items = ds[()].ravel()
            if len(items) < 5:
                continue
            strs = [_as_str(f, r) for r in items]
            if all(s is not None for s in strs):
                name_cells.append(strs)
                continue
            arrs = []
            ok = True
            for r in items:
                o = f[r]
                if not isinstance(o, h5py.Dataset) or o.dtype == h5py.ref_dtype:
                    ok = False
                    break
                a = np.asarray(o[()], dtype=float).T  # HDF5 stores MATLAB arrays transposed
                arrs.append(a)
            if ok and len({a.shape[0] for a in arrs}) == 1:
                data_cells.append(arrs)

        tables = []
        for arrs in data_cells:
            # variable-name cells of matching length (all tables of one kind
            # share identical variable names, so any match is fine)
            matches = [n for n in name_cells if len(n) == len(arrs)]
            if not matches:
                continue
            names = matches[0]
            tables.append({n: a for n, a in zip(names, arrs)})
        return tables


def _classify(tbl):
    n = tbl["stimPairs"].shape[0]
    if "respKey" not in tbl or np.all(np.isnan(tbl["respKey"])) and "nonResponse" not in tbl:
        return None  # pre-generated trial lists (params.trainTrials/testTrials)
    if "nonResponse" not in tbl:
        return None
    is_train = np.nanmean(tbl["isTrain"]) if "isTrain" in tbl else np.nan
    if is_train == 0:
        return "test"
    tt = np.unique(tbl["trialType"][~np.isnan(tbl["trialType"])])
    if "showContextBand" in tbl:
        return "mixed_withBands" if np.nanmean(tbl["showContextBand"]) == 1 else "mixed_noBands"
    if len(tt) == 1 and tt[0] == 1:
        return "gain"
    if len(tt) == 1 and tt[0] == -1:
        return "loss"
    return None


def load_session(path, subject=None):
    """Load one results .mat file -> tidy DataFrame (see module docstring)."""
    if subject is None:
        m = re.search(r"RL_results_(.+?)_\d{8}_\d{6}\.mat$", str(path))
        subject = m.group(1) if m else str(path)
    tables = _decode_tables(path)
    blocks = {}
    for tbl in tables:
        kind = _classify(tbl)
        if kind is None:
            continue
        if kind in blocks:
            # runTask.m stores the completed test table twice (results.test
            # and results.params.testTrials); accept exact duplicates only.
            prev = blocks[kind]
            same = prev.keys() == tbl.keys() and all(
                np.array_equal(prev[k], tbl[k], equal_nan=True) for k in tbl)
            if not same:
                raise ValueError(f"{path}: found two different tables classified as '{kind}'")
            continue
        blocks[kind] = tbl
    missing = [b for b in BLOCK_ORDER if b not in blocks]
    if missing:
        raise ValueError(f"{path}: could not find blocks {missing}")

    rows = []
    for b in BLOCK_ORDER:
        t = blocks[b]
        n = t["stimPairs"].shape[0]
        test = b == "test"
        nonresp = t["nonResponse"].ravel() if "nonResponse" in t else np.zeros(n)
        for i in range(n):
            nr = int(nonresp[i] == 1)
            choice = t["chosenStimID"].ravel()[i]
            rows.append(dict(
                subject=subject, block=b, phase="test" if test else "train",
                stim_left=int(t["stimPairs"][i, 0]), stim_right=int(t["stimPairs"][i, 1]),
                choice=np.nan if (nr or np.isnan(choice)) else int(choice),
                outcome=np.nan if (test or nr) else t["chosenOutcome"].ravel()[i],
                context=0 if test else int(t["trialType"].ravel()[i]),
                nonresponse=nr, rt=t["RT"].ravel()[i]))
    df = pd.DataFrame(rows)
    df.insert(1, "trial", np.arange(len(df)))

    # --- true context of each stimulus, from the single-context blocks ---
    gain_stims = set(df.loc[df.block == "gain", ["stim_left", "stim_right"]].values.ravel())
    loss_stims = set(df.loc[df.block == "loss", ["stim_left", "stim_right"]].values.ravel())
    if gain_stims & loss_stims:
        raise ValueError(f"{path}: a stimulus appears in both gain and loss blocks")
    is_train = df.phase == "train"
    df["true_context"] = 0
    df.loc[is_train, "true_context"] = np.where(df.loc[is_train, "stim_left"].isin(gain_stims), 1, -1)

    # --- feedback the participant actually saw ---
    # showTrial.m picks the icon from trialType: GAIN -> reward icon iff
    # outcome == 1, LOSS -> loss icon iff outcome == -1, otherwise "nothing".
    # When trialType does not match the pair (runTask.m mixed-block bug),
    # the participant therefore always saw "nothing" (= 0).
    df["label_mismatch"] = (is_train & (df.context != df.true_context)).astype(int)
    df["outcome_shown"] = df.outcome
    df.loc[df.label_mismatch == 1, "outcome_shown"] = np.where(
        df.loc[df.label_mismatch == 1, "outcome"].isna(), np.nan, 0.0)
    return df
