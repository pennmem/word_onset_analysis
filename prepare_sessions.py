"""
prepare_sessions.py

  Stage 0: build sess_list_df_initial.csv from what OpenNeuro lists for the
    cohort experiments (data_check.COHORT_EXPERIMENTS)

  Stage 1: for every session in the initial list,
    run data_check.check_data and write data_check/<sid>_data_check.json,
    plus electrode_information/pairs/*. Then aggregate to
    sess_list_df_data_check.json

  Stage 2: for every session passing data check, run
    load_events.get_events to write the word_on event JSONs, then form sess_list_df

Each session's BIDS files are downloaded from OpenNeuro on first use and cached
(cml_data). You are asked once per run before anything is downloaded; set
CML_AUTO_APPROVE=1 for unattended runs.

Stage 0 runs only when sess_list_df_initial.csv is missing (delete it to
rebuild). Simulations reuse these real sessions, events and pairs.

Usage:
    python prepare_sessions.py --subjects R1111M R1065J --workers 3
    python prepare_sessions.py --setup-only            # stage 0 only
"""
# pyright: reportUnknownMemberType=warning, reportUnknownArgumentType=warning, reportUnknownVariableType=warning
from __future__ import annotations

from typing import Any, Sequence

import argparse
import os
from os.path import join

import pandas as pd

import helper
import data_check
import fc_comparison_functions as fc
from project_paths import SCRATCH_DIR

BEH = "word_on"
KEY_COLS = ["sub", "exp", "sess"]


def setup_dirs(root_dir: str) -> None:
    os.makedirs(join(root_dir, BEH, "events"), exist_ok=True)
    os.makedirs(join(root_dir, "data_check"), exist_ok=True)
    os.makedirs(join(root_dir, "electrode_information", "pairs"), exist_ok=True)


def stage_setup(root_dir: str) -> None:
    setup_dirs(root_dir)
    initial_csv = join(root_dir, "sess_list_df_initial.csv")
    if not os.path.exists(initial_csv):
        print(f"[setup] building {initial_csv}")
        data_check.build_sess_list_df_initial(root_dir)


def run_check_data_worker(dfrow: pd.Series, root_dir: str) -> str:
    """Compute and save data_check JSON for one session."""
    from misc import ftag
    helper.root_dir = root_dir
    check_result = data_check.check_data(dfrow, root_dir)
    check_result.to_json(join(root_dir, "data_check", f"{ftag(dfrow)}_data_check.json"))
    return ftag(dfrow)


def run_get_events_worker(dfrow: pd.Series, root_dir: str) -> str:
    """Compute and save the word_on event JSONs for one session."""
    import load_events
    from misc import ftag
    load_events.root_dir = root_dir
    load_events.get_events(dfrow)
    return ftag(dfrow)


def stage_build_data_check_df(root_dir: str) -> pd.DataFrame:
    print("[aggregate] building sess_list_df_data_check.json")
    df = data_check.build_sess_list_df_data_check(root_dir)
    n_pass = len(df.query("include == True"))
    print(f"[aggregate] {n_pass}/{len(df)} sessions passed data check")
    return df


def stage_build_final_df(root_dir: str, data_check_df: pd.DataFrame) -> pd.DataFrame:
    """sess_list_df.json: data-check passes (data_check applies config/excluded_sessions.csv) that have a
    word_on events file (load_events.get_events writes none for a session whose events fail)."""
    import load_events
    load_events.root_dir = root_dir
    df = data_check_df.set_index(KEY_COLS, drop=False)
    df[f"{BEH}_events"] = df.apply(lambda r: load_events.check_events(r, BEH), axis=1)
    df.loc[~df[f"{BEH}_events"], "include"] = False
    df = df.reset_index(drop=True)
    out_path = join(root_dir, "sess_list_df.json")
    df.to_json(out_path)
    print(f"[final] {int(df['include'].sum())}/{len(df)} sessions included -> {out_path}")
    return df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--subjects", nargs="+", default=None, help="only these subjects")
    parser.add_argument("--workers", type=int, default=1,
                        help="sessions processed at once in separate processes")
    parser.add_argument("--setup-only", action="store_true",
                        help="only build the session listing (stage 0)")
    return parser.parse_args()


def select_sessions(df: pd.DataFrame, args: argparse.Namespace) -> list[pd.Series]:
    """Rows of `df` as dfrows, restricted to --subjects."""
    if args.subjects:
        df = df[df["sub"].isin(args.subjects)]
    return [row[KEY_COLS] for _, row in df.iterrows()]


def run_stage(name: str, sess_list: Sequence[pd.Series], worker: Any,
              root_dir: str, workers: int, eeg: bool) -> None:
    n_subj = len({row["sub"] for row in sess_list})
    print(f"[{name}] {len(sess_list)} sessions ({n_subj} subjects)")
    if workers > 1:
        helper.prefetch_bids(sess_list, eeg=eeg)
    fc.run_sessions(worker, sess_list, name, workers=workers, quiet=True, root_dir=root_dir)


def main() -> None:
    args = parse_args()
    root_dir = str(SCRATCH_DIR)
    helper.root_dir = root_dir
    print(f"[setup] root_dir = {root_dir}")
    stage_setup(root_dir)
    if args.setup_only:
        return

    sess_list = select_sessions(pd.read_csv(join(root_dir, "sess_list_df_initial.csv")), args)
    run_stage("check_data", sess_list, run_check_data_worker, root_dir, args.workers, eeg=True)
    data_check_df = stage_build_data_check_df(root_dir).query("include == True").copy()
    run_stage("get_events", select_sessions(data_check_df, args), run_get_events_worker, root_dir, args.workers, eeg=False)
    stage_build_final_df(root_dir, data_check_df)


if __name__ == "__main__":
    main()
