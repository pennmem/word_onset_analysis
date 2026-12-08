"""plot_boxplots.py -- high-gamma Δ word per region (table only; Fig. 2A is drawn by plot_timing).

Per electrode: Cohen's d of the usable events' power responses (plot_variance_structure.power_response; events as
there), sessions averaged; electrodes averaged per subject and region; one-sample t vs 0 across subjects, BH-FDR over
regions (fc.roi_stats).
-> results/burke_roi_power/roi_power_word_on_high_gamma_{per_subject,stats}.csv

    python plot_boxplots.py [--simulation-tag TAG]
"""
from __future__ import annotations

from os.path import join

import numpy as np
import pandas as pd

import fc_comparison_functions as fc
from plot_variance_structure import power_response, usable_sessions


def main() -> None:
    args, save_root = fc.plot_args(__doc__, "figures")
    lobe_of = fc.load_burke_maps()
    rows = []
    for pkls, usable in usable_sessions(save_root):
        p = pkls["high_gamma"]
        d = np.nanmean(np.where(usable, power_response(p), np.nan), 0)
        rows += [(str(p["sid"][0]), str(label), roi, d_el)
                 for label, roi, d_el in zip(p["labels"], fc.roi_of_reg_full(p["reg_full"], lobe_of), d)
                 if roi is not None and np.isfinite(d_el)]
    el = pd.DataFrame(rows, columns=["sub", "label", "roi", "cohens_d"]).groupby(["sub", "label", "roi"], as_index=False).mean()
    per_subject = el.groupby(["sub", "roi"], as_index=False).agg(n_elec=("label", "size"), cohens_d=("cohens_d", "mean"))
    stem = fc.table_path(join(args.out_dir, "burke_roi_power", "roi_power_word_on_high_gamma"))
    per_subject.to_csv(f"{stem}_per_subject.csv", index=False)
    fc.roi_stats(per_subject, "cohens_d").to_csv(f"{stem}_stats.csv", index=False)
    print(f"[saved] {stem}_per_subject.csv / _stats.csv")


if __name__ == "__main__":
    main()
