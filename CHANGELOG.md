# Changelog

Project-level change log for `phase_visualization`. Newest entries first.

Entries before 2026-08-17 predate git and are not reconstructable; anything
earlier than the last entry below is undocumented.

---

## 2026-11-09 — previous-word model (Fig. 5B) on the variance model's terms

- `mixed_models.R blank`: `y ~ prev_resp + prev2_resp + blank_len + prev_resp:blank_len` + the variance model's 13 random intercepts (shared helper `add_terms` / `rand`). Dropped: the blank bins per design, the blank after the word, the old 5 random terms. `prev2_resp` (word two back) separates drift from carry-over; no electrode-in-list term (biases a lagged slope, Nickell 1981). Lags now computed before the blank-range cut. Serial positions 2-3 drop out (no word two back).
- `plot_variance_structure.py` section 5 reads the new term names. Occipital pilot (40 subjects, seed 0): 6.5 min for both bands; full run (all subjects, up to 5 electrodes per subject x ROI) started.
- Full run done (12 fits, 31-133 min each, ~4 h wall; 254-339 subjects, 346k-646k word events; all but occipital alpha singular). Previous word's response: high gamma 0.020-0.055, alpha 0.008-0.029 d per SD (all q < .05); two words back 46-80% of that (drift + carry-over); previous word x blank length |b| <= 0.003, mixed sign (q < .05 only temporal alpha, limbic and hippocampus high gamma). `blank_interval.png` -> proposal Fig. 5B (Prelim), Aim 3 text added.
- 2026-11-10: proposal Fig. 6 drops the session test-retest panel (and the Aim 4 sentence citing it); planned synchrony split is now 6B. Fig. 5A is now a per-subject box plot (`plot_anticipation.py` also saves `hg_anticipation_word_on_box.png`; y axis -0.5..0.5; stats unchanged). Paper Fig. 9 keeps the bars.
- `fc.roi_panel(ylim=)`: crops (never extends) the y axis, stars kept at the edge. Subject box plots (`band_contrast_figure`, paper Fig. S1 / proposal 1A) capped at 1.0 (occipital high gamma ran to 2.8); synchrony (S2) unchanged. Paper and proposal recompiled.
- Fig. 5B by correlation, all electrodes (box plots + stars, as the other figures): `plot_variance_structure.py` computes per electrode-session (serial-position means out) r with the word 1 / 2 back in the same list and r with the previous word after long vs short blanks (session median, as 5A); sessions -> electrode -> subject x lobe, `fc.roi_stats` -> `carryover.png` (high gamma) + `carryover_stats.csv` (both bands, r1 - r2 paired). Rebuild of the per-event tables (361 subjects, 26,762 electrodes) ~10 min, no model refits. High gamma r1 0.056-0.124, r2 0.040-0.105, r1 - r2 0.014-0.024; alpha r1 0.026-0.053, r1 - r2 0.007-0.020; all q < .05 (occipital alpha now carry-over too); long - short |dr| <= 0.008, n.s. everywhere. Mixed-model slope plot (`blank_interval.png`) dropped; its coefficients stay as the check. Proposal 5B (Done) and Aim 3 text updated. Then one axis instead of three box-plot rows: categories on x (previous word, two back, long - short blank), per-lobe mean r +/- 95% CI across subjects, FDR stars above. Third category labelled "long − short wait" (was blank; caption too). Proposal text: "blank" -> "pre-stimulus period".
- Fig. 5C = pre-stimulus high gamma (replaces the planned pre-stimulus variance split, which stays a Planned item in Aim 1): `plot_anticipation.py` also takes the cached word-off envelope (`env_lo`, -700..-100 ms, inside every blank; no recompute), long - short per responsive electrode, as the peak -> `hg_anticipation_word_on_pre.png`, `_pre_stats.csv`. Occipital -0.010 (q = .004; peak +0.058), other lobes n.s.: the long-blank effect is in the response, not a pre-stimulus level. Aim 3 text: 5A/5C sentence; carry-over "does not explain the long-blank effect"; Planned line now adaptation vs expectation. Then panels reordered: B = pre-stimulus (`img/fig5b_prestimulus_box.png`), C = carry-over; text references swapped.
- Fig. 5 now two dot panels, mean +/- SEM (SEM across subjects): new `fc.roi_dot_panel` (measures as x categories, lobe dots, FDR stars), used by `plot_anticipation.py` (-> `_prepost.png`: before the word and response peak on one axis, replacing the `_pre` box plot) and `plot_variance_structure.py` (carryover, was CI). Proposal 5A = pre/post (`img/fig5a_prepost.png`), 5B = carry-over; old 5A/5B box images removed. Category label "Pre-stimulus average" (window in the caption).
- Region pilot (anatomical subregion within lobe, hemispheres pooled, `(1 | region)` added to the 13 terms): occipital, 52 random occipital subjects (seed 0), up to 5 electrodes each; scratch scripts, ~20-40 min per fit. High gamma: region 3.9% of the no-region total, out of electrode (23.1 -> 21.8%) and subject (12.6 -> 11.2%); alpha 0.1%; latency first fit inflated by one calcarine electrode (460 ms) -> refit without it. `plot_variance_structure.py` GROUPS gains "Region (within lobe)". Proposal Fig. 1B: occipital row from the pilot with region (52/184), others unchanged; Aim 1 sentence added. Latency (Fig. 1C): Fig. 3A regions only (>= 30 subjects), 52 random subjects per lobe, lobes with >= 2 such regions (frontal 4, temporal 3, occipital 3, parietal 2; limbic / hippocampus 1 -> full-run rows kept), with region only, 4 fits in parallel (5-41 min): region 0-1.7%.
- Proposal restructured, one figure per Aim, cited in order (7 pages): Aim 1 cites Fig. 1A (average response) and gains the latency variance split as Fig. 1C; old Fig. 3A (latency per region, known gradient) and Fig. 4 (task effects) dropped from the proposal; the list-trend numbers move to Aim 2 as the slow side of a slow-vs-fast band coupling sentence with Fig. 2C; Aim 3 = blank + carry-over only ("What links one word to the next?"); closing paragraph labelled Summary.
- Offset alignment (scratch timing/offset.py): occipital pre-stimulus high gamma per wait quartile (818-1034 ms) collapses onto one decay when aligned to the previous word's offset (~0.09 at 120 ms -> 0 by ~300 ms, slight dip, ~0 by 650 ms), not when aligned to the next onset: the short-wait pre-stimulus elevation is the tail of the offset response. Hint of a small onset-aligned rise in the last ~200 ms (anticipation? TODO). `plot_anticipation.py` now writes `_pre.png` (pre-stimulus average alone) and `_peaklat.png` (peak | latency) instead of `_prepost.png`.
- Proposal reorganised: Fig. 3 = before the word / waiting (A occipital waveform + B pre-stimulus average, C offset alignment, D peak and latency, E carry-over); size vs timing -> Fig. 2D next to the shifts; stable sites -> Supplement Fig. S1; Fig. 5 (between words) dissolved; Aim 2 text: offset decay sentence. 8 pages. Fig. 2C: occipital drawn as a dashed reference line (the delay set by the split, +/- SEM), the other regions as dots (scratch timing/replot.py).
- Proposal cleanup (2026-11-11): band-timescale panel (old 5B) dropped (its point is carried by the noise-corrected "two states" sentence); Fig. 2C = half-max latency shift of each region's average curve, late - early occipital words (occipital 74 ms, temporal 39 **, parietal 20 n.s., frontal -6, limbic 7, hippocampus -35 n.s.; replaces the correlation dots with the open-circle ceiling); waveforms 2 x 3; Fig. 1C redrawn as stacked shares in Fig. 1B's format (group / mean of 99 single-subject fits / example subject); every Prelim label lists its configuration; Aim 1 timing text uses the shifts. Then: Fig. 4A occipital only; waveform y labels just "High gamma" (scratch timing/replot.py from waveforms.pkl).
- 2026-11-12: Fig. 3B (pre-stimulus average, long - short) dropped: the offset alignment shows it is the tail of the previous word's offset response. Offset alignment is now 3B, full width; plot moved from timing/offset.py to replot.py (from offset.pkl), legend titled "Pre-stimulus period" (right panel), suptitle "pre-stimulus period" (was "before the word"). Peak/latency -> 3C, carry-over -> 3D; Aim 2 text drops the -0.010 number. 8 pages.
- 2026-11-12: per-word response keeps the session-mean word-off baseline (a word's own word-off window would carry the previous word's offset tail after short periods). Fig. 3A legend "Pre-stimulus period" (was wait); 3C (`plot_anticipation.py` `_peaklat`) no legend; 2B fonts enlarged (replot.py). Anticipation pilot (scratch timing/anticipation.py, all sessions, responsive electrodes, ~minutes): per electrode-session least squares, pre-stimulus curve = offset-locked + onset-locked + period x onset-locked kernels (50 ms bins; periods 800-1000 ms after rounding); onset-locked kernel fixed flat over -700..-400 ms. Rise (-250..-100 vs -700..-400): onset-locked temporal 0.087 (q = .04), frontal 0.068 (q = .06), others n.s.; per 100 ms of period temporal 0.061 (q = .01), others n.s.; parked in TODO.
- 2026-11-12: Fig. 2C = occipital high gamma per anatomical subregion (4 with the most subjects: fusiform 141, lateral occipital 71, lingual 44, cuneus 16; half-max of the mean curve 115 / 95 / 95 / 95 ms; scratch timing/subregions.py), next to 2B; shift -> 2D, size vs timing -> 2E; Aim 1 sentence on the fusiform delay. Fig. 2A refit on the cross-correlation latency (`latency_xc`, same electrodes and terms; scratch region_pilot/fit_lat_xc.R; 6 fits in parallel, 15-58 min). Residual 38-70% (was 81-94% with the half-max), word event 3-11% (was 4-16%), subject + subregion + electrode 18-28%, electrode in session 0.5-25% (largest in temporal, limbic, hippocampus). Half-max version kept as scratch fig1b_region/components_halfmax.csv. Aim 1 timing sentence updated.
- 2026-11-13: variance-share labels in model form (`GROUPS`): "Electrode:Session" (was Electrode in session), "Session:List" (was List in session), "Region" (was Region (within lobe)). Fig. 1B, 1C, 2A replotted from the saved components.
- 2026-11-13: offset alignment split (replot.py -> offset_next.png, offset_prev.png): Fig. 3B = aligned to the next word, next to 3A; aligned to the previous word's offset -> Supplement Fig. S2. Aim 2 text references updated.
- 2026-11-13: Figs. 1B and 2A on one setting, all subjects, 5 random electrodes per subject x ROI (seed 0): `plot_variance_structure.py` writes `region` (anatomical label, hemispheres pooled) to trials.csv; `mixed_models.R variance` adds `(1 | region)` where a lobe has >= 2 regions and fits latency on `latency_xc` (single-event cross-correlation; electrodes still chosen among those with a half-max latency). Old fits kept as `components_halfmax_noregion.csv`. Full rebuild + 18 fits started under caffeinate (6 cores). Electrode:SP / Electrode:List pilot dropped.
- 2026-11-13: scratch scripts behind proposal figures moved into the repo (outputs -> figures/ and results/ timing, single_subject; scratch outputs copied there): `plot_timing_waveforms.py` (Figs. 2B, 2D, 3A data), `plot_timing_offset.py` (3B, S2 data), `plot_timing_subregions.py` (2C), `plot_timing_propagation.py` (2E), `plot_timing_replot.py` (2B, 2D, 3A, 3B, S2 figures), `single_subject_variance.R` + `plot_single_subject.py` (1C; region now from trials.csv). Not moved: anticipation (parked), region pilot (superseded by the run above), ceilings, explainer.
- 2026-11-13: proposal "(Done)" panel tags removed (`\panel` prints no parentheses when its 2nd argument is empty); "wait" / "pre-stimulus period" / "blank" -> ISI (inter-stimulus interval) in proposal text, captions and figure labels (`plot_timing_replot.py`, `plot_anticipation.py`, `plot_timing_subregions.py`, carryover category in `plot_variance_structure.py`); y labels "High gamma" -> "High gamma power". Redrawn now: Figs. 2B, 3A, 3B, S2; 2C, 3C, 3D take the new labels at their next run. Paper draft not changed.
- 2026-11-13: timing scripts merged into `plot_timing.py`: one pass over the high-gamma pickles stores each responsive electrode's average curve per condition of each split (ISI median, ISI quartiles, occipital-latency median, the same from held-out occipital electrodes, occipital subregion; `--from-pkl` replots); waveform figures are rows of `WAVES` (split, lobes, period). Latency of a condition = cross-correlation of its average curve with the electrode's average (`xcorr_latency(tmp=)`), so Fig. 2D (late - early occipital words, now per electrode -> subject) and Fig. 3C (long - short ISI, moved here from `plot_anticipation.py`, which drops its latency and `_peaklat` output) are lags, not half-max differences; 2C legend shows subjects only; 2C drops cuneus (4th, 16 subjects): the 3 subregions with the most subjects. New check figure `occipital_split_half.png`. Results: 2D lag (late - early occipital words) occipital 95 ms (split), temporal 7.4, parietal 5.7, limbic 6.9 ms (q < .05), frontal 1.0, hippocampus 2.7 n.s. (half-max had 74 / 39 / 20 ms); 3C peak +0.058 (q < .001, unchanged), lag -0.9 +/- 0.8 ms n.s. (half-max -6 +/- 5); early vs late occipital words: mean ISI 931 vs 929 ms; held-out occipital electrodes keep a smaller early/late difference (peak 1.0 vs 0.8, late more sustained). Proposal Aim 1/2 text and captions updated, both PDFs recompiled, pushed (37c71c1). Paper draft: blank / wait / pre-stimulus -> ISI (text, task diagram, `wait_times` x label); `paper/draft.pdf` now tracked (.gitignore exception).
- 2026-11-13 (fix: 2D disagreed with 2B): the condition lags above used the electrode's overall average as template, which contains each condition (half of it), so noise matched at lag 0 and pulled the lags toward 0 (temporal 7 ms while 2B shows a later rise). `plot_timing.contrast` now takes the lag of one condition's curve against the other's (per electrode). 2D: occipital 111 ms (split), temporal 40, limbic 26, parietal 22, frontal 17 ms (q < .05), hippocampus 16 n.s. (half-max had 74 / 39 / 20; per-electrode half-max temporal 32); 3C lag -4 +/- 3 ms n.s. Aim 1 back to "passed on only in part" (15-36%); 3C text updated. Single-event latencies (2A, 2E, the 2B split) are unaffected: one word is ~1/N of its template. Lobe legend moved from 2D to 2E.
- 2026-11-14: overnight run done (all subjects, 5 random electrodes per subject x ROI, seed 0; `(1 | region)` where an ROI has >= 2 subregions, i.e. all but hippocampus; latency = `latency_xc`; 18 fits, ~8.5 h). Power: residual alpha 71-86%, high gamma 55-89%; word event alpha 11-25%, high gamma 6-15%; word <= 1%; task <= 3%; occipital high gamma subject 8%, region 3%, electrode 21%. Latency: residual 38-53%, word event 2-9%, subject + region + electrode 26-43% (region: limbic 30%, occipital 24%, else <= 5%), Electrode:Session 4-25%. Proposal 1B, 1C (`plot_single_subject.py` rerun on the new group row), 2A, 3D (carryover, ISI label) copied; 1B / 2A labels and captions on the one setting; Aim 1 numbers updated.
- 2026-11-19: `single_subject_variance.R` -> `mixed_models.R single` (same 10 terms: `rand` minus the subject terms); `plot_single_subject.py` -> `plot_variance_structure.py --single` (section 6; skips 1-5); 1C reproduced pixel-identical. R fits now also run with `--from-csv` when their output is missing. Proposal Fig. 3E = the paper's ISI histogram (`fig9a_wait_times`); Aim 2 cites it. Git remote -> pennmem/word_onset_analysis. ISI > 1040 ms in the 750-1000 design: 148 sessions with a ~780-1180 ms design, not outliers (TODO.md).
- 2026-11-20 (one vocabulary across the proposal): "ROI" -> "region" (occipital regions -> "the occipital region": fusiform is in it, so not "cortex"; Aim 4's 12 hemisphere regions kept); "anatomical subregion" -> "subregion"; panel labels carry no settings ("Prelim: ..." moved into captions); latency defined once (Fig. 2 caption), later captions refer to it; every caption ends "mean +/- SEM across subjects; stars: FDR across regions"; captions say "high-gamma power"; Fig. 2D drops the per-region subject counts. Aim 3 / Fig. 4 caption: high gamma only .
- 2026-11-20: Fig. 2 caption defines latency as the average curve's half-max + the word event's cross-correlation shift; Aim 3 / Fig. 4: high-gamma power, latency and ISI power predict recall (no stable-response term: user, collinear).
- 2026-11-20: Fig. 4 recall model: `plot_variance_structure.py --recall` (section 7) builds `recall.csv` (word event x region: log high-gamma power during the word and the ISI, cross-correlation latency, each z-scored per electrode within session as Rubinstein et al. 2023, averaged over the region's electrodes; latency over responsive ones) -> `mixed_models.R recall` (logistic, nAGQ = 0, DeHaan's 10 terms; `add_terms` skips Electrode:Session without an electrode column) -> `recall_fixed.csv`, `recall_stats.csv` (Wald z, BH-FDR over regions x terms), `recall_model.png`. 40-subject timing test first. Fig. 3D stays the plain correlation. Variable renames / comment trims across all Python scripts (local names only, keys/columns/paths/labels unchanged; outputs checked identical old vs new per script); `recover_labels.py` kept verbatim (Riley's copy); `mixed_models.R` after the recall run.
- 2026-11-20: proposal restructured around "the moment, not the word": title "The moment, not the word: what sets the brain's response to a word"; Gap ends in the claim; Aim 1 gains the stable-site sentence (S1A), an honest latency sentence (timing partly a property of the site, 2A) and the held-out early/late curves as Fig. 2C (`occipital_split_half.png`; subregion waveforms -> Fig. S3); Aim 4 (synchrony) -> "Other results" with prevalence / alpha-HG (S1B) and fusiform (S3); synchrony figure -> S4; `\clearpage` before the Supplement; 9 pages. 50 Hz harmonic notch logged in TODO.md (no Freiburg subjects).
- 2026-11-20: timing text reframed: a word's delay in visual cortex flows on (temporal inherits 36%, frontal 15%), replacing "set largely anew"; Summary likewise. Mockups for a new 2D (late - early difference waveforms; lag vs region's average latency) in scratch, awaiting choice.
- 2026-11-20: held-out early/late curves out of Fig. 2C; subregion waveforms back as 2C with the fusiform sentence in Aim 1; Fig. S3 removed (synchrony is S3).
- 2026-11-20: 2D -> lag of late behind early words vs the region's average latency (mean of the occ_lat split's per-electrode latencies), FDR stars (`plot_timing.py`, `propagation_shift.png`); now Fig. 2C. Fig. 2A larger, 2B full width; subregion waveforms -> Fig. S3 with the fusiform sentence in Other results; amp-latency is 2D; synchrony S4.
- 2026-11-20: Fig. 4 full run (all subjects, 1 h 14 min; 21-77k word x region rows, 67-175 subjects): word power predicts recall in every region (+0.09 to +0.20 log-odds per SD, q < .001), ISI power against it in occipital, temporal, limbic (-0.07 to -0.08), latency for it in occipital, temporal, limbic, frontal, hippocampus (+0.03 to +0.09); parietal ISI and latency n.s. Proposal Fig. 4 (`fig4_recall_model.png`), Aim 3 Preliminary text, Summary sentence. `mixed_models.R` cleaned (descriptive names, shorter comments, shared `cores` / `fit_minutes`); recall mode reproduces the 40-subject hippocampus fit to 7 digits.
- 2026-11-24 (to follow DeHaan 2026 ch. 3): Fig. 4 = his §3.4.9 subsequent memory effect instead of the pooled logistic model with neural predictors. `plot_variance_structure.py --recall`: per session, log high-gamma power during the event and the ISI and cross-correlation latency (responsive electrodes), z-scored per electrode within session, saved as `results/recall/sme/*.npz`; events -> `behaviour.csv`. `mixed_models.R recall`: per experiment (FR1, catFR1, pyFR), his behavioural model (recalled ~ his 10 random intercepts, logistic, Laplace) -> predicted recall per event from the 7 terms he kept for offsets (Item, SP, List, Subject, List:SP, Subject:Session, Subject:SP), computed from the fitted intercepts (lme4 `predict(re.form=)` misassigned levels) -> `recall_phat.csv`. Per electrode-session OLS: measure ~ recalled (standard SME) and ~ recalled + predicted recall (adjusted); mean per subject x region; t vs 0, BH-FDR over regions x measures per SME -> `sme_stats.csv`, `recall_sme.png`. Old `recall.csv` / `recall_fixed.csv` / `recall_stats.csv` deleted.
- 2026-11-24: "event" for a presentation, "word"/"item" only for word identity: proposal text and captions; figure labels (1B/1C/2A legend "Event", "Share of variance across events", "Task (serial position, list, item)"; 2C "Lag of late behind early events"; 2D legend "Event"; 3D "Previous event", "Two events back"; 3E "ISI before the event", "Events"); 1B, 1C, 2A, 2C, 2D, 3D, 3E redrawn from cached tables / pickles and copied. Synchrony (Other results sentence, planned variance split, Fig. S4) removed from the proposal.
- 2026-11-24: dead code out, no paper / proposal output changes. Deleted `plot_timecourse.py` (`power_timecourse_word_on_high_gamma.png`, not cited; out of `Snakefile` PLOTS, `run_streamed.sh`, README) and `roi_subregion_counts.py` (standalone, unused); `fc.compute_session_fc`, `fc.PHASE_METRICS` (+ its `COMPUTATION_METRICS` import); `misc.load_pickle` (shadowed by `fc.load_pickle`); `exclusion_log.py` keeps only `ExclusionLog` (`aggregate_exclusion_logs`, `check_invariant`, `summarize_event_exclusions`, `_ordered_stages`, `SESSION_LONG_COLS` gone); `plot_spectrum.bin_t`. Unused figures: `plot_timing.py` `propagation.png` (+ `propagation_stats.csv`) and `occipital_split_half.png` (the `occ_lat_half` split); `plot_anticipation.py` `_box.png`, `_pre.png` (+ `_pre_stats.csv`, the `pre` column); `plot_epoch_network.py` full and fine network figures (`roi_synchrony_epochs_word_on.png`, `_fine_word_on.png`, fine CSVs, `epoch_table(fine=)`); `plot_variability.py` memory part (`sme_controlled.png`, recall covariates, `trials_<band>.csv`; superseded by the recall SME), now electrode reliability only. Remaining outputs unchanged in logic; `paper/sync_figures.sh` still lists fig3_timecourse / fig6a / fig6b (not cited; paper/ untouched).
- 2026-11-24 (fix, cleanup audit): Fig. 2C x axis read a `lat` column that only an old `curves.pkl` (before the 2026-11-13 template fix) had; a fresh `plot_timing.py` run would fail. Now the half-max of each electrode's average curve (both conditions), mean per subject, then per region: within 6 ms of the old values. Full `plot_timing.py` rerun from the pickles.
- 2026-11-24: Fig. 4 SME full run with DeHaan's units (log high-gamma power z-scored within session; behavioural glmer per experiment: pyFR 13 min, catFR1 66, FR1 103; kept as `results/recall/sme_stats_logz.csv`, `figures/recall/recall_sme_logz.png`). Adjusted SME (SD): event power occipital +0.028 (q = .001), others n.s.; ISI power temporal -0.013 (q = .004), hippocampus -0.027 (q < .001); latency temporal +0.054, occipital +0.047, limbic +0.038 (q < .05). Standard SME event power occipital +0.057, frontal +0.011, hippocampus +0.018 (q < .05).
- 2026-11-24 (one rule set and one metric in every figure): `plot_variance_structure.py` `event_mask` / `session_events` / `usable_sessions` / `power_response` = every figure's events (scored lists, serial positions 2-12, 10-MAD outliers per electrode) and power unit (event minus the session's mean ISI power over the pooled SD; constants from all the session's events), now used by `plot_timing.py`, `plot_boxplots.py` (1A: d = mean of the usable events' responses, was the cached all-event d), `plot_variability.py` (S1A) and the SME (Fig. 4: power in these units, latency in ms; was log power z-scored within session). Latency = cross-correlation everywhere: trials.csv `latency` is the cross-correlation latency (half-max column dropped; `mixed_models.R variance` reads it), 2C x = electrodes' mean cross-correlation latency (was half-max of the average curve), 2D = r(power, latency) (was half-max peak; `r_power_lat`, `power_latency.png`), 3C = long - short power (was half-max peak; `isi_power_latency.png`). Waveforms in Cohen's d units (was fraction of the ISI mean). FDR: one BH over regions per measure everywhere (S1B was over 3 measures x 6 lobes, now `fc.roi_stats`, which also sets its minimum to 30 subjects; Fig. 4 was over regions x measures). 3E histogram moved from `plot_anticipation.py` to `plot_timing.py` (`isi_hist.png`, scored lists and positions 2-12 only). 2C stars in the legend (limbic star sat on temporal's error bar). New candidate `timing/region_waveforms.png` (each region's average curve scaled to its peak).
- 2026-11-24: `plot_variance_structure.py` drops task effects (old section 2), offset recovery (4), the blank mixed model (5; `mixed_models.R blank` removed), the alpha-high gamma timescales and across-events coupling; noise ceilings moved in from the lost scratch `timing/ceilings.py` (section 2, `noise_ceilings.csv`; pairs now alpha vs high-gamma power and high-gamma power vs latency). `--n-subjects` (default 40) removed: all subjects by default.
- 2026-11-24 (ordered dry / smoke / full runs, as fc_methods_comparison_cml): `run_project.sh` (`--dry-run`, `--smokescreen`, `--target`, `--forceall`, under caffeinate); Snakefile default target = the proposal (power, variance -> single_subject + timing, recall, variability -> copy to `proposal/img`, tectonic); old plot set -> `snakemake paper`. Smokescreen = the plot stages on `smokescreen_n_subjects: 40` random subjects (seed 0, `fc.session_files`) of the existing cache -> `figures.smokescreen/`, `results.smokescreen/` (`fc.table_path` maps `figures.*`); it no longer reroutes scratch. `paper/sync_figures.sh` drops 3 uncited figures (and `paper/img` 5 unused files); `proposal/img` drops 2 unused files. Proposal captions open with their conclusion in bold; Fig. 1 caption states the shared event rules and unit.
- 2026-11-24: full reruns on the unified rules (variance pass, SME, 1A, S1A, timing: ~25 min, no R refits; old `trials_prev.csv` / `electrode_sessions_prev.csv` kept). Changed numbers: 1A occipital high gamma d 0.32 (was 0.34), alpha -0.12 (-0.10); S1A test-retest occipital high gamma 0.92 (0.90), occipital alpha 0.80, elsewhere 0.28-0.58 (0.20-0.59); S1B r of |d| occipital 0.46, hippocampus 0.45, elsewhere 0.16-0.30 (0.13-0.21); 2C lags occipital 112, temporal 37, hippocampus 31 (now q < .05; was 16 n.s.), limbic 26, parietal 22, frontal 20 ms, region mean latencies 162-242 ms; 2D r(power, latency) -0.06 to -0.17, all q < .001 (half-max peak vs latency was 0.01-0.04), between electrode halves corrected -0.14 to 0.00; 3C long - short power occipital +0.027 (q = .005), parietal +0.030 (q = .047), latency n.s. Unchanged: carry-over, noise ceilings of alpha vs high gamma, prevalence. Fig. 4 SME in Cohen's d units (adjusted): event power occipital +0.027 (q = .002); ISI power temporal -0.011, hippocampus -0.023; latency temporal +6.6, occipital +4.7, limbic +4.6 ms (q < .05); standard occipital event power +0.054. Proposal: Aim 3 rewritten as the SME, Fig. 4 = `fig4_recall_sme.png` (old recall-model figure deleted), Aim 1 timing / Aim 2 / Summary / Other results numbers updated; 10 pages. Smokescreen outputs (`figures.smokescreen/`, `results.smokescreen/`) from the 40-subject test.
- 2026-11-25 (fix): Fig. 3E was empty since the 11-24 move into `plot_timing.py`: the waveform loop reused `isi` for a scalar and overwrote the ISI array (the legend's 938 ms "median" was that scalar; true median 916 ms). Loop variable renamed `mean_isi`; 3E redrawn. 2D legend moved to the empty upper half.
- 2026-11-25 (boxes with subject dots only where the distribution is the point, e.g. Fig. 1A): Fig. 4 SME redrawn as 3C (mean +/- SEM across subjects, `fc.roi_dot_panel`; power panel with Event and ISI, latency panel); numbers unchanged. Fig. 4 caption and S1 headline ("replicate best in the occipital region": occipital alpha test-retest is now 0.80) updated.
- 2026-11-25 (check, no output change): 2D sign flip is the peak -> window-power swap, not the latency measure. On the 11-13 events (serial positions 2-12): r(peak, cross-correlation latency) 0.01-0.05 (the old 2D), r(peak, half-max latency) 0.16-0.24, r(window power, cross-correlation latency) -0.06 to -0.16, r(window power, half-max latency) -0.16 to -0.19. 3C parietal: old peak contrast +0.070 +/- 0.040 (n.s.), window power +0.030 +/- 0.012 (q = .047). ISI: 789 sessions have < 1% ISIs > 1040 ms; 218 (76 pyFR, 142 FR1/catFR1) have 25-50%, flat over 800-1200 ms; 15,488 of the 15,495 ISIs > 1040 ms are in those 218 sessions.
- 2026-11-25: 2D keeps window power (a flat response has no clear peak); text now "size and timing are weakly linked", Fig. 2 headline "larger responses come slightly earlier". New 2B (`latency_range_waveforms.png`, split `own_lat`): each region's average curve for each electrode's early vs late events (median split of its own cross-correlation latency); late events peak 140 (occipital) to 190 ms (hippocampus) later, with 0.10-0.27 less power. Old 2B (`propagation_waveforms.png`, occipital-latency split, quantified by 2C) and the `region_waveforms.png` candidate dropped. 2C: occipital (the split region) as lines + SEM bands instead of a dot. Layout: Fig. 3 = A waveforms, B long - short (was C), C carry-over (was D, larger); old 3B (ISI quartiles to the next onset) -> S2A next to S2B (to the previous offset); 3E ISI histogram -> S3; subregions -> S4. Snakefile `PROPOSAL` map updated.
- 2026-11-25 (ISI check): `plot_timing.py` flags "wide" sessions (> 15% of ISIs > 1040 ms: the 800-1200 ms design) and writes 3B's long - short contrasts per design (`isi_{power,lat}_{standard,wide}_stats.csv`). Standard sessions only (128 subjects; long 960 vs short 835 ms): occipital power +0.030 (q = .009), latency n.s.; wide only (45 subjects; 1101 vs 903 ms): occipital +0.016 n.s. All sessions unchanged (+0.027, q = .005).
- 2026-11-25: 2B now quartiles of each electrode's own latency (as the ISI quartiles; `plot_timing.quartiles`, also used for `isi_q`; rows carry `cond_lat`), one legend per panel with the quartile's mean latency, subjects in each title. Fix: the old 2B legend showed frontal's n (159) for every region. Quartile mean latencies: occipital 32-306 ms, temporal 48-366, parietal 58-366, limbic 24-347, hippocampus 61-388, frontal 77-405; window power of the latest quartile 0.07-0.37 vs 0.49-0.62 in the first (occipital 0.78 vs 0.95) while its peak is about as high outside occipital. Other timing outputs unchanged.
- 2026-11-25 (fix): 2C's occipital benchmark was circular: the occipital curves were split by a latency that included their own electrodes, so noise inflated the lag (112 ms). `plot_timing.py` now splits each region's responsive electrodes into random halves (seed 0): `occ_lat` = latency at occipital half 0, curves of every other electrode (occipital half 1 = the benchmark); new `held_lat` = latency at the other half of the electrode's own region (2B, replaces the own-latency quartiles; `held_out_lag_stats.csv`). Results: 2C occipital 33 ms, temporal 33, frontal 29, hippocampus 26, limbic 23, parietal 22 (all q < .05; the old "inherits 33% / 18%" is gone: 68-100%). 2B lag of late behind early at the held-out half: occipital 29, limbic 55, temporal 71, parietal 79, frontal 95 ms (hippocampus 106, 26 subjects, untested). Proposal Aim 1 timing paragraph, Summary sentence, Fig. 2 headline and B/C caption rewritten.
- 2026-11-25: Fig. 4 adds word length (letters): per electrode-session r with event power and latency, Fisher z averaged per subject and region, BH over regions (`word_length_stats.csv`, third panel of `recall_sme.png`). Occipital event power r = 0.019 (q < .001), frontal latency r = 0.014 (q = .02), others n.s. Aim 3 sentence and Fig. 4 caption added.
- 2026-11-25: Fig. 4 = one panel per measure (event power, ISI power, latency), x = four contrasts between two kinds of words, all in Cohen's d units / ms (the r-with-length panel is gone): recalled - not recalled (adjusted SME, unchanged), long - short, frequent - rare, concrete - abstract (session median split; English sessions = >= 90% of words in SUBTLEX-US). `plot_variance_structure.word_norms`: letters, SUBTLEX-US Lg10WF, Brysbaert 2014 concreteness, plural -> singular fallback; norms downloaded to `paths.word_norms` (config; outside the repo; the concreteness xlsx converted to CSV once). `sme_stats.csv` column `sme` -> `contrast`; `word_length_stats.csv` deleted. Results: frequent - rare event power occipital -0.032 (q < .001), parietal -0.012, temporal -0.006, limbic -0.007; latency frontal -4.8, parietal -4.1, occipital -2.7, temporal -2.5 ms; long - short occipital power +0.026 (q = .027), frontal latency +4.5 ms; concreteness nothing; ISI power nothing for any word feature. Aim 3 sentence, Fig. 4 headline and caption rewritten; Brysbaert 2009 / 2014 added to `proposal/extra.bib`.
- 2026-11-27: Fig. 4 word features restricted to length and frequency, the two measured directly from the word (concreteness is a rated property; `word_norms` drops it, Brysbaert 2014 out of the bib and README). Frequency drawn as rare - frequent so that all three contrasts share a sign. Length-frequency overlap: within-session Spearman r = -0.21 (797-word pool -0.31); the median splits agree for 59% of words (50% by chance). Proposal: Aim 2 (ISI) and Aim 3 (recall, length, frequency) report t, df and q for each effect; occipital average response 0.32 d units as the reference; Fig. 4 headline states the shared signature (recalled ~ rare / long: more occipital power, later response). Changelog wording made uniform (entries state the change and its reason).
- 2026-11-27: recall prediction model (Fig. 4, planned): `plot_variance_structure.py --recall` section 6 builds `recall_model.csv` from the saved per-event arrays (word event x region: high-gamma power during the event and cross-correlation latency, responsive electrodes; previous event's power, same list; ISI length; word length and SUBTLEX-US frequency, English sessions; each z-scored within session and region) -> `mixed_models.R predict` (per region, logistic, nAGQ = 0, DeHaan's 10 task terms; `brain` = the four brain predictors, `word` = + length and frequency) -> `recall_model_fixed.csv`, `recall_model_stats.csv` (Wald z, BH over regions per term), `recall_model.png`. ISI power is not a predictor: during the ISI it carries the previous event's offset response (Fig. S2). 40-subject test: 19.6 min for the 12 fits.
- 2026-11-27: recall model full run started (all subjects with a responsive electrode in the region: 67-175 subjects, 19-70k word events per region; 12 fits, 6 cores).
- 2026-11-27: S1A and S1B drawn as mean +/- SEM across subjects (`fc.roi_dot_panel`), as the other point figures; S1A stats now `fc.roi_stats` of r (was median), S1B tested on r (`alpha_hg_coupling_r_stats.csv`). Occipital high-gamma test-retest mean r 0.79 (alpha 0.68, 0.27-0.52 elsewhere); r of |d| occipital 0.37, hippocampus 0.34, 0.13-0.24 elsewhere.
- 2026-11-27: electrode rule. Analyses of what changes the response (Figs. 2-4: timing, ISI, carry-over, recall, word features) use responsive electrodes: selection (event vs ISI power over all events) is independent of each contrast, and a factor can only change a response where there is one. Analyses of where and how much sites respond (Fig. 1, S1, prevalence) use all electrodes. Changes: carry-over (3C) restricted to responsive electrodes (`electrode_sessions.csv` gains `responsive`); Fig. 4 contrasts and the recall-model table average responsive electrodes only (those given a latency: responsive with >= 20 usable events). 3B already used responsive electrodes (all electrodes: occipital +0.011, q = .09; responsive: +0.027, q = .005).
- 2026-11-27: reruns on responsive electrodes. Carry-over (3C): previous event r high gamma 0.02-0.08, alpha 0.02-0.03 (all q < .05); exceeds two events back in high gamma (frontal, parietal, temporal, 0.017-0.028) but not alpha; long - short ISI |dr| <= 0.016 n.s. Aim 2 text and Fig. 3 caption updated. Fig. 4 contrasts (not yet in the proposal): recalled - not recalled event power positive in every region (+0.05 to +0.13, q < .01; was occipital only, +0.027, over all electrodes); rare - frequent +0.04 to +0.09 in all regions but hippocampus; long - short occipital +0.056, parietal +0.064; latency rows unchanged (already responsive).
- 2026-11-27 (fix): `plot_timing.py` electrode halves (2B, 2C) now drawn per region in sorted order; set order changes between Python runs, so seed 0 did not give the same halves twice. Reproducible halves: 2B occipital 27 ms to frontal 91 ms; 2C occipital benchmark 29 ms, other regions 21-40 ms (hippocampus 40, limbic 27, temporal 26, frontal 23, parietal 21; all q < .05). Aim 1 text updated with t and q.
- 2026-11-27: proposal cites the basis of each metric: cross-correlation latency (Woody 1967), held-out electrode halves (Kriegeskorte et al. 2009); Woody 1967 and Gelman 2008 added to extra.bib.
- 2026-11-27: supplement condensed. S2 = one figure (`offset_alignment.png`: ISI quartiles aligned to the next onset and to the previous offset, shared y axis and legend; `WAVES` takes one x shift per panel; replaces `offset_next.png` / `offset_prev.png`). The ISI histogram is no longer a proposal figure (`isi_hist.png` still written). Subregion waveforms (now S3) cover every region: the `region` split is kept for all responsive electrodes, panels show subregions with >= `fc.MIN_SUBJECTS_ROI` (30) subjects (15 subregions); caption names the within-region timing differences.
- 2026-11-27: recall prediction model (full run, 12 fits, 18-76 min each). Per region, logistic glmer of recall on event high-gamma power, cross-correlation latency, ISI length and previous event's power (responsive electrodes, z-scored within session x region) + DeHaan's task terms; `word` adds word length and SUBTLEX frequency (English sessions). Log-odds per SD: event power +0.07 to +0.16 (all q < .001), latency +0.04 to +0.09 (all q < .02), previous event +0.025 to +0.028 (frontal, temporal, occipital, q = .02), ISI length |b| <= 0.016 n.s., word length / frequency |b| <= 0.036 n.s.; adding the word features moves the brain coefficients by <= 0.004. Proposal Fig. 4 = `recall_model.png`; the contrasts figure (responsive electrodes) moves to Supplement S4; Aim 3 rewritten around the model (Ezzyat 2017, Gelman 2008; ISI power left out as the previous event's offset tail, Fig. S2); Summary sentence updated. Snakefile PROPOSAL: `fig4_recall_model`, `figS4_recall_contrasts`.
- 2026-11-30: Fig. 4 = (A) the word's effect on the response (long - short, rare - frequent; event power and latency) and (B) the full recall model (all six predictors at once); the brain-only panel was redundant (coefficients agree to <= 0.004) and stays a check. `recall_model_figure` draws both panels from `sme_stats.csv` and `recall_model_fixed.csv`. Supplement S4 (contrasts incl. recalled - not recalled) dropped; `recall_sme.png` still written. Aim 3 Preliminary reordered (word shapes the response -> recall follows the response, not the word) with the full-model numbers; caption rewritten.
- 2026-11-30: proposal condensed to the narrative. New Approach section states and defends each method once (Cohen's d units, cross-correlation latency, electrode rule, within-session pooling, variance model, held-out halves, log-odds per SD, subjects as unit); Aims keep only the headline numbers, each opened by why the question matters; 'Other results' folded into Aim 1; captions keep only what the Approach does not say. The full-statistics version is kept as `proposal/proposal_detailed_numbers.tex` (not compiled). Table S1 lists every split (ISI median, ISI quartiles, word length, word frequency: cut range, half means, words per side, overlap). Supplement S2 = subregion waveforms, S3 = offset alignment (swapped; `figS2_subregion_waveforms`, `figS3_offset_alignment`). Figures: `fc.legible(fig, printed width)` raises every text to >= 7 pt at its printed size in the proposal (the 2 x 3 waveform grids already are); S3 one title and the legend on the right panel; Fig. 4 = A above B at full width; 2C legend outside; 1B/1C percent labels only on segments >= 10%, 1C row labels shortened; 3B y labels shortened.
- 2026-12-02: proposal regrouped so each figure makes one claim, in six figures: 1 = where and how sites respond (A subject spread, box + dots, was 1A; B each electrode's high-gamma Cohen's d on a glass brain, blue-white-red, `site_power.png`; C each electrode's shared moment, `site_shared.png`); 2 = variance shares (A power, was 1B; B latency, was 2A); 3 = the moment within a region (A was 2B, B was 2D); 4 = between regions (A was 2C; B planned: coupling of single-event high-gamma responses between regions against their latency difference, as Pinheiro-Chagas et al. 2024 Fig. 6, amplitude across events, the counterpart of phase coupling); 5 = persistence (was 3); 6 = memory (was 4). Shared moment (`plot_study_figure.shared_moment`, from `trials.csv`, cached to `results/study/shared_moment.csv`): per electrode-session, r across events between its high-gamma power and the mean of its region's electrodes on other leads (no shared bipolar contacts), serial-position and list means out within electrode-session as the noise ceilings; Fisher z mean over sessions. Result: 23,428 electrodes; positive almost everywhere, highest in lateral temporal and frontal cortex; sites without an average response share as much as responsive ones (median r 0.07-0.18 vs 0.03-0.19 by region). Increasing / decreasing shares for the text: `plot_latency.responsive(p, "less")` is the mirror one-sided test (FDR within session), so the increase set stays the responsive set of Figs. 3-6; a pair's direction is the one it has in more than half its sessions (`electrodes.csv` `direction` column). `plot_study_figure.glass_brain` draws the coverage map and both heatmaps (per-pair colours; `outside_brain` holds the brain-mask check). Snakefile: new rule `sites` (after `variance`, whose trials.csv it reads); `timing` no longer waits for the variance fits (it reads none of their tables); PROPOSAL map and code comments renumbered. Text numbers updated to the 2026-12-01 run (3A 30-98 ms; 4A temporal and parietal 27-30 ms, occipital 32 ms; 3B frontal and parietal 16-23 ms; 6A word effects; 6B power +0.07 to +0.17).
- 2026-12-02: Fig. 1B / 2A show the share uncertainty in the bars: each segment border (a cumulative share) gets a shaded 95% CI from `components_cov.csv` (summed covariances of the terms left of it); no separate CI panel, which would repeat 1B. Fits without `components_cov.csv` draw no bands. Overnight chain: recompute (1009 sessions), 1A, S1A, timing (2B-D, 3A-B, 4A, S2-S3) and recall (4B, 4.3 h) done by 06:19; the 18 variance fits on every electrode (power up to 4.2M rows per region, ~8 GB each) run in three fixed queues (one per band), estimated to end ~Friday.
- 2026-12-03: random electrode halves checked on 200 splits for every figure that uses them (3A held-out latency, 3B held-out power, 4A occipital-sorted; `plot_timing.py --seeds 200`, 6 min pass). Splits after the first keep only each electrode's summed curve per condition (`seed_sums`, ~1 GB for 200 splits); outputs `held_out_seeds.csv` (per split) and `held_out_seed_mean.csv` (each subject's lag averaged over splits, then BH over regions). Split 0 (plotted) unchanged; all other timing tables byte-identical. Averaged over splits (95% range of single splits): 3A occipital 30 (27-32), temporal 63, limbic 50, parietal 82, frontal 95 ms (q < .05 in every split); 3B frontal -15.7 (q < .05 in 95% of splits), parietal -20.5 (100%), temporal -7.3 (negative in every split, q < .05 in 2%), occipital -0.2, limbic -1.7; 4A occipital 32, temporal 26, parietal 26 (q < .05 in >= 99%), frontal 10 (2-17; positive in 99%, q < .05 in 15%), limbic 12 (11%), hippocampus 21 (25%).
- 2026-12-03: one analysis window, the word-on window of the config (`fc.PREPOST_SPEC`, 0-600 ms): the latency search (`plot_latency.PEAK_WIN_MS`, was 0-800) and the cross-correlation (`xcorr_latency`, was 0-800) use it (waveforms still drawn to 1000 ms). S2 draws subregions with >= 20 subjects (`S2_MIN_SUBJECTS`, descriptive; tests keep 30): adds superior frontal, postcentral, inferior parietal, angular; S2 taller so the legends clear the curves. 3B sorts events by the peak (within the window) of the other half's average curve (was its window-mean power). Fig. 1C = held-out waveforms (`plot_timing.py` splits `shared` / `shared_resp`, every electrode with a region): events split at the session median of the event power of the region's electrodes on other leads (no shared contacts; no task means removed), curves at non-responsive electrodes with the ISI before the word (`shared_waveforms.png`, `shared_power_stats.csv`); the r map (`plot_study_figure.shared_moment`, `site_shared.png`, `results/study/shared_moment.csv`) is removed. Proposal Figs. 3 and 4 merged into one figure on delay (3A within-region, 3B size, 3C occipital delay passed on, 3D planned synchrony timing); old 5 -> 4, 6 -> 5 (Snakefile, comments). Results (200 splits; power contrasts unchanged): 1C strong - weak at non-responsive electrodes +0.11 to +0.17 d (all q < .001; responsive +0.07 to +0.28), about a third of it already in the ISI; 3A occipital 30, temporal 54, limbic 55, parietal 72, frontal 82 ms (all q < .001, every split); 3B no region (|lag| <= 10 ms; parietal q < .05 in 10% of splits): the earlier frontal / parietal effect (-16 / -23 ms) came with the window-mean sort; 3C occipital 30, temporal 27 (q < .001), limbic 23 (q = .023), parietal 21 (q = .009), frontal 5, hippocampus 15 n.s.; 5A latency rare - frequent 12-24 ms in every region but hippocampus, long - short frontal 17 ms only (temporal and hippocampus n.s.). 2B latency shares and the 5B recall model still use the 0-800 ms latency (rerun pending).
- 2026-12-03: Fig. 3B (large - small events) removed: with the peak sort no region differs, so the panel makes no point; the Aim 1 text keeps one clause (events with a larger peak come no earlier; `power_latency_stats.csv` still written, `power_latency.png` and its plot code removed). Fig. 3 = A within-region delay, B occipital delay passed on (was C), C planned synchrony timing (was D). In 3A, early events are sharper, not larger: occipital early - late peak +0.43, window power -0.03, half-height width -44 ms; parietal +0.12, -0.03, -19 ms; other regions about equal.
- 2026-12-03: Fig. 2 = one figure, high-gamma power (A) and latency (B) side by side with one legend (`variance_components.png`, replaces `variance_components_power.png` / `_latency.png`); alpha is still fitted (supplement, ISI) but no longer drawn. Aim 1 event share now high gamma only (6-15%). Fig. 3C pilot (`plot_epoch_network.py --timing`, `sync_timing.png` / `.csv`): high-gamma AEC-c change (word on - word off) per region pair (hemispheres apart, >= 100 subjects: 63 pairs) and 200 ms epoch ending by 600 ms, BH over pairs x epochs: q < .05 only within left and right occipital at 0-200 ms (t = 4.2) and left limbic - right frontal at 200-400 ms (t = 3.6); mean t over pairs falls from 0.5 (0-200 ms) to -0.07 (400-600 ms). Not in the proposal yet.
- 2026-12-03: 3A single-event peak test (`plot_timing.py` rows gain `peak`, the mean over events of each event's own maximum within the word-on window; `held_out_peak_stats.csv`): early - late -0.06 to -0.10 d outside occipital (n.s., q >= .15), occipital -0.003; single early events are not taller, so the taller early average curve comes from tighter timing. Response-type pilot (`plot_study_figure.response_types`, k-means on peak-scaled 0-600 ms average curves of 2,689 responsive electrodes): k = 2 at silhouette 0.97 was one outlier (negative peak); without the weakest 5% of curves silhouette 0.26 (k = 2) falling to 0.15 (k = 6), i.e. a continuum, no discrete types. Not in the proposal.
- 2026-12-03: Fig. 1C = responsive electrodes sorted by latency within each region (as Pinheiro-Chagas et al. 2024 Fig. 5b): each electrode's average high-gamma curve (all events, sessions averaged) over its own peak within the word-on window (`plot_timing.py`, `sorted_sites.png`); replaces the strong / weak held-out waveforms (splits `shared` / `shared_resp`, `shared_waveforms.png`, `shared_power_stats.csv` removed) and the k-means pilot (`plot_study_figure.response_types` removed: no discrete types). Fig. 3C = event-by-event coupling between responsive electrodes of different regions on different leads (>= 20 shared events), as Pinheiro-Chagas et al. 2024 Fig. 6: per lag (+/- 200 ms, both curves within the word-on window) r across time of the same event minus the exact mean over pairs of different events (their trial-order shuffle), peak over lags; against the electrodes' mean-latency difference (25 ms bins, mean per subject; per-subject slope, t vs 0) -> `coupling_pairs.csv`, `coupling_stats.csv`, `coupling_latency.png`. Replaces the planned AEC-c panel. Results: 11,358 pairs, 203 subjects; coupling 0.0445 (0-25 ms latency difference) to 0.038 (>= 150 ms), per-subject slope -0.0047 r per 100 ms (t = -3.86, p = .0002, 163 subjects with >= 5 pairs); the lag of the coupling peak does not follow the latency difference (Spearman 0.03). 1C latency 10th-90th percentile: occipital 108-232 ms, temporal 78-342, parietal 82-350, frontal 100-384, limbic 36-360, hippocampus 76-456. Proposal Fig. 1C and 3C, Aim 1 text and captions updated.
- 2026-12-03: Fig. 1C = one box + dots panel of each responsive electrode's mean latency per region (`fc.box_dots`, `site_latency.png`; replaces the six sorted-site heatmaps `sorted_sites.png`): occipital median 151 ms, tight; other regions spread over ~100-400 ms. Removed as no longer used by the proposal: the large / small (`held_pow`) split and its stats (`power_latency_stats.csv`; the Aim 1 clause on it is gone) and the single-event peak check (`peak` column, `held_out_peak_stats.csv`; result kept in the entry above). Aim 1 Preliminary rewritten shorter.
- 2026-12-03: Fig. 1 = two rows: A high-gamma power per subject (`fc.roi_panel` on plot_boxplots' high-gamma table; alpha no longer in Fig. 1) and B the responsive electrodes' mean latency per region as violins, one figure (`plot_timing.py`, `regions_power_latency.png`; replaces `figS1_power_subjects` and `site_latency.png`; Snakefile `timing` now needs `power`); C the site map (was B). Fig. 3C renamed connectivity (`connectivity()`, `connectivity_pairs.csv`, `connectivity_stats.csv`, `connectivity_latency.png`) and computed at zero lag only (no search over lags): 0.018 at 0-25 ms latency difference to 0.008 at >= 150 ms, per-subject slope -0.0052 r per 100 ms (t = -3.03, p = .003, 163 subjects). Aim 1 text and captions updated.
- 2026-12-03: the word-on contrast is labelled "Δ word" everywhere (figure axes of 1A and 1C, proposal captions, the responsive-electrode definition in the Approach), not "word / event vs. ISI". Aim 1 no longer compares the connectivity result to arithmetic; Pinheiro-Chagas et al. 2024 is cited in the 3C caption as the source of the method.
- 2026-12-03: Fig. 3A (within-region held-out delay) moved to the Supplement (`fig:within`, S3; offset alignment is S4): Fig. 2B's event share already makes the point and the occipital line of the propagation panel is its within-region value. Fig. 3 = A occipital delay passed on, B connectivity. Connectivity fit per subject is now r ~ latency difference + MNI distance (`fc.pair_xyz_lead`, which also gives the lead; the label regex is gone): 11,687 pairs, 216 subjects; latency difference -0.0058 r per 100 ms (t = -2.91, p = .004, 173 subjects), distance -0.0027 per 10 mm (p = .08); latency difference and distance r = 0.08. Panel letters drawn inside figures (1A-B, 2A-B) use the proposal's \panel font (bold Computer Modern, \Large at 11 pt).
- 2026-12-03: every proposal caption cut to its main point plus one short phrase per panel; method details live in the Approach (which now states once that error bars and bands are SEM across subjects). Table S1 caption drops the median-length share and the length-frequency overlap (numbers in the 2026-11-27 entry). 11 pages.
- 2026-12-03: Fig. 5 = the recall model with the four predictors (event power, latency, ISI length, previous event; `brain` fit, word identity and task held fixed by the item and task terms; `recall_model_figure` plots it): power +0.07 to +0.17 and latency +0.04 to +0.08 log-odds per SD in every region (q < .01), previous event in occipital and temporal (q < .05), ISI length nothing. The word contrasts move to Supplement S5 (`fig:words`) as a positive control (the measure picks up word effects); the `word` fit (+ length and frequency, |b| <= 0.03, n.s.) stays a check in `recall_model_stats.csv`. Aim 3 rewritten; Table S1 points to S5 / Fig. 5.
- 2026-12-03: paper draft 2 (`paper/draft2.tex`, 10 pages; `draft.tex` kept): draft 1's journal preamble, Fig. 1 (task, coverage, example electrode; the example no longer marks a half-max latency, `plot_study_figure.example`), cohort, preprocessing (notch now 60 / 120 Hz only) and localization text; new abstract, introduction (word-onset response, timing of word processing, what sets a single response, present study) and Discussion from the proposal's gap and aims; Methods for the current analyses (events and window, power and response units, responsive electrodes, cross-correlation latency, variance model, held-out splits, event-by-event connectivity, previous event, recall model, statistics); Results 1-5 = proposal Figs. 1-5 (paper Figs. 2-6) and Supplement S1-S5 + Table S1, figures read from `proposal/img`. Dropped from draft 1: spectral profiles, alpha in the main results, synchrony and the time-resolved network, the latency mixed model, the anticipation peak, the time-resolved recall classifiers and the reliability figure.
- 2026-12-04: recall-model wording: "controlling for the word and the task" (was "held fixed"); random intercepts estimate each subject's, word's and position's baseline with shrinkage, so the task terms are accounted for rather than held exactly constant (proposal Fig. 5 caption and Aim 3, draft2, `plot_variance_structure.py` docstring). Every-electrode variance fits done (18); occipital high-gamma (1|region) share 85% is a failed fit (subregion means 0.09-0.69 d), refit pending.
- 2026-12-08: every analysis on random electrode halves uses the mean over 200 splits (`N_SPLITS`, `plot_variance_structure.py`): the within-region and occipital-sorted lags (4A-B) and the previous-word lag are averaged per electrode over the splits before the subject-level test (was split 0 tested, the others only summarised in `held_out_seeds.csv`, now dropped); the 4A and 5D waveforms and the 5D gap test average each electrode's condition curves over the splits (was split 0); Fig. 6B reliabilities average each session x region's split-half r over the splits (was one split). The splits are a repeated partition of the same electrodes, not a resample, so averaging removes the dependence on one random split while the test stays across subjects. `plot_timing.py --seeds` defaults to it (the Snakefile flag dropped).
- 2026-12-08: Fig. 2A as violins with a median line, as 2B (was box + subject dots; `fc.roi_panel` and its helpers deleted); stars from `roi_power_word_on_high_gamma_stats.csv`. Fig. 4 panels sized to one printed height and about equal widths (A 0.32, B 0.33, C 0.31 of the text width; B with a two-line y label and taller, C wider and shorter, legend upper right); 4A in blue (early) and red (late), as the other splits. `plot_study_figure.py` writes `results/study/site_counts.csv` (cohort subjects, sessions and electrodes; per lobe and overall the electrodes with a lobe and the increasing / decreasing counts and shares), rebuilds its electrode table every run (the `--refresh` cache dropped); `plot_timing.py` writes `electrode_latency_stats.csv` (per-lobe 10th / 50th / 90th percentile latency, 2B text). draft2: the outlier sentence removed, split averaging stated in Methods, the anticipation caveat added to the Discussion.
- 2026-12-08: Fig. 4A is one waveform panel again ("Occipital, by latency at the other half": early vs. late events at the held-out electrodes, legend their mean latency), replacing the per-region lag dots, which did not show what was split and what was measured; the per-region lags stay in `held_out_lag_stats.csv` (text). Fig. 5D right panel in ms from word onset (0-300 ms): the high - low difference after onset (solid) and the difference the same distance before the late-ISI window (-400 to -700 ms) mirrored onto those times (dashed, "Baseline": the fade without a word); a bar marks the tested 100-300 ms. `plot_timing.py --from-pkl` replots from `curves.pkl`, which every run saves (read only when asked, so no stale reuse by default); a full run takes ~30 min.
- 2026-12-08: Fig. 5A titled "Occipital, by ISI length", as 5D's "Frontal, by late-ISI power".
- 2026-12-08: Fig. 6 recall model: late-ISI power (-300 to -100 ms, after the previous word's offset tail; the Fig. 5C window) replaces ISI length as a predictor: ISI length is set by the task, while the late ISI measures the brain's state just before the word, the quantity Figs. 5C-D show carries into the response. One helper (`plot_variance_structure.late_isi_power`, `LATE_ISI_MS`) feeds both the recall model and plot_timing; its split-half reliability joins Fig. 6B and corrects its coefficient as for power and latency. The ISI-length column (`blank_z`, `task_columns`) is dropped (no other analysis read it). Previous outputs kept in `<scratch>/recall_isi_length_2026-12-08/`. Result (brain model, corrected): late-ISI power predicts recall in no region (-0.03 to +0.02 log-odds per SD, all q > .25; reliability 0.35-0.59); power +0.09 to +0.20 and latency +0.06 to +0.17 (q < .01 in frontal, temporal, occipital, limbic) and the previous event (occipital, temporal) as with ISI length. draft2 and proposal text updated: the late-ISI power adds nothing once the response is known. The recall stage writes the base recall rate (26.4%) and each coefficient as a recall probability one SD above it (`base_rate`, `recall_measured`, `recall_corrected` in `recall_model_stats.csv`; frontal power 29.5% measured, 30.4% corrected), so the text's "26.4% to up to 29.5%" comes from the pipeline.
- 2026-12-08: Fig. 4 reordered as the story runs: A within-region shared delay (lag at the other half of the region, mean +- SEM dots; was the six-panel waveform figure S3, now dropped), B occipital delay passed on (was 4A), C connectivity vs. latency difference (was 4B) with a dashed line at distance held fixed (r minus the subject's distance slope times the pair's distance from the subject's mean), so the corrected result the text reports is shown. Supplementary figures renumbered (S3 offset alignment, S4 word contrasts). Fig. 5D right panel: the high - low gap after the late-ISI window (word) and at the same distance before it (no word, dashed) replaces the previous words' waveforms; their gap over the word-on window is saved as `prev_word` in `state_gap_stats.csv` (text).
- 2026-12-09: Fig. 6B labelled "Split-half reliability" (figure, captions, recall Methods), to set it apart from the test-retest r of Fig. S1A. Fig. 6 AUC declined (TODO.md, Recall decoding: reasons and how to add it).
- 2026-12-16: mixed_models.R variance: fits ordered largest first (rows per lobe x measure) and handed out one at a time (mc.preschedule = FALSE). The 2026-12-14 run took 31 h because round-robin prescheduling put temporal power (18 h) on a worker after 12.6 h of other fits; total fit time is 73 CPU-h over 3 workers, so ~25 h is the floor at 3. Results unchanged.
- 2026-12-16: draft2 reframed around one candidate event-level state with three facets (timing across regions, power vs pre-word activity, recall), wording only: title "Single-word neural responses carry an event-level state with timing shared across regions that predicts recall", abstract, Introduction (ongoing-activity literature, Arieli 1996 and Fox 2006 in extra.bib; Woolnough 2020; what is new; retrospective framing), present study, Results headers, Discussion (state, then timing / power / recall paragraphs; closed-loop readout bounded; discovery vs confirmation; plain-language payoff). Causal verbs (inherits, sets, shapes, depends, carried forward, erased, passed on) and "size" replaced. Results 2 separates the event-level share of power (8-23% outside occipital, CI excluding 0) from the electrode-unique residual, which includes noise, and adds latency's event share (2-7%); Methods and Results 5 tie the region-mean response to the state. Methods: the event screen's revision, the late-ISI window chosen after Fig. S4, label recovery incl. the nearest-neighbour fallback, software, retrospective statement in Statistics; cohort 177 female / 185 male (plot_study_figure counts_table from the OpenNeuro participants files -> site_counts.csv). The every-electrode variance fit was already in Fig. 3 (since the 12-01 change); TODO and Limitations bullet removed. Limitations: retrospective, model-based share CIs, scope (epilepsy, drugs, clinical placement, English-only word analyses), label fallback. Data and code availability (OpenNeuro ds004789, ds004809, ds004865; github.com/pennmem/word_onset_analysis). Fig. S1 waveforms drawn to 800 ms (a late temporal spike past it; outside every tested window). Statistical structure unchanged (BH over regions per analysis); the primary-outcome idea is in TODO.md.
- 2026-12-16: Fig. 5D printed as tall as 5C beside it (6.5 x 4.3 in), and its waveforms drawn only to 600 ms, so the y range follows the shown curves (frontal late spikes past 600 ms had stretched it to 2.3); replotted from curves.pkl, state_gap_stats.csv unchanged. plot_variance_structure docstring: the screen is on window power, not the whole-clip peak.
- 2026-12-15: real-data plot stages rerun with the screen fix (both windows screened alike) and the 12-11/12-14 code (snakemake paper, 31 h; variance fits 22-1096 min; Snakefile calls tectonic by full path, not on snakemake's PATH). Pre-run results in <scratch>/backup_prescreenfix_2026-12-10 (+ after_2026-12-11/). Changed claims: Δ word outside occipital is now slightly positive in temporal, parietal, limbic and hippocampus (+0.02 to +0.04) and -0.01 in frontal (was -0.01 to -0.04), occipital d 0.36 (0.32); the occipital delay now reappears in frontal cortex too (14 ms, q = .016; was n.s.), hippocampus still n.s.; 5D frontal gap 0.13 vs 0.17 before, q = .042 (was 0.12 vs 0.18, q = .011), other regions q >= .31, previous words now also differ in occipital (0.02); the previous event adds to recall in frontal cortex too (q = .036). Cohort 362 subjects, 1014 sessions (site_counts.csv; was 361 / 1007). Other numbers updated in draft2 from the stats CSVs: latencies, variance shares (residual 55-88%, event 9-23% outside occipital, occipital electrode 22%, latency site terms 37-59%), within-region lags (32; 50-82 ms, hippocampus now tested), connectivity (11,768 pairs, -0.0047 per 100 ms, t = -2.5, p = .013, 175 subjects; r(dlat, dist) = 0.06), long - short ISI +0.031, carry-over, 5C, recall (power +0.05 to +0.15, latency +0.04 to +0.06; 26.4% -> 29.3%), reliabilities, word-frequency latency 11-28 ms. Abstract, Fig. 4 caption and Discussion add frontal to the regions the delay reaches.
- 2026-12-14: Fig. 6B shows each recall predictor's reliability: the split-half r stepped up to all the region's electrodes, 2r/(1+r) (Spearman 1910, Brown 1910; SEM by the delta method), because the model's predictor is the mean over all of them, and B is there to read A's coefficients (12-08 data: power 0.37-0.62, latency 0.15-0.36, late ISI 0.35-0.59). The coefficients in A stay as measured (no correction). recall_reliability.csv gains rel / rel_sem again; plot_sim_summary reads rel. draft2: recall Methods (the step-up and why), Fig. 6 caption, Results 5 numbers, held-out-splits sentence; Spearman_1910 and Brown_1910 in extra.bib. Fig. 6 re-rendered from the 12-08 tables.
- 2026-12-11: Fig. 5B printed at 0.56 text width (7.6 x 3.2 in, legible 6.5 * 0.6) to fill the row beside 5A.
- 2026-12-11: `fc.roi_dot_panel` stacks significance stars vertically (one star wide): neighbouring region dots sit ~0.08 in apart at print size, narrower than '***', so the stars overlapped in 5C and 6A. The region legend moved from 5C to the side of 5B. Paper panels re-rendered from the 12-08 tables (5B, S2 via plot_timing --from-pkl into the scratchpad; 5C, 6 via --recall --from-csv).
- 2026-12-11: Figs. 5C and 6 plot measured values; the measurement-noise correction (division by sqrt(reliability)) and the Spearman-Brown step-up are gone. Reason: every result holds as measured, and the reliabilities are kept to read the coefficients (Fig. 6B now plots the split-half r itself: power 0.23-0.45, latency 0.08-0.22, late ISI 0.21-0.42). Code: state_figure, recall_model_figure and recall_reliability lose the correction (recall_model_stats.csv: recall_per_sd replaces recall_measured / recall_corrected; recall_reliability.csv keeps r_half, sem_half); plot_sim_summary reads est/se and r_half. draft2: Results 4 and 5 measured numbers (5C late ISI -> power 0.06-0.12, -> latency -0.016 to +0.008; recall power +0.07 to +0.15, latency +0.03 to +0.06), Fig. 5 and 6 captions, Discussion ("most in frontal and parietal cortex"; temporal is as low as occipital when measured). Methods now give the formulas behind plotted values: pooled SD and Cohen's d units, the cross-correlation latency, connectivity C_ab, the least-squares slope, the partial correlation.
- 2026-12-11: 4C without the distance term: per subject the slope of connectivity on latency difference alone, t vs 0 (12-08 pairs: -0.0045 per 100 ms, t = -2.6, p = .011, 173 subjects; with distance it was -0.006, p = .004); the dashed distance-held-fixed line is gone. Reason: latency difference and distance are barely correlated across pairs (r = 0.08, r_dlat_dist), so distance cannot stand in for timing, and the simpler test is easier to state. connectivity_stats.csv drops the per_10mm columns. draft2: title "Each word's neural response inherits brain state and shares timing across regions"; abstract and "present study" realigned to the event-level story (why the average is spread; timing shared across regions; state carried forward in time; recall); 4C Results, caption and Methods.
- 2026-12-11: draft2 title "The neural response to each word carries forward brain state and shares its timing across regions" (the paper's two event-level threads: timing across regions, Fig. 4; state across time, Fig. 5). Results 2 opens with why the average is spread out. New citations: Coon_2016 (added to proposal/extra.bib) (Intro, single-event onsets across regions in a sensorimotor task; Discussion, alpha phase shifts timing vs. pre-word HG power sets size only) and Truccolo_2002 (already in refs.bib; Discussion, shared event-to-event variability appears as connectivity: 4C read as shared event-level timing).
- 2026-12-11: draft2 first author "Juee K. Naik" (J.K.N. in Author contributions).
- 2026-12-11: Fig. 5 layout: A printed at 0.40 text width (plot_timing WAVES 5A legible width 6.5 * 0.4), C at 0.47 (state_figure 5.6 x 4.0 in, legible 6.5 * 0.47; panel titles Power / Latency) so C's dots and stars have room. 5A for the paper re-rendered from the 12-08 curves.pkl (--from-pkl into the scratchpad; `collected[:5]` reads pickles that still hold 5C's state).
- 2026-12-11: Fig. 5C moved from plot_timing (per electrode, power only) to plot_variance_structure --recall (`state_figure`): per session x region on the recall model's region means (recall_model.csv), partial r of power and of latency with late-ISI power | the previous event's same measure, and vice versa; serial-position means out; sessions -> subject x region; mean and SEM over sqrt(reliability of both variables) (recall_reliability.csv), measured values kept as *_measured. Reason: the size/timing comparison needs both measures on one unit and one noise correction, which the recall stage already has. Outputs: results/recall/state_{isi,prev}_{event_power,latency}_stats.csv, figures/recall/prestimulus_state.png (config paper_figures updated). Real data (12-08 tables, before the screen fix): late ISI -> power 0.11-0.21, -> latency -0.04 to +0.02 (q >= .09); previous -> power 0.05-0.14, -> latency 0.02-0.08 (q = .03 frontal, temporal). plot_timing drops the state loop, `partial_r` and MIN_STATE_EVENTS (curves.pkl no longer holds `state`); plot_sim_summary reads the new CSVs. draft2: Methods, Results 4, Fig. 5 caption; abstract and Discussion say timing "largely" resets. S1B (alpha vs high gamma) removed from config paper_figures.
- 2026-12-11: draft2 supplementary figures in order of first citation: S1 subregions (Results 1), S2 word length and frequency (now also cited in Results 2, where the word's share of variance is reported), S3 site test-retest (Results 2), S4 offset alignment (Results 4). The alpha vs high-gamma panel left S3: alpha is not in the Results (kept as an idea in TODO.md). Results 5 heading: "The response predicts recall beyond the word" (the recall model controls for word identity but does not compare its effect with the response's).
- 2026-12-10: draft2 title and abstract softened on the word's role: title "Ongoing brain state shapes single neural responses to studied words" (was "Brain state, not the word, sets the neural response to a word"); the variance sentence names its scope (single-electrode high-gamma responses); the last sentence says the state shapes much of each response beyond the word, and that word information may be carried in patterns across electrodes that single-electrode power does not capture. The abstract was rewritten as one narrative (approach, where sites respond, what the response varies with, how that state carries over, recall), with fewer numbers. Title: "Ongoing brain state shapes the neural response to each studied word". The variance sentence no longer calls the shared part the largest structured part for latency (stable electrode differences dominate latency, 15-41%, and occipital power, 25%); Fig. 3 caption and Results say "outside occipital cortex". The abstract ends on memory depending on the state of the brain that receives the word; the pattern-information caveat moved to Limitations.
- 2026-12-10: 4C: `connectivity_stats.csv` gains `r_dlat_dist` (latency difference vs MNI distance across pairs), cited in the Results (r = 0.08 in the 12-08 run; refreshed by the next real run). Null check: in hg_null the word-on envelope sits flat +0.03-0.05% above word off at every time point (no ramp at the clip edges), d = +0.0019 over 43,208 channels: a constant offset far below the real effects; the sync_equal value (+0.009) is noisier than its channel SE (a session's channels share the envelope). The old simulation site outputs (study/) were deleted.
- 2026-12-10: draft2: Riley D. DeHaan second author; new Author contributions subsection (J.N. and M.J.K. designed the study; R.D.D. advised on its direction; M.J.K. supervised).
- 2026-12-10: plot_timing processes sessions in parallel (`--workers`, default all cores; Snakefile timing: 10 threads, one timing job at a time): the per-session work moved from `collect` into `session_curves`, run in a process pool (shared electrode templates sent once per worker) and merged in file order; serial, the latency plant's timing took ~17 h. The random electrode halves now come from each session's own stream (seed, session file) instead of one stream across sessions in order, so results do not depend on session order or the number of workers; the halves drawn differ from before (results average 200 splits, so numbers move within split noise). 4C runs only with >= 2 subjects of >= 5 pairs (the null has a few stray pairs).
- 2026-12-10: simulations: null (hg_null, Gaussian power), equal (sync_equal: the same signal before and after the word with long-tailed power, as real high gamma: the strict pre/post bias test, which caught the one-sided screen), latency plant (hg_latency: the same onset on every event, high gain so timing is exact where planted), power plant (strong). Simulations skip the sites stage (brain maps 2C-D, coverage, example electrode). plot_sim_summary.py draws one composite per paper figure (a column per simulation, current figure panels) into figures/simulations/composite/, from whatever stages have run.
- 2026-12-10: the per-electrode outlier screen (event_mask) drops word-on events only; word-off events are never screened, so with heavy-tailed power it lowers Δ word. Planted simulation, non-frontal regions: -0.142 d screened, +0.003 unscreened; real data (60 sessions): -0.02 to -0.08 d in every region (hippocampus, limbic and temporal turn from slightly negative to slightly positive). The screen entered on 2026-11-06 (17b3889), after the earlier simulations. Fixed: `event_mask` now screens log power of both bands in both windows (equal lengths, same measure), and `screened` sets a dropped event to NaN in both windows, so every word-off mean (Δ word, curves, late ISI, pooled SD) is over the same events as word on. The response-curve criterion was dropped: smoothed and 0-1000 ms in word on vs. 600 ms in word off, it cannot be applied alike (mirrored, it raised the planted simulation's non-frontal Δ word to +0.36). Check (planted, 25 sessions): frontal 1.62, other regions -0.003 to +0.010; null -0.007 to +0.011; real (60 sessions) within 0.01 d of no screen, 0.2-0.7% of events dropped (was 0.8-4.5%). The site maps use compute.py's Cohen's d over all events (unscreened in both windows) and are unchanged. Pre-fix results backed up to <scratch>/backup_prescreenfix_2026-12-10.
- 2026-12-10: plot_study_figure's example latency lookup drops duplicate (subject, label) rows: a label can sit in two regions across sessions (R1247P RD3-RD4, hg_latency simulation, where every electrode is responsive); the real latency table has none. Simulation timing results: hg_latency (fixed onsets, no event-to-event timing) gives lags of 0.4 ms or less in every region (real data 19-81 ms), so the lag method has no bias; sync_equal (one envelope planted in all regions) gives +63 to +119 ms, detecting the planted shared timing; strong's previous-word carryover appears only in frontal, where its state is planted (0.11).
- 2026-12-09: plot_timing skips the latency-split outputs (4B, the lag CSVs, 5D panels, 4C) when a simulation has none (hg_null: almost no responsive electrodes), instead of failing; a duplicate print of the 4B stats dropped.
- 2026-12-08: real timing rerun with the 200-split averaging (screen as before): draft2 and proposal numbers updated from its stats CSVs. Within-region lag 29 ms occipital, 47-81 ms elsewhere (hippocampus under 30 subjects, untested); occipital delay passed on 32 ms, temporal 26 (q < .001), limbic 23 (q = .002), parietal 19 (q < .001), frontal 11 (q = .07) and hippocampus 16 (q = .11) not reliably; previous-word lag |lag| <= 5 ms (was <= 3), all q > .7; 5D frontal gap 0.12 vs. 0.18 before (q = .011, was 0.17, q = .031), other regions q >= .13; previous words differ in frontal 0.03, temporal 0.02 (now q = .049), parietal 0.05, elsewhere q >= .07. Connectivity, ISI and partial-correlation numbers unchanged.
- 2026-12-08: draft2: Supplementary Table S1 lists the anatomical labels in each region (from region_to_burke_lobe.csv; subcortical labels not analyzed); the recall Methods state the FDR family (regions, per predictor); abstract uses the "carries forward" wording; DeHaan (2026) dissertation year.
- 2026-12-08: Fig. 5D gap test (`plot_timing.py`, `state_gap_stats.csv`): the high - low late-ISI gap 100-300 ms after the late-ISI window vs. the same distance before it (-700 to -500 ms), per electrode -> subject x region, t vs 0 and BH over regions. A fluctuating state's gap fades equally forward and backward in time, so the before side estimates the gap with no word: after < before means the word erases the state (interaction); after = before means it adds to it. Text numbers from a later one-seed run (frontal 0.171 -> 0.120, change -0.051, q = .031; others q >= .12; previous words 0.04 frontal, 0.05 parietal, q <= .002). First One-seed run (`figures/timing_gap`): frontal gap 0.171 before vs. 0.121 after (change -0.051 +- 0.018, q = .035, 107 subjects); temporal -0.039 (q = .11), parietal, occipital, limbic |change| <= 0.02 (q >= .59); hippocampus below the subject floor.
- 2026-12-08: Fig. 5 wording: the response "carries forward" the activity just before the word (title, Methods, Results), not "is predicted by" it: the partial r is a correlation with no held-out prediction, and 5D shows much of it is the pre-word level carried into the response window.
- 2026-12-08: pipeline reduced to what the paper uses. `compute.py` computes alpha and high-gamma power only (alpha ciPLV, high-gamma AEC-c and the multitaper spectrum dropped: no paper figure reads them; clip loading moved to `fc.load_prepost`; high-gamma and alpha pickles identical on a test session, ~23 s per session); unread pickle keys dropped (no VERSION change, cached pickles stay valid). Deleted: `match_events.py` (its recall flag moved into `load_events.py`; events identical on 12 sessions), `exclusion_log.py` and `results/exclusion_counts/`, `ptsa_patches.py` (no removed numpy alias left in ptsa / bidsreader), `plot_simulation.sh`, `run_project.sh`, the variance stage's single-subject fits, SME figure, prevalence table, noise ceilings, alpha carry-over and duplicate coupling test, `plot_timing.py`'s ISI-design check, `--from-pkl` cache and ISI histogram, `plot_boxplots.py`'s synchrony, alpha and change-dB tables and figures, and dead helpers / config keys (synchrony, hemisphere-split ROIs, time bins, overlap masks, unrecoverable-sessions list). Table S1's ISI range and short / long means are printed by `plot_timing.py`.
- 2026-12-08: one entry point: the Snakefile runs compute (`run_streamed.sh`, every tag in one pass over the batches, resumable per tag via `stream_done_<tag>.txt`) and every plot stage per tag (real + simulations, `{tag}` wildcard), then `paper` (copies `config.yaml paper_figures` into `paper/img/`, compiles draft2) and `simulations` (composites). Cores and per-rule threads in `profiles/default/config.yaml` (10 cores; compute 6 workers; R fits 3 each). The whole-cohort `prepare_sessions` rule was dropped (its data check would have downloaded every session at once; `run_streamed.sh` does it per batch). `plot_variance_structure.py` refits on every run (`--from-csv` replots); the reuse of existing fit files would have kept stale fits after upstream changes. Timing stage runs 200 random electrode halves (`held_out_seeds.csv`), as the Methods state.
- 2026-12-08: simulations: `hg_latency` back as the response null (every lobe responds at a known onset, the same on every event), because the responsive-electrode analyses (Figs. 3-6) have almost no electrodes in the noise-only null (0.03% responsive) or the equal simulation (1.3%). Equal (`sync_equal`): a 10 Hz oscillation with random phases plus a high-gamma envelope shared within each lobe, the same before and after onset (the phase-coupling process planted only ciPLV). Strong: frontal high-gamma gain, recall gain and shared envelope (no phase coupling). Equal and strong recomputed.
- 2026-12-08: five sessions back in the cohort (R1060M FR1 1, R1061T FR1 3, R1121M FR1 6, R1293P catFR1 1, R1475J catFR1 0); their exclusion reason ('aec_triggers_pathology_channels') came from the dropped AEC-c analysis. Previous list kept as `<scratch>/excluded_sessions_2026-12-08_aec.csv`.
- 2026-12-07: simulations are now one bias check per paper analysis: null (`hg_null`), equal (`sync_equal`) and strong (`strong`, planted frontal effect 200-600 ms + recall gain), full cohort, through the paper's own plot stages (`plot_simulation.sh`: power, variability, timing, sites, variance model on 5 random electrodes per subject and region, recall model). `plot_sim_summary.py` draws one composite per analysis (sites, variance, timing, previous event, recall), null / equal / strong in columns with the y axis shared per row. Simulations use the real analyses' subject thresholds (the 5-subject floor was for ~20-subject runs). Dropped tags: `hg_latency`, `leak_frontal`, recovery sweeps (and the simulator's leak, onset_ms, line-noise options). Caches recomputed (were single_pass_8, before the 12-01 notch change). `compute.py --subjects` (run_streamed.sh passes the batch): each tag's pass had walked all 1009 sessions, failing on the ~1000 without downloaded EEG (~10 min per tag and batch). Variance model fits only high-gamma power and latency (Fig. 3); the alpha fits fed no figure.
- 2026-12-07: removed the Long et al. 2020 replication (config `longetal_params`, monopolar/CAR loading, Hilbert power mode, `build_roi_power.py`, Snakefile `longetal`, scratch.longetal and figures.longetal) and the analyses no paper figure uses: `plot_spectrum.py`, `plot_epoch_network.py`, `plot_decoding.py`, `plot_reliability.py`, `plot_recovery.py`, `plot_mixed.py` (and `mixed_models.R bands`), draft 1 (`paper/draft.tex`, `draft.md`, its images), and their figures and tables.
- 2026-12-07: Fig. 5 C and D swapped (C partial r, D waveforms): the analysis first, then the high / low illustration of it. Fig. 6 order kept (A main result); its caption points to B for the reliability.
- 2026-12-07: `plot_study_figure.py`: site maps (draft2 2C-D) label L and R above the top view, as the glass brain; coverage (draft2 1B) legend moved below the brains (it overlapped them); example electrode (draft2 1C) marks its cross-correlation latency (dashed, from plot_timing's electrode_latency.csv, as the 2D map; 129 ms), caption updated. Figures synced.
- 2026-12-07: Fig. 5 compacted to two rows (A | B, C | D). 5C frontal only (STATE_LOBES): it has the largest partial r and shows the raised pre-word level; occipital (smallest partial r in 5D, response unchanged) dropped from the panel and text. 5D legend on top in 3 columns; printed widths C 0.55, D 0.43 (draft2 0.511, 0.400; D widened so its stars separate); 5C titles 'Frontal, current word' / 'Frontal, previous word', fc.legible at those widths.
- 2026-12-07: Fig. 5 gains a waveform panel (C; partial r moves to D). `plot_timing.py` splits `state` (events by the session median of late-ISI power, -300 to -100 ms, at the other half of the electrode's region) and `state_prev` (the previous words of those events, same list); `prestimulus_state_waveforms.png`, frontal and occipital (STATE_LOBES: largest partial r, largest response), the word (-700 to 600 ms) and its previous word (0 to 1000 ms). Frontal: the high group starts higher and converges by about 300 ms to nearly the same peak, so much of the late-ISI partial r is the pre-word level carried into the response window (power is relative to the session's mean ISI, not the word's own baseline); occipital response unchanged; previous words barely differ. Wording stays brain state, not anticipation. Proposal and draft2 Fig. 5 captions and text; panel widths 0.7 / 0.62 (proposal) so the figure fits one page, fc.legible at those widths; Snakefile PROPOSAL map.
- 2026-12-07: measurement-noise correction now divides by the square root of the reliability (Spearman's correction for attenuation), not the reliability. Reason: with z-scored predictors the measured slope is the true slope per measured SD times the reliability, but the region's state has SD sqrt(reliability) of the measured SD, so per SD of the state the slope is measured / sqrt(reliability); dividing by the reliability gave log-odds per measured-SD unit of the state and over-corrected the least reliable predictors most (limbic latency 0.43). Now: power +0.08 to +0.20, latency +0.06 to +0.17 (significant regions); q unchanged. Fig. 6A, captions, draft2 Methods and Results, proposal Aim 3 updated.
- 2026-12-07: Fig. 6 shows the corrected estimates (A) with the reliabilities next to them (B, mean +/- SEM over subjects, SEM through Spearman-Brown by the delta method; `rel_sem`). Previous-event power takes the power reliability; ISI length is set by the task (no correction). Region order in `recall_reliability` sorted, so every run draws the same halves (set order changed them; reliabilities moved <= 0.03). Corrected: power +0.11 to +0.27, latency +0.10 to +0.43 (significant regions); reliability power 0.37-0.62, latency 0.15-0.36. Captions and text: corrected first, measured second.
- 2026-12-07: recall model (Fig. 6) corrected for measurement noise. `plot_variance_structure.recall_reliability` (--recall; `recall_reliability.csv`): per session x lobe with >= 2 responsive electrodes, electrodes split into random halves (seed 0), serial-position and list means out, r between the halves' event power and latency; mean over subjects per lobe, Spearman-Brown to the whole region. Reliability: power 0.36-0.62, latency 0.16-0.35. Estimates and SEs divided by it (`est_corrected`, `se_corrected` in `recall_model_stats.csv`; q unchanged): power +0.11 to +0.27, latency (significant regions) +0.10 to +0.41. Reason: the region mean is a noisy estimate of the region's state on that event, which shrinks its coefficient toward zero. Latency from the half's mean curve (region latency) was tested as a more reliable predictor: within 0.01 of the electrode-mean latency in every region, so the predictor stays. Text: proposal Aim 3, draft2 Methods and Results (Spearman 1904 added to extra.bib); caveats in TODO.
- 2026-12-07: overnight refits done. Variance model on the 600 ms latency (all lobes, bobyqa) and occipital high gamma refit with nloptwrap (the 2026-12-04 bobyqa fit put 85% on region): region 3.7%, electrode 25%, subject 7%, residual 51%, close to the 2026-11-14 fit (3.2 / 21 / 8 / 55%); lme4 reports max|grad| 0.68. Recall model rerun on the 600 ms latency: power +0.06 to +0.16 log-odds per SD (all q < .001, unchanged); latency +0.03 to +0.06, now q < .01 in frontal, temporal, occipital and limbic cortex only (parietal 0.021, q = .09; hippocampus -0.005, q = .76; was +0.04 to +0.08 in every region). Text updated (proposal Aim 1 and 3, draft2 abstract and Results): high-gamma residual 51-90%, event 5-16%, occipital electrode 25%, latency subject + subregion + electrode 36-56% (26-43% was from the 2026-11-14 fit). Figs. 3 (variance), 6 (recall, replotted with paper.mplstyle) and S1B synced. Old tables kept as `*_2026-12-04.csv`.
- 2026-12-06: "moment" wording replaced by brain state (proposal and draft2): title "Brain state, not the word"; the electrode x event residual is "unique to an electrode on that event"; the shared part is "a state shared by a region's electrodes on each event"; Aim 2 "Does the shared state persist?", Aim 3 "Does the state matter for memory?"; draft2 Results 2 heading "Most of the response varies from event to event, not with the word". Reason: "moment" is not a defined quantity.
- 2026-12-06: does an event's delay persist to the next word? `plot_timing.py` split `prev_lat` (in SEED_SPLITS): events split at each list's median of the previous word's latency at the other half of the region's responsive electrodes (list median: drift across lists and sessions does not sort; first word of a list skipped); lag of late vs early at the electrode, as S3. 200 splits: frontal +1.6, temporal +0.4, parietal -2.1, occipital +1.5, limbic -4.5 ms (all q > .8; q < .05 in no split); hippocampus 28 subjects. Same-event lag (S3) 30-82 ms: the delay is shared across sites within an event but resets with each word. Reported in the text (no panel); a t-2 version (check) was dropped with it. Old Fig. 4C / draft2 5C (carry-over r, one and two back, long - short ISI) removed: lag 2 nearly as large as lag 1 (r 0.03-0.08 vs 0.02-0.06, high gamma), so mostly slow drift (as Manning et al. 2011), and the ISI split was null; one sentence keeps the numbers (`carryover_stats.csv` still written). New site map of latency (proposal 1D / draft2 2D): `plot_timing.py` writes `electrode_latency.csv` (responsive electrodes' mean cross-correlation latency), `plot_study_figure.py` draws `site_latency.png` (viridis, 2nd-98th percentile; `heatmap(cmap=)`); Snakefile sites rule now after timing. Latency difference vs MNI distance between pair electrodes (3B pairs): per-subject r = 0.11 (t = 3.35, p = .001, 173 subjects); mean difference about 90 ms within 40 mm, 110 ms beyond 60 mm.
- 2026-12-06: site maps (proposal 1C-D / draft2 2C-D) are smoothed cortical surface maps instead of electrode dots on a glass brain (`plot_study_figure.surface_map`, replaces `heatmap`): each electrode on its own hemisphere, per fsaverage5 pial vertex the Gaussian-weighted mean (SD 10 mm, within 30 mm) of the electrodes, blank where the summed weight < 3; left, top and right views as the glass brain; latency in one hue, earliest darkest (Reds reversed); text at the printed size (`fc.legible`, half page width). Power: one occipital-ventral temporal focus; latency earliest in occipital cortex, later toward frontal and anterior temporal cortex. Delay tests in hippocampus need >= 2 responsive hippocampal electrodes per subject (two halves): 29 of the 65 subjects with one, below the 30-subject threshold.
- 2026-12-06: catFR related vs unrelated words (same category as the previous word; FR serial positions as the control; late ISI, power, latency) tried and removed (code in commit 14b6727): the response did not differ in any region, and the one pre-word difference (frontal late ISI, q = .026 over regions, ~.07 over the analysis' 18 tests) had no consistent timing relative to the previous offset or the next onset. Not reported.
- 2026-12-06: does the state before a word predict the response to it? `plot_timing.py` (draft2 5C / proposal 4C, `prestimulus_state.png`, `state_electrodes.csv`, `state_{isi,prev}_stats.csv`): per responsive electrode and session, the event's high-gamma power (Cohen's d units) regressed on the late-ISI power before it (-300..-100 ms to the word, after the previous word's offset tail, S4; `STATE_MS`) and on the previous word's power (same list), each with serial-position means removed and z-scored (>= 20 events); coefficients averaged over sessions per electrode, then per subject and region, t vs 0, BH over regions (5,062 electrode-sessions, 299 subjects). Late ISI: frontal 0.105, parietal 0.108, limbic 0.063, hippocampus 0.060, temporal 0.053, occipital 0.047; previous word: 0.031-0.070; all q <= .002. The ISI just before a word predicts its response beyond the previous word's response, most in frontal and parietal cortex.
- 2026-12-06: pre-word state panel added as proposal Fig. 4C / draft2 Fig. 5C (Snakefile PROPOSAL key `prestimulus_state`); Aim 2 "Planned" item replaced by the result; draft2 Methods (Previous event), Results 4, Discussion and abstract updated. Not added: the next event's power as a recall predictor (the previous event's term is already small) and an earlier-ISI control (early ISI carries the previous word's tail, which depends on ISI length).
- 2026-12-06: Fig. 5C (draft2) / 4C (proposal) in partial r instead of standardized regression coefficients (same units as 4B; y axis "Correlation with the response (r, the other predictor removed)", legend at the side): per electrode-session, r of the event's power with the late-ISI power, the previous word's power partialled out of both, and r with the previous word's power, the late ISI partialled out (`plot_timing.partial_r`). Late ISI: frontal 0.106, parietal 0.108, limbic 0.064, hippocampus 0.060, temporal 0.053, occipital 0.048; previous word 0.031-0.071; all q <= .002 (299 subjects).
- 2026-12-06: `mixed_models.R variance` takes optional lobes and optimizer arguments (`[bands] [lobes] [optimizer]`; refits only those rows, the others of components.csv / components_cov.csv kept). Overnight chain (`chain_2026-12-06.sh`): variance tables rebuilt on the 0-600 ms latency, the 6 latency fits (bobyqa), occipital high gamma refit with nloptwrap (bobyqa gave a (1|region) variance of 8.56, a failed fit), recall table + brain and word models on the 0-600 ms latency; previous outputs kept as `*_2026-12-04.csv`.
- 2026-12-06: one matplotlib style for every figure, `paper.mplstyle` (loaded by `fc_comparison_functions` at import): 7 pt text, 8 pt titles, frameless legends, no top/right spines, 300 dpi, tight bounding box. Per-call font sizes, spine, legend-frame and dpi settings removed from `fc_comparison_functions`, `plot_timing`, `plot_variance_structure`, `plot_study_figure`, `plot_variability` (`fc.legible` stays the one rescaling to the printed width; panel letters keep their size). draft2 figure widths = proposal printed width / 7.0 in (draft2 text width) so text prints at the same size in both; Fig. 1B (coverage, legend in 2 columns) and 1C (example) now go through `fc.legible`; S1A/S1B stacked in draft2. 5C wider (0.8 page width), y axis "r with the response". Older scripts outside the paper (decoding, simulations, spectra, reliability) keep their own sizes.
- 2026-12-01: single-event latencies use one template per electrode, its average curve over all its sessions (`electrode_templates`, usable events, Cohen's d units, sessions weighted equally), so every session shares the template's half-maximum; a per-session template moved it with each session's noise, which could pose as Electrode:Session variance in 2A. Used by the variance pass (2A, recall arrays for 4B) and `plot_timing.collect` (2B/2C sorting). Check on every 50th session: within-session r old vs new 0.79, median shift 3 ms (IQR -7 to 20). ~1.5 min per pass to build.
- 2026-12-01: variance-share uncertainty: `mixed_models.R variance` fits with `calc.derivs = TRUE` and writes `components_cov.csv`, the covariance of the shares by the delta method (share = theta^2 / (1 + sum theta^2), cov(theta) = 2 x generalized inverse of the deviance Hessian); group sums (GROUPS) follow from it. Pilot (12 occipital subjects): shares match VarCorr, SEs plausible (high-gamma electrode 0.29 +/- 0.06, event 0.049 +/- 0.008); the Hessian adds ~26% to a fit (13.9 vs 11.0 min, same 1774 deviance evaluations). Planned use: a share plot with 95% CIs in place of Fig. 1C.
- 2026-12-01: overnight chain started 17:51 (`<scratch>/logs/chain_2026-12-01.sh`, caffeinate): recompute (STREAM_ONLY, 4 workers) -> 1A, S1A, timing (2B-D, 3A-B, 4A, S2-S3) -> recall models (--refit) -> variance pass + 18 fits on every electrode with share covariances (3 cores).
- 2026-12-01: redundant latency code removed; every latency is now the cross-correlation (per event: lag against the electrode-session's average curve; between conditions: lag of one condition's average curve against the other's). Removed: `plot_anticipation.py` (long vs short ISI peak; superseded by 3A/3B), `plot_latency.py`'s half-max region figure and electrode table (the file keeps the shared helpers `responsive`, `response`, `half_max`), `mixed_models.R latency` and `plot_mixed.latency()` (lobe comparisons of half-max latency), `build_roi_power.run_latency_stage` with `collect_bin_table` / `subject_roi_bin_table` (time-bin power course of the closed Long et al. replication). `run_streamed.sh` and Snakefile `PLOTS` no longer call them. `half_max` stays as the anchor of the cross-correlation latency (the template's half-maximum) and for the example electrode in `plot_study_figure.py`.
- 2026-12-01: Fig. 4A moved to `plot_timing.py` (`length`, `frequency` splits; `word_contrasts.png`): latency is now the lag of one condition's average curve against the other's, as 2B/2C/3B/2D, instead of the difference of mean single-event latencies; power unchanged (difference of mean event power). Single-event lags against a template made from all events are pulled toward 0, so the old latency contrasts were ~5x smaller. Rare - frequent: frontal +24, temporal +19, parietal +19, occipital +7, hippocampus +29 ms (q < .05), limbic +9 n.s.; long - short: frontal +19, temporal +22 ms (q < .001), others n.s. Power: rare - frequent +0.04 to +0.09 in all regions but hippocampus, long - short parietal +0.06, occipital +0.05 (as before). The SME function (`recall_sme_figure`, a check) keeps only recalled - not recalled; `word_norms` caches the SUBTLEX table. Snakefile `fig4a_word_contrasts` -> `timing/word_contrasts.png`. Aim 3 and the 4A caption updated.
- 2026-12-01: Fig. 2D = held-out power split (`plot_timing.py` `held_pow`): each region's responsive electrodes in random halves (as 2B), events split at the session median of their power at the other half, lag of the large- behind the small-event average curve (cross-correlation, as 2B/2C/3B). Same latency measure as the other condition contrasts, no single-event peaks, no noise shared between sorting and measuring. Large events: +0.30 to +0.60 d at the plotted half; earlier in frontal (-14 ms, q = .03), temporal (-14, q = .03), parietal (-26, q = .001); occipital -2 and limbic -7 n.s.; hippocampus -32 (26 subjects, untested). The per-event r (below) is removed from the pass: single-event maxima are often noise (24-38% after 600 ms although average curves peak at 185-425 ms) and one noisy curve sets both measures, so its sign followed the window. Aim 1: larger events come earlier in frontal, temporal and parietal cortex.
- 2026-12-01 (superseded the same day): Fig. 2D = r between the event's peak high-gamma power and its latency, both within the latency search window (0-800 ms, `plot_latency.PEAK_WIN_MS`), instead of the 0-600 ms window mean (`r_peak_lat` replaces `r_power_lat`). The negative link came from the window: a response that peaks after 600 ms loses power to the window's end (window mean -0.06 to -0.17; peak within 0-600 ms -0.04 to -0.11; peak within 0-800 ms +0.01 to +0.04, frontal / temporal / parietal / limbic q < .01, occipital and hippocampus n.s.; 0-1000 ms the same). 0-800 ms lies inside the word's 1.6 s presentation, so it does not reach the next event. Current table patched from a one-off pass (positions 2-12, as the other columns); the pass computes it from now on. Aim 1: size and timing nearly independent (was "larger responses come slightly earlier").
- 2026-12-01: Fig. 1C (single-subject shares) removed from the proposal: hard to read, and the group model is the claim; the single-subject fits stay as a check (`--single`, out of the proposal stage). A plot of the variance shares with confidence intervals is planned in its place. Fig. 4 headline: "Word characteristics change the response, but do not contribute to recall prediction." Table S1 adds the recall split (recalled vs not, per session; recall rate 6-58% in 95% of sessions, 50 recalled / 140 not recalled words per session; Fig. 4B outcome).
- 2026-12-01: three method changes ahead of one full recompute. (1) Notch: each subject's own mains family only (`helper.notch_filter`; US sites: 60, 120 Hz). The union of the 50 and 60 Hz families (100, 120, 150 Hz) was for site-uniform passbands with Freiburg subjects, none of whom is in the 361 analysed (all US), so 100 and 150 Hz were cut from the high-gamma band for nothing; compute VERSION single_pass_9; the session exclusions (`data_check`: 100 / 150 Hz peaks at US sites) are unchanged. (2) Events: every serial position but the first (`SP_RANGE`), so pyFR positions 13-15 (1.6% of events) enter every figure; serial position is a random intercept, so they get their own levels. (3) Variance model on every electrode (`LMM_MAX_ELECTRODES = None`; the 5-electrode cap was set for run time, and coverage differences between subjects belong in the subject and region shares). Previous pickles cloned to `<scratch>/backup_single_pass_8/`. `run_streamed.sh`: `STREAM_ONLY=1` stops after the compute.
- 2026-11-30: two stability runs started. (1) Fig. 2A latency variance refit on the current `trials.csv` (cross-correlation latency, responsive electrodes, events by `event_mask`; the 2026-11-14 fit chose electrodes among those with a half-max latency): `mixed_models.R variance` takes an optional band list and refits only those, keeping the other bands' rows of `components.csv` (previous fit kept as `components_2026-11-14.csv`); 6 fits, 6 cores. (2) Figs. 2B/2C on 50 random electrode halves: `plot_timing.py --seeds N` redraws the halves per seed in the same pass (seed 0 unchanged and plotted) -> `held_out_seeds.csv` (lag per region per seed, both splits).
- 2026-11-30: 50 held-out splits done (pass 5 min; seed 0 reproduces `held_out_lag_stats.csv` and `propagation_shift_stats.csv` exactly). Medians across seeds: 2B within-region lag occipital 29, limbic 57, temporal 70, parietal 79, frontal 94 ms (q < .05 in all seeds); 2C lag behind occipital-sorted events 20-32 ms, positive in every seed in every region, q < .05 in 98-100% of seeds for frontal, temporal, occipital, 88% parietal, 68% hippocampus, 60% limbic. Details in TODO.
- 2026-11-30: Fig. 2A latency refit done (6 fits, 33-300 min each, 5 h wall): same subjects and electrodes as the 2026-11-14 fit, 0.2% more events; every share within 1 percentage point (subject + region + electrode 26-43%, Electrode:Session 4-25%, event 2-9%, residual 38-52%). 2A replotted (`--from-csv`) and recompiled; no text change. The power rows need no refit: the power values in `trials.csv` are identical to those the 2026-11-14 fit used (`trials_prev.csv`: same 4.15M rows, r = 1.000 per region and band); the 2026-11-24 unification brought the other scripts onto rules the variance pass already used.
- 2026-11-30: one text size across all proposal figures: `fc.legible` now sets (not floors) every text to 7 pt and titles to 8 pt at the printed width, including the 2 x 3 waveform grids (2B, S2 now full width, 4.6 in tall). Fig. 4 split into `word_contrasts.png` (4A) and `recall_model.png` (4B) so its panel letters match the other figures (Snakefile `fig4a_word_contrasts`, `fig4b_recall_model`). Grid legends created at their printed size; subregion names without 'gyrus / cortex / lobule', no legend title, y axis to 3 for legend headroom. Fig. 2A printed at 0.5 width so Fig. 2 fits one page.
- Waveforms + noise ceilings (scratch timing/waveforms.py, ceilings.py; trials.csv gains `peak`): long vs short wait curves nearly coincide (occipital peak ~0.78 vs 0.74, no shift); words split by occipital latency -> temporal ~50 ms earlier, frontal / limbic / hippocampus overlap; early-occipital words already elevated at onset. Ceilings (electrode halves, word-event means): alpha vs high-gamma shared components each reliable (0.17-0.39) but corrected r -0.13 to 0.19; peak vs latency corrected -0.01 to 0.13. Proposal: Fig. 2B propagation waveforms (dots -> 2C); Fig. 4 = waiting (A waveforms, B long - short dots); new Fig. 5 = between words (carry-over, timescales, size vs timing); memory Fig. 6, synchrony Fig. 7; Aim 2 text adds the corrected numbers ("two momentary states, not one"). 9 pages.
- Proposal (2026-11-11): Aim 1 = size and timing. Fig. 1C = single-subject fits (occipital, 99 subjects); new Fig. 2 timing: A latency split (was 1C), B occipital vs other-region latency of the same word (propagation, corrected r in text); stable sites -> Fig. 3, wait / carry-over / timescales -> Fig. 4, memory Fig. 5, synchrony Fig. 6. Summary gains the timing sentence. 8 pages.
- `r_amp_lat` now uses each event's peak (half-max curve peak) instead of the 0-600 ms window mean (latency belongs with the peak); the window mean made later responses look smaller. Full pass: peak vs latency r 0.01-0.04 (frontal 0.043, occipital / hippocampus n.s.) -- the earlier r -0.06 to -0.17 was the window. Proposal Fig. 4D (side by side with 4C) + Aim 2 sentence: size and timing nearly independent.
- Cross-correlation latency per word event (`plot_variance_structure.py` `xcorr_latency`, Woody 1967; electrode's own average curve as template, zero before onset, +/-200 ms, 0-800 ms, all events kept, best r saved as `xc_r` -- a cutoff dropped 11%, mostly weak responses, so none is applied): trials.csv `latency_xc`, `xc_r`; electrode_sessions.csv `r_amp_lat` (high-gamma response vs latency, serial-position and list means out). Region means within ~30 ms of the half-max, SD 107-179 vs 138-195 ms.
- Timing analyses (scratch `timing/propagation.py`): (3) same word, occipital vs other region latency: r 0.03-0.08, split-half reliability 0.17-0.34 -> corrected r temporal 0.30, parietal 0.22, limbic 0.24, frontal 0.08, hippocampus 0.10 (frontal the most reliable region yet ~independent of occipital). (2) response size vs latency r -0.06 (occipital) to -0.17 (hippocampus), unchanged with xc_r >= 0.2, but likely partly the fixed 0-600 ms window (later responses fall partly outside) -> needs a timing-independent amplitude.
- `plot_anticipation.py`: half-max latency of the long- vs short-wait average curves per responsive electrode (`_latency_stats.csv`), drawn beside the pre/peak panel in `_prepost.png` (own axis, ms). No region changes latency (occipital -6 +/- 5 ms, all q = .97): longer waits make the occipital response larger, not earlier -> Aim 2 text (recovery from adaptation rather than expectation; Planned line removed), Fig. 3A caption.
- Single-subject variance fits (Riley, 2026-11-11; scratch `single_subject/`): per-event table rebuilt with all electrodes (no 5-electrode cap, scratch copy, no refits), the Fig. 1 model without subject-level terms, one fit per subject x band, occipital, subjects with >= 5 electrodes and >= 2 sessions (99), region where >= 2 regions. Medians: residual alpha 79% / high gamma 63% (group 74 / 56), electrode 2.8 / 12.5% (high gamma 0-50% across subjects), word event 6.5 / 4.6%, region ~0 but 20-60% in a few subjects; example R1111M (21 electrodes, 6 sessions) near the group.
- Proposal restructured around "what sets the size of the response to a word?" (2026-11-11): Gap cites the per-factor literatures (Groen 2022, He 2013 -> extra.bib, Manning 2011, Ezzyat 2017, each with its contrast). Aim 1 = what sets the size (Fig. 1: A average, B power split, C latency split (an explainer panel of three subjects' single-event responses was tried and removed: not what Riley meant -- he meant a single-subject variance fit); Fig. 2 stable site differences: test-retest, covariation across electrodes); word identity < 1% (item <= 0.16%, item within subject <= 0.9%). Aim 2 = the shared momentary component as a state (Fig. 3: wait pre/post, carry-over, band coupling by timescale). Aim 3 = memory (Fig. 4, planned). Aim 4 = connectivity (Fig. 5). Summary rewritten. Previous version: scratchpad proposal_before_restructure.tex.
- `plot_variance_structure.py` section 3: alpha-HG coupling by timescale (`alpha_hg_timescales.png`, `_stats.csv`): word event (same electrode, serial-position and list means out; new `r_fast` in electrode_sessions.csv), serial-position means and list means (subject x lobe, all electrodes, from levels.pkl); lobe dots mean +/- SEM, y -0.3..0.3 (-1..1 hid the SEMs). Replaces `alpha_hg_across_events.png` (proposal Fig. 2C). Full run: frontal / parietal / occipital serial-position r -0.12 to -0.20 vs word event -0.01 to 0.04; limbic / hippocampus +0.07 to 0.13 at every timescale; list r near 0 outside MTL. Aim 2 sentence rewritten to that; unused proposal images (alpha_hg_across_events, fig4b_latency_fine, task_effects) removed.
- Hemispheres pooled (PI): `fc.roi_of_reg_full` returns `B-<lobe>` by default (`pool=False` keeps L / R: synchrony box plots and epochs only). ROI helpers (`roi_stats`, `roi_panel`, `roi_bar_panel`, spectrum heatmap) take the ROIs present (`fc.present_rois`); pooled box plots one per region. Re-plotted: power box plots (paper Fig. 1A, S1; proposal 1A), spectrum by ROI (`plot_spectrum.py` rows pooled; Fig. 1B), anticipation (Fig. 9B; proposal 5A), latency per ROI (`plot_latency.py --rois`, text only). Test-retest stays on anatomical regions. Paper text: Methods (six regions; synchrony 12), power, spectrum (40 of 66 cells), latency per ROI and anticipation numbers updated; frontal high gamma now a slight decrease (d -0.008, q = .043). Paper and proposal recompiled.
- `build_roi_power.py --stage plot`: `ci=` -> `bars=` (stale keyword; crashed).

## 2026-11-08 — proposal: Prelim/Planned panels; synchrony as Aim 4

- Panel letters top left with (Done) for paper figures and full-data analyses, (Prelim, reason) for the 5-electrode variance fits, (Planned) as empty boxes: Fig. 5B variance split of the pre-stimulus blank alone, Fig. 6C synchrony variance split.
- Aim 4 (synchrony) from the paper's figures: alpha ciPLV epochs (Fig. 6A) and network replicability by ROI (Fig. 6B, right panel of the paper's Fig. 8 cropped, title removed; session test-retest panel and its sentence dropped).
- Proposal text and captions: "lobe" -> "ROI"; "cortex" -> "regions".
- Fig. 6B (PI, 2026-11-09): subject-half replicability replaced by the paper's session test-retest panel (`session_test_retest.png`, left panel of the paper's Fig. 8); Aim 4 quotes its medians.
- Fig. 5B: planned box for the previous-word (carry-over) model, to be refit with the variance model's random terms + electrode in list; the planned pre-stimulus split is 5C.
- `alpha_hg_across_{electrodes,events}.png`: y label "r (alpha vs HG response)"; signed d orange, |d| purple, across word events green.
- Alpha-high gamma across word events moved from Fig. 4B to 3C (Fig. 4 is task effects only); stable-part figure now before latency (power: Figs. 1-2, latency: Fig. 3).

## 2026-11-07 — full-cohort refit in the proposal

- Refit of `mixed_models.R variance` in Cohen's d with DeHaan's terms finished on the full cohort (up to 5 electrodes per subject x lobe; 6.1 h). Proposal Aim 1 and Figs. 1B, 2B now use it instead of the 40-subject pilot; pilot labels removed. Figures redrawn with `--from-csv` (legend above the axes).

## 2026-11-06 — variance analyses in Cohen's d; DeHaan's model terms

- `plot_variance_structure.py`: power response per word event = (word-on power - mean word-off power) / Cohen's d's pooled SD (mean over a session's events = the cached d, verified to 1e-7); replaces log power. Outlier rule unchanged. `same` category and blank length removed from the model.
- `mixed_models.R variance`: DeHaan 2026 ch. 3's terms (item, sp, list, subject, subject:item, session, subject:sp, list:sp, session:list, session:sp) plus electrode, electrode in session, word event. Electrode x serial position and fixed effects dropped. Log-power tables backed up in scratch (`variance_logpower_2026-11-06`).
- Task effects (`task_effects.png`, `task_trends.csv`): no longer the model's shrunk estimates. All electrodes (latency: responsive); per position / list, deviations from each subject's mean, 95% CI across subjects; per-subject slopes vs 0, BH-FDR.
- Coupling figure split into `alpha_hg_across_electrodes.png` (now with |d|) and `alpha_hg_across_events.png`; `prevalence.csv` from all electrodes (paired t).
- Proposal reorganized: Aim 1 the variance split, Aim 2 the stable part, Aim 3 the word-to-word part; text corrections; open items moved to TODO.md.

## 2026-11-06 — full-cohort variance results in the proposal

- Full run finished (339 subjects for power, 175 for latency; up to 5 electrodes per subject × lobe). Proposal Aims 1 and 3 now quote these numbers and the blank-model result: a larger previous response predicts a larger current one, with no blank-length interaction and a null next-blank control, so carry-over/drift, not adaptation.
- Proposal captions shortened to one line per panel.
- `task_effects.png`: bands changed from +/-1 SE to 95% intervals (1.96 x the model's conditional SD); caption updated. Open issues moved from the proposal to TODO.md, with a data-coverage list.
- Wording: nested terms as "in" ("Electrode in session", "List in session"), "Word event" for the shared component and in the proposal text; residual stays "(electrode, event)".
- Terminology: "trial" (a list in FR) -> "event" for word presentations in the proposal, figure labels ("Event", "Residual (electrode x event)", "Share of variance across events", "Across events (per electrode)") and the docstrings/comments of plot_variance_structure.py, plot_variability.py, mixed_models.R. Column/file names (`trials.csv`, `r_trial`, `trial_pow_*`) unchanged.
- Proposal for the PI: blank-model and offset-recovery figures and text dropped (to be recomputed with the paper's measures, TODO); status tags removed; variance components split into `variance_components_power.png` (next to the power boxplots, Fig. 1B) and `variance_components_latency.png` (next to latency, Fig. 2B); coupling and electrode reliability stacked; open issues now note log power and the missing DeHaan terms. Fixed inverted lobe order with two shared-y panels.
- Proposal figure order: paper power boxplots (figS1), latency, variance components, coupling + electrode reliability combined (A/B), task effects, blank model, offset recovery, anticipation.
- `blank_interval.png`: only the coefficient panels remain (the per-design blank-bin curves are gone; the bins stay in the model). Unused `BLANK_BIN_MS`/`DESIGNS` constants removed.
- `variance_components.png`: legend label shortened to "Word presentation".
- `blank_interval.png`: constrained layout (the coefficient labels had widened every column gap); 4 x ticks on the coefficient axis. The caption now says bins are relative to the shortest bin.

## 2026-11-05 — blank interval and latency in the variance framework; full-cohort run

- `plot_variance_structure.py` sections 4-5 replace `plot_blank_interval.py` (deleted): (4) the word-off window re-aligned to time since the previous word's offset (offset response and recovery; high-gamma envelope at responsive electrodes, alpha window means); (5) `mixed_models.R blank`: response ~ 50 ms blank bins per design + previous word's response x blank length + the blank after the word (control) + random subject / electrode / electrode x session / serial position / session x list; Wald CIs, BH-FDR.
- Design from the experiment (FR1 / catFR1: 750-1000 ms, pyFR: 800-1200 ms), not the longest blank: measured FR1 blanks reach ~1035 ms (screen timing), 40 ms tolerance, longer blanks in the last bin.
- Models: electrode cap applied in Python (`--max-electrodes`, seed 0); the latency model draws its own electrodes among responsive ones (`in_power` flags the power-model electrodes); `--cores`; a fit with < 5 subjects or an lmer error is skipped with a message instead of failing the run.

## 2026-11-05 — variance structure as one mixed model; boxplots with dots

- `mixed_models.R variance` (run by `plot_variance_structure.py`): per lobe and band, DeHaan 2026 ch. 3's random-intercept model on the single-trial response: subject, electrode, electrode x session, serial position, electrode x serial position, list, session x list, word (item), word presentation (shared by a lobe's electrodes), blank length + same category (fixed). Replaces the method-of-moments `partition`, the OLS `task_design` and its chance-fit correction; the time / frequency subject-electrode-session shares use the same model on electrode-session means.
- Serial position is a factor (positions 2-12) everywhere: the 2-4 vs 8-12 split is gone; size vs timing = peak and half-max latency per position, per subject (`serialpos_size_timing.png`). New `task_effects.png` (model estimates per serial position and list) replaces `trial_modulators.png`.
- Removed: the carpet example; the "task structure removed" coupling box; from `plot_variability.py` the alpha-vs-high-gamma d panel (duplicate of the coupling figure), the early/late serial-position time course, electrode direction, variance shares and the trial-modulator section (superseded). It keeps electrode-pattern stability and the (on-hold) memory analyses.
- Quick preliminary fit: at most 5 random electrodes per subject and lobe (`LMM_MAX_ELECTRODES`; the full fit ran > 20 min); single-trial fits rerun only when missing or with `--refit`; `mixed_models.R levels` (cheap) always.
- Variance components shown as stacked shares per lobe (all terms sum to 100%; task terms grouped; n subjects / electrodes per lobe). The separate trial-averaged subject / electrode / session split and `mixed_models.R levels` are removed (its levels are segments of the same bars).
- Blank length in `plot_variance_structure.py` measured on all words before masking, so serial position 2 gets its real blank (after position 1) instead of the session median; the quick model refit.
- Response types figure and code removed (the coupling figure with stats answers whether alpha and high-gamma responses sit at the same electrodes; prevalence numbers kept in the proposal text). Electrode-stability axis relabelled.
- Alpha vs high gamma: per lobe, subjects' mean Fisher z vs 0 (one-sample t) for the across-trial and across-electrode r, BH-FDR over 12 tests; marked above the boxes.
- Size vs timing by serial position removed (its peak panel repeated the task-effects curve): single-trial high-gamma half-max latency (responsive electrodes) is now a third measure in the same mixed model, so its variance components and serial-position / list estimates sit next to alpha and high-gamma power. The model output records n subjects / electrodes per fit.
- Response types: k-means on 5-150 Hz profiles replaced by a rule: alpha and high gamma each up / none / down per electrode (paired t over trials pooled across sessions, BH-FDR 0.05), 3 x 3 fractions per lobe with the ratio to independence. The spectrum pickles are no longer read.
- Proposal: Aims rewritten on the model results; figures reordered (components, trial-averaged split, types, coupling, stability, task effects, size/timing, paper figs); unused images removed.
- New `fc.box_dots`: boxes with every value as a dot; used by the coupling, stability, serial-position and paper reliability (`plot_reliability.py`, fig 8) figures.

## 2026-11-05 — response-type and gain/timing figures redrawn

- `plot_variance_structure.py`: response types: profiles compact (shared y), coloured by type to match a larger lobe-composition panel. Gain vs timing: the per-electrode scatter replaced by boxplots per lobe of each subject's median peak change and half-max latency change (positions 8-12 vs 2-4). Proposal captions updated.

## 2026-11-05 — proposal refocused on the word response; variance-structure preliminaries

- New `plot_variance_structure.py` (40 random subjects, ~1 min; -> `figures/variance_structure/`): nested variance partition (subject > electrode > session > trial) of the high-gamma response over time and of Cohen's d per frequency; k-means response types on spectral + high-gamma time profiles; alpha vs high gamma trial by trial per electrode vs across electrodes; gain vs latency (serial positions 8-12 vs 2-4); a single-trial carpet. Per-trial time-frequency power is not cached, so the full time x frequency x level partition needs a recompute.
- New `plot_blank_interval.py` (full cohort, ~1 min; -> `figures/blank_interval/`): response and own baseline by blank length per design (50 ms bins), high-gamma time course by blank tercile, previous word's response and blank length as predictors (serial position controlled).
- `plot_variance_structure.py`: task structure as its own component (per electrode-session OLS on serial position dummies, list number z and z^2, blank length z, same category as the previous word in catFR1; variance of the fit minus the chance fit of k regressors) -> 3-7% of single-trial variance; alpha vs high gamma trial-by-trial r also on task residuals (unchanged, ~0).
- TODO: new "Proposal: to confirm" section (incl. the latency-reliability item, which was never in the file); decoder TODO updated.
- Proposal rewritten short: memory on hold (DeHaan 2026 ch. 3), gap from Marks 2021 / Kucewicz 2019 / Burke 2014a; figures ordered by relevance with status tags; irrelevant figures removed (subject distributions, up/down bars, SME, decoder, connectivity reliability, network).

## 2026-11-04 — proposal draft; variability / trial-modulator preliminary results

- New `plot_variability.py` (-> `figures/variability/`): electrode direction (up / down per lobe), variance shares (between vs within subjects), trial modulators (serial position, list number, blank interval; per-subject OLS, BH-FDR), recall ~ covariates, SME raw vs covariates removed. Robust outlier trials dropped (10 MAD); catFR1 list -1 (unscored practice) and serial positions > 12 excluded; the blank of serial position 2 (first in the events; position 1 has no blank baseline) set to the session median.
- Found: no trial-level artifact rejection in the pipeline. R1323T session 3 trial 90 (broadband transient ~5000x on 82 of 148 electrodes, 655 ms) makes the supramarginal-gyrus spike in Fig. 4B. Not yet fixed in the main pipeline.
- `plot_variability.py` adds: electrode-pattern reliability across session halves and alpha vs high-gamma electrode coupling (`electrode_reliability.png`), the high-gamma time course for serial positions 2-4 vs 8-12 (`serialpos_timecourse.png`; outlier trials also by their whole-clip peak, which the 0-600 ms mean missed for R1323T's 655 ms transient); no hatching in any figure.
- Proposal restructured: figures under their aims, power summary dropped, latency and network in Aim 1, a conclusion per aim; Aim 3 builds on DeHaan 2026 (thesis ch. 3: SME ~40% attenuated by serial position, item, list) instead of claiming it.
- New `proposal/proposal.tex` (variability, task drivers, memory), reusing paper figures + the three new ones; `proposal/extra.bib` adds Correa 2006, Todorovic 2012, Brown 2006, Pinheiro-Chagas 2024 (check author list).

## 2026-11-03 — decoder: per-session AUC (DeHaan et al. 2025)

- `plot_decoding.py`: AUC within each held-out session, averaged per subject; subjects with >= 3 sessions; one-sided t vs 0.5. Replaces the pooled held-out AUC, whose chance level was ~0.493 (fold intercepts track the training recall rate), and its per-subject permutations (`DECODER_N_PERM` gone). Rerun on the real data and strong / hg_null / sync_equal.
- Then, as DeHaan et al. 2025: C chosen per held-out session by nested leave-one-session-out over 52 values (1e-6 to 1e11; was fixed 7.2e-4), refit on the training sessions (`fit_path`: damped Newton along the C path, matches sklearn to 1e-7); montages (electrode sets) decoded separately and averaged (4 subjects changed electrodes across sessions; missing electrodes had been zero-filled).
- Connectivity recovery sweeps (rec_ciplv, rec_aec_c; 8 tags) rerun on 10 random subjects with >= 5 frontal electrodes (seed 0; Riley: can a planted non-null level be measured?). Stale pre-fix sweep caches moved to `sim/_stale_2026-11-03/`. Then 4 levels each (ciPLV 0.01/0.25/0.5/0.75, AEC-c depth 0/0.5/1/2; briefly 3) on 30 random frontal subjects (the 10 + 20, seed 1); stale rec_power caches moved there too. `figures/simulations/recovery.png` force-added to git so it can be viewed remotely. Recovery x axis for ciPLV / AEC-c is now the true value: the same metric on the planted signal alone (pink noise off; synthetic clips of the real montages, 10 sessions per level; `results/simulations/recovery_truth.csv`). Measured / true: ciPLV ~0.63 at every level; AEC-c 0.50, 0.75, 0.94 (noise attenuates weak envelope coupling most). Fixed a first attempt whose joblib workers changed a pickled copy of the parameters (noise never turned off). Titles and axis labels rewritten.
- Abstract: the user's latest version (early occipital alpha synchronization; "frontal lobe"; "r up to 0.90"). Decoder methods and Figure caption updated; results text pending the rerun.

## 2026-11-03 — simulations plotted from 300 subjects

- The full-cohort simulation run (3 tags) was taking ~35 min per 10-subject batch, mostly downloading; it was stopped after 30 of 44 batches (300 subjects cached; resumable from `stream_done.txt`).
- The three simulations (hg_null, sync_equal, ceiling) are plotted in parallel from those 300 subjects (`logs/plot_sims_2026-11-03.sh`).
- Paper abstract replaced with the user's new version (decoder sentence: every lobe, most persistently frontal; "we characterized"; "only the occipital network replicated strongly"; "reliably strong early visual engagement").
- Simulator bug: target channels were picked from the raw atlas labels, while the analyses use `fc.session_regions` (recovered whole-brain labels + MNI-neighbour labels). In newer subjects (mostly R13xx-R14xx) frontal electrodes counted by the analyses were never targeted: 76 of 358 frontal subject x hemisphere values in the ceiling simulation were ~0. `replace_w_simulated_EEG` now uses `fc.session_regions` (raw atlas as fallback).
- `ceiling` renamed `strong` (config, run_streamed.sh, plot_sim_summary.py). Its cache and those of the other targeted tags (leak_frontal, hg_latency) were wiped; the three rerun on the first 50 subjects (`logs/run_sims_2026-11-03.sh`). The nulls are unaffected (no planted effect).
- Simulation composites: test-retest y label "Test-retest r within subjects" (was "across regions"); replicability now uses plot_reliability.py's boxes over splits; power and synchrony now use the paper figures' per-ROI box plots (fc.roi_panel; one row per band) instead of mean +/- CI points; panels widened.
- Simulation composite titles: "coupling" -> "connectivity".
- `plot_decoding.py`: `N_PERM` can be set with `DECODER_N_PERM` (default 2000, unchanged for real data); simulations use 200 (the real decoder took ~4 h per run).

## 2026-11-02 — simulation set cut again; ceiling fixed

- `ceiling` didn't recover high-gamma power, the decoder or latency. Envelope depth 2
  multiplies high-gamma power by about e^8 (~3000x), which buried the 4x gain. Now
  `env_depth` is 1 (~7x) and `hg_gain` is 10.
- `hg_recall_frontal` dropped. `ceiling` already tests recalled vs. not-recalled words
  and the timing (200-600 ms).
- `hg_latency`: gain steps up (x4) at a known time per lobe: frontal 50, occipital 100,
  parietal 150, limbic 200, hippocampus 250, temporal 300 ms. Previously occipital,
  temporal and frontal at 100/200/300; recovered as 105/206/306 ms.
- `sync_equal` made near-deterministic: phase PPC 0.9999 before and after onset, pink
  noise 1 instead of 10. Alpha power and ciPLV differences should be ~0 with almost
  no scatter.
- Each control plots only its own analyses (`run_streamed.sh`):
  - `leak_frontal`: ROI boxplots and the epoch network.
  - `hg_latency`: latency.
  - Nulls and `ceiling` still run everything.
- Sweeps paused: not run, and the recovery figure isn't in the paper.
- New `plot_sim_summary.py` → `figures/simulations/sim_summary_<analysis>.png`, one figure per analysis: power,
  synchrony, recall decoder, network replicability. Panels: `hg_null`, `sync_equal`,
  `ceiling`, sharing the y-axis.
  `sim_summary_test_retest.png`: the test-retest histograms (power and synchrony rows)
  for the same three tags.
- `plot_reliability.py` no longer crashes when no subject has enough sessions for
  test-retest. With 30 subjects the nulls had none, so no replicability table was
  written.
- Real-data decoder (2000 permutations) started on 2026-11-02 in parallel with the
  simulations instead of after them, for the abstract deadline.
- Test-retest reliability: histograms replaced with box plots across subjects.
  - One r per subject (a single random session split, as in riley-thesis
    `compute_retest_reliability.py`). Opaque boxes, no dots, whiskers at the central
    95% of subjects.
  - Reported as median [IQR] only, no test vs 0: reliability is judged by its size,
    and "above 0" doesn't make a measure reliable. Real data, 91 subjects (the paper
    said 85; that count was stale):

    | Measure | Median r [IQR] |
    |---|---|
    | Alpha d | 0.67 [0.38, 0.85] |
    | High-gamma d | 0.81 [0.58, 0.93] |
    | Alpha ciPLV | 0.19 [-0.05, 0.43] |
    | High-gamma AEC-c | 0.14 [-0.04, 0.32] |

  - Interim versions today (a Wilcoxon/Holm test vs 0, the bootstrap distribution of
    the median) were dropped.
  - Panel title "Test-retest across sessions", y label "r (within subject)". The
    no-coupling simulation's median is drawn as a dotted reference when its table
    exists.
- Network replicability simplified to the plain splits.
  - 1000 random splits of the subjects into two disjoint halves of 127 (no
    replacement). Each split gives r between the halves' mean connection x epoch
    profiles. Box over the 1000 r, median = estimate, whiskers = central 95% of
    splits.
  - Dropped: the within-split bootstrap and the shift to the split median (added
    2026-11-01).
  - Occipital: alpha 0.90 [0.81, 0.95], high gamma 0.81 [0.64, 0.90]. Alpha intervals
    exclude 0 only in parietal (0.42 [0.15, 0.62]) and limbic (0.43 [0.17, 0.65]); all
    high-gamma intervals except occipital include 0.
- The paper (methods, Figure 8 caption, results) and the simulation composites are
  updated to match.
- Paper wording: the abstract gains a reliability sentence (power reliable within
  subjects, synchrony not, only the occipital network replicates). "Power/synchrony
  maps" became "power/synchrony", and "patients" became "subjects" throughout
  (7 places).
- Found: a small positive bias in high-gamma Cohen's d. In the full-cohort no-coupling
  null, mean d is +0.0026 (SE 0.0004, 213 subjects); alpha is 0.0000.
  - Cause: each high-gamma sub-band is divided by its word-off mean, estimated from the
    same word-off trials. So word off averages exactly 1, while word on is divided by a
    noisy estimate, which biases it up (Jensen's inequality).
  - Pure-noise test: +0.0017 (SE 0.00013). Dividing by the mean of both conditions
    gives +0.0001.
  - Not fixed yet: the fix needs the real compute rerun.
  - Null high-gamma test-retest (median r 0.16, 39 subjects) is inconclusive:
    shuffled-region p < .001, but Wilcoxon p = .08 and the bootstrap CI includes 0.
    Waiting for the full-cohort null.
- Real-data decoder rerun with 2000 permutations per subject. Each subject is tested
  against their own permutation chance (mean 0.493), paired one-sided t across
  subjects, BH over lobes x windows.
  - 45 of 60 cells pass (q < .05).
  - Frontal passes in every window from 0 ms (peak AUC 0.525 at 800-900 ms).
    Parietal passes at 0-100 ms and from 200 ms.
  - Occipital passes from 100 ms (peak 0.519 at 500-600 ms), limbic at 200-800 ms,
    temporal from 300 ms, hippocampus at 500-700 and 800-1000 ms.
  - The paper's methods, Figure 7 caption, results and abstract are updated. The
    old text said "no lobe before 200 ms" and tested against 0.5. Added the
    Jamalabadi 2016 reference.
- Quick look (30 subjects; no-coupling null on its ~210 cached subjects):
  - Nulls: about 0 everywhere.
  - Leak: synchrony about 0.
  - Latency recovered exactly: planted 50/100/150/200/250/300 ms came back as
    55/105/155/205/255/305 ms (bin centre +5).
  - `ceiling` synchrony, decoder and epoch hubs: frontal only, at the planted times.
    The decoder spills about 100 ms each side of 200-600 ms; high-gamma estimates
    smear by about 100 ms.
- Simulator fixes for `ceiling`:
  - `osc_lag` with `active_ms` redrew phases on every channel at the window edges.
    The phase jump inside the word-on window cut alpha power everywhere (d about -1.9
    in all regions). Now only target channels change phase, over a 50 ms raised-cosine
    ramp. Non-target power change is 0; a target channel still loses about 10% alpha
    power from the phase change itself (isolated test).
  - `recalled_only` replaced by `recall_gain`: the high-gamma gain (x10) now applies
    to every word, and recalled words get a further x2. Word on vs off power is then
    strong, and recall stays decodable (it was d about 0.3 with recalled-only).
  - Only `ceiling` uses these options; the other tags are unchanged.
- Full-cohort stage restarted (5 workers, `hg_null` `sync_equal` `ceiling`) with
  the `ceiling` cache wiped; runner `logs/run_sims_2026-11-02b.sh`.
- The 2026-11-01 full-cohort null run was stopped at batch 22; the changed tags'
  caches were wiped. Runner: `logs/run_sims_2026-11-02.sh`.

## 2026-11-01 — simulations cut + rerun; decoder permutations; replicability intervals

- Simulator: pink noise generated at a fixed length (8192 samples) and cropped. FFT
  noise is periodic over its length, so per-clip generation gave the longer word-on
  clip (2.0 s vs 1.6 s word off) more low-frequency power: +0.13% at 6 Hz, falling
  to +0.01% at 70 Hz (exact calculation). That was the slight positive 6-8 Hz lean
  in the full-cohort nulls. Real data are unaffected (both clips are cut from one
  recording, and the spectrum uses equal 600 ms crops).
- Simulation set cut from 31 tags to 6 + 3 sweeps:
  - Nulls, full cohort: `hg_null` (no coupling), `sync_equal` (equal coupling before
    and after onset).
  - New `ceiling`: alpha phase coupling (PPC 0.99), a shared high-gamma envelope
    (depth 2) and a 4x high-gamma gain on later-recalled words only, frontal,
    200-600 ms, near noise-free.
  - Controls, first 30 subjects: `leak_frontal`, `hg_latency`, `hg_recall_frontal`;
    sweeps `rec_power`, `rec_ciplv`, `rec_aec_c` (4 levels each).
  - Removed: `hg_power_frontal`, `alpha_lag_frontal`, `hg_env_frontal`,
    `alpha_lag_epoch`, `hg_env_epoch` (merged into ceiling), `hg_null_line`,
    `rec_power_clean`. All simulation outputs (51 GB) were deleted.
  - Runner: `logs/run_sims_2026-11-01.sh`.
- plot_anticipation: no wait-times figure for simulations (wait times come from the
  events, so they are identical in every simulation).
- plot_decoding:
  - Permutations 20 -> 2000 per subject, all label sets fit at once (`fit_predict`:
    the same L2 logistic regression; AUCs within 4e-4 of sklearn's, whose
    convergence tolerance is looser).
  - Per subject: chance level (mean of the permutation AUCs, ~0.49 because held-out
    AUC is biased low) and p.
  - Group test: AUC minus the subject's chance level (paired, one-sided), not AUC
    vs 0.5. The dashed line is the chance level.
  - Fix: `scipy.special` referenced through the module (joblib workers couldn't
    unpickle `expit`).
- plot_reliability, network replicability:
  - Estimate: median r over 1000 disjoint subject splits (unchanged).
  - Interval: each split's halves also bootstrapped (subjects resampled with
    replacement, within each half). Bootstrapped r runs low (occipital alpha 0.83 vs
    0.90), so the distribution is shifted to the split median. Box plots show it;
    whiskers are the 95% interval.
  - Real data: occipital 0.90 [0.64, 0.99] alpha, 0.81 [0.46, 0.98] high gamma.
    Alpha parietal and limbic just exclude 0; every other interval includes 0.
- plot_epoch_network:
  - Hubs are absolute again, as Rao et al. 2025: a region's mean change over its
    connections, t vs 0. Holm over regions x epochs replaces BH/BKY, because each
    hub x epoch is reported on its own.
  - BKY had marked more alpha cells than having no correction at all (69 vs 65);
    BH marked 53 of 108 (most of the map, since all of it rises); Holm marks 18.
  - Real data: alpha hubs move from occipital (0-400 ms) to limbic/temporal,
    parietal (300-700), left frontal and left temporal (400-1000); 4 fine-level
    hubs; high gamma has one (left occipital, 0-200 ms).
  - The "region minus rest of network" hub is supplement only
    (`_hubs_relative.csv`, ROI x epoch t heatmap `_relative.png`, Holm; 12 ROIs).
    9 alpha cells: occipital above the network, temporal and left hippocampus below.
  - plot_spectrum: `heatmap` split into `draw` (one axis, reused) + saving.
  - Paper: methods, statistics, Fig. 4 caption and results rewritten; new
    Supplementary Fig. `fig:hubs-relative`. figS4_recovery dropped from
    sync_figures (no simulation validation in the paper).
- plot_latency: the default regions are anatomical labels within the Burke ROIs,
  hemispheres pooled (the paper's Fig. 3, `hg_latency_word_on_fine_pooled`).
  `--fine` and `--pool-hemispheres` were replaced by `--rois` (the 12 ROIs, unused
  by the paper; dropped from sync_figures).
- Case studies removed: plot_case_studies.py, its pipeline entries and all
  `power_spectrum_word_on_occipital*` outputs. build_roi_power.py (longetal)
  writes its own file of the same name and was left alone.

## 2026-10-30/31 — Figure 2/3 rework; simulation null fixes

- plot_spectrum, as DeHaan et al. 2025 (11 bins kept):
  - Colour is t across subjects per ROI x frequency cell; BH-FDR over all cells;
    outlines around connected significant cells (no cluster statistic; TFCE
    removed).
  - The 12-ROI map is Fig. 2B; the subregion map (`_fine`) is in the supplement.
- Figure labels use "Δ word" (`delta_label`) for word on vs off; larger fonts in
  the ROI bars and the latency figure.
- plot_mixed: the latency mixed model is a lower-triangle heatmap of pairwise lobe
  differences (Holm), now a supplementary figure; Fig. 3B was dropped.
- Simulator:
  - A tag can list several processes, and their signals add up.
  - `hg_envelope` `equal_conditions`: the envelope is shared on pre events too.
  - New null `sync_equal`.
  - Fix: the shared envelope is now scaled by a fixed factor, not each clip's own
    SD. Per-clip scaling weakened it in the longer word-on clip, which biased AEC-c
    low (11/12 ROIs in `sync_equal`).
- run_streamed.sh: `SIM_TAGS` / `SIM_PLOT_TAGS` stream simulation tags.
  - Fix: `--simulation-tag` is built as an array, because zsh doesn't word-split.
    The 10-30 run had failed in all 44 batches.
  - Sweeps run inside the stream, because drop_raw had deleted their EEG.

## 2026-10-29 — hub measure, network replicability, study figure

- Epoch-network hub: a region's mean change over its connections minus the mean
  over all other regions x epochs.
- plot_reliability: network replicability per lobe across subjects (disjoint
  halves, 1000 splits).
- New plot_study_figure.py: electrode coverage and an example high-gamma response
  (Fig. 1B/C).

## 2026-10-23 — spectrum to 150 Hz; simulator pink-noise scaling

- compute.py VERSION single_pass_8: spectrum bins 5-150 Hz (11 log bins, mains
  +/- 2 Hz left out), plus native-resolution trial-mean spectra.
- Simulator: pink noise scaled so its spectrum doesn't depend on clip length.
  Normalising each clip's total variance had produced a broadband word-on decrease
  in the null. Only 3 tags were rerun then; all tags were rerun 2026-10-31/11-01.

## 2026-10-13 to 10-22 — decoder, reliability, mixed models, label recovery

- plot_decoding: recall decoder (L2 logistic regression, ram_utils C,
  leave-one-session-out), per lobe and 100 ms window, 0-1000 ms.
- plot_reliability: test-retest (session halves) of power d and synchrony hub
  strength, as riley-thesis.
- mixed_models.R + plot_mixed.py:
  - Latency: `latency ~ lobe + (1|sub) + (1|sub:lobe) + (1|sub:region)`.
  - Bands: lobe x band interaction (Holm).
- Tables go to results/ (`fc.table_path`), figures to figures/.
- recover_labels.py (copied from Riley's cml_anatomy_standalone): recovers pair
  labels the DB dropped.
- compute.py single_pass_7: per-trial spectrum bins.

## 2026-10-12 — PAC removed (PI decision)

Theta-gamma PAC (compute.py, plot_boxplots, plot_epoch_network, fc.compute_pac,
bands.low, pactools) removed with its results and figures. Trial-shuffled
surrogates reproduced the whole word-onset increase (stimulus-locked, not
within-trial coupling).

---

## 2026-09-30 — word onset, multitaper only: large cut

Outputs checked unchanged on a recomputed session (power, d, time bins, PPC:
max difference 0); cohort unchanged (716/1019 recomputed recall checks match).

- Removed: Morlet everywhere (cwt_morlet mode, `--fc-mode`, cwt_* config,
  wavelet.py, data_check's Morlet phase check, which never excluded a session);
  AEC/AEC-c and GC/GC-TR (metrics now coh/plv/ppc/ciplv/pli/wpli/pac); the
  en/rm/voc/ri/en_all/rm_all contrasts (`--beh`; only word_on events are written,
  but load_events.recall_matching_ok keeps the cohort rule); mirror buffer;
  compare_distance_controls.py, plot_phase_conn_distance*.py,
  burke_roi_connectivity.py, visualize_phase_connectivity.ipynb; cstat.py,
  matrix_operations.py, figure_io.py; ~40 dead fc/helper/misc functions and the
  CFG_FLOW_VERIFY pins; unused bands (theta, narrow_*, theta_6_12).
- Long et al. options are no longer flags: `--t-unit`, `--combine`,
  `--min-responsive-per-region`, `--responsive-alpha`, `--responsive-only`
  come from `longetal_params` (new key `t_unit: sample`); p < 1e-8 is fixed.
  Also removed `--tfce-perm` (TFCE), `--time-bin-ms`, `--mt-window-ms` (config),
  `--fine-top-n` (argument, default 15), `--fc-root`.
- Power time course only for gamma bands (fmin >= 30 Hz).
- New: `roi_synchrony_distance_*` (on - off synchrony per distance bin per ROI);
  fc.bin_stats / fc.roi_curve_figure shared by it and the power time course.
- Synchrony compute: one EEG load per window (the extra union load is gone).
- prepare_sessions flags: `--subjects`, `--n-subjects`, `--workers`,
  `--setup-only` (was 11 flags; setup runs when the listing is missing).
- Simulations: simulate_eeg.py rewritten for the two high-gamma processes
  (hg_power, hg_ppc; ~1600 legacy config lines dropped, the broken AEC process
  removed); seed = CRC of the real clip, so reruns are reproducible (was
  Python's per-process hash). Snakefile recovery sweeps now run on the
  high-gamma run (were on the first run, alpha, so recovery.png came out empty).
- Deleted all smokescreen outputs.

## 2026-09-30 — contrast-only figures, raw synchrony

- Power, synchrony and power-synchrony draw only word on - word off: one figure
  per analysis (a row per band plotted into that directory,
  fc.band_contrast_figure) in its own figure dir. Removed the lo/hi panels and
  measures (z_lo/z_hi, sync_lo/sync_hi, lo/hi power-sync r), `--measures`,
  `--conds`, `--style`, fc.roi_bar_panel, fc.cond_labels, plot_band_contrasts.py
  and figures/band_contrasts/. Synchrony compute writes only fc_mats/diff/.
- Synchrony is raw PPC by default (whole-brain changes show); `--zscore` restores
  the per-distance-bin z-score. Power-synchrony still z-scores.

## 2026-09-30 — longetal replication closed

Final longetal settings (config `longetal_params`): FR1, English only, monopolar
+ CAR, Desikan-Killiany -> Long subregions, 8-band Hilbert high gamma at 100 Hz,
blank -750-0 vs word 0-1600 ms, words averaged over sessions, uncorrected
per-timepoint t at p<1e-8. Reproduces Long's 25.3% (ours 28.6%) and her
per-region |t|, latencies and % enhanced outside the atlas-mismatched regions
(cuneus, lingual, medial frontal). A per-trial / autocorrelation-corrected test
gives ~3%. Open, not pursued: Talairach labels, per-band z-scoring.

## 2026-09-29 — longetal figure names; Long latency / % enhanced figure

- Hilbert responsiveness outputs now say which t-test they used:
  `_pertimepoint` (Long's, uncorrected) / `_pertrial` (was `_samples` / none).
  Juee file names unchanged.
- word_averaged_rows also returns Long's latency (sample of the absolute max of
  the average word response, z-scored to the blank) and its sign; new
  `long_peaks_*.png/csv`: latency and % enhanced of responsive electrodes per
  subregion, ours (mean ± SEM) vs Long's values (`LONG_PEAKS`: paper text for
  occipital, read off thesis Figs 2.6A/C otherwise).
- helper.bids_reader passes `device='ieeg'` (bidsreader only infers it for R*
  subjects, so every pyFR TJ*/UP* session failed the data check).
- run_streamed.sh: retry loop variable made local (it reset the batch index).

## 2026-09-28 — Juee full run: alpha + high gamma, contrast figures, streamed data

- config `runs`: alpha added next to high_gamma (word_on, multitaper, ppc).
- Snakefile: synchrony now waits for power (power -> synchrony ->
  power-synchrony). Juee figures drop the word-on / word-off panels
  (`--measures cohens_d`, `--measures sync_diff`, new
  build_power_synchrony `--conds diff`); longetal figures unchanged. New rule
  `band_contrasts` -> plot_band_contrasts.py: one figure per analysis
  (power, synchrony, power-synchrony), alpha row + high-gamma row, word on -
  word off, paired t via fc.roi_stats (one-sample t on the within-subject
  contrast, BH-FDR over ROIs) -> figures/band_contrasts/.
- run_streamed.sh: bipolar FR1+catFR1+pyFR is ~680 GB (205 GB free), so per
  batch of subjects: download -> prepare -> power, synchrony compute -> delete
  the batch's bipolar EEG; then snakemake plots from the cache. Resumable
  (logs/stream_done.txt); run under `caffeinate -is`.

## 2026-09-28 — longetal: CAR everywhere, English only; t-unit diagnosis

- longetal `depth_reference: car` (PI's reading) and new `english_only: true`
  (data_check records `english` from the WORD stim_file; FR1 has 13 Spanish
  sessions / 6 subjects). Full rerun: 304 sessions, 147 subjects, 13,080
  electrodes; 28.6% responsive per sample, 2.6% per trial (~1 h awake; the
  earlier 11 h was Mac sleep).
- Diagnostic (scratchpad, read-only): envelope autocorrelation inflates the
  per-sample t (variance inflation ~18 blank / 23 word); corrected per-sample
  2.7% ≈ per trial 2.6%. Long's mean |t| (MOG 39.4, fusiform 10.7) matches our
  uncorrected per-sample (40.8, 10.0), so her 25.3% is most likely uncorrected.
  8 vs 1 band: same per trial, ~1.7x larger per-sample t (8 narrow-band
  envelopes are ~3x more autocorrelated). Null simulation: 0.0% per trial,
  3.2% per sample false positives at p<1e-8.

## 2026-09-25 — longetal settings chosen from pilot; full recompute

- Pilot (12 subjects, % responsive per sample vs CAR baseline 15.9%):
  `hg_bands 8` 26.2%, `include_first_word` 19.7%, `include_incomplete_sessions`
  16.8%, `baseline full_isi` 11.2%; bipolar depths 17.3% (earlier pilot).
- longetal now: `depth_reference: bipolar`, `hg_bands: 8`,
  `include_incomplete_sessions: true`, `include_first_word: true`,
  `baseline: fixed`. All previous longetal results (full, smoke, simulations,
  pilots) deleted and regenerated.
- Full recompute (311 sessions, 149 subjects, 11,399 electrodes; ~11 h, run with
  `CML_DATA_SOURCE=local`): 28.4% responsive per sample, 3.5% per trial (Long
  25.3%). Occipital highest (MOG 77%, lingual 52%, fusiform 39%). Simulations:
  hg_null 0.0%, recovery tracks identity.
- Fixes: 8-band envelope cast to float64 before resampling; full_isi mask
  broadcast over channels; helper.get_eeg sample-rate check uses a 1e-9
  relative tolerance (R1006P_FR1_1 failed on float rounding only).

## 2026-09-25 — Scratch and downloads moved out of the repo

- `paths.scratch_dir` → `~/scratch/word_onset_analysis/scratch` (sibling
  `scratch.smokescreen`, `scratch.longetal`, ...); new `paths.bids_cache` →
  `~/scratch/word_onset_analysis/bids_data`, exported as `CML_BIDS_CACHE` by
  project_paths. Existing folders were moved, not recomputed. Figures stay in
  the repo.
- longetal `atlases: [ind.region]`: Desikan–Killiany (surface) labels for every
  contact, as Long did. Depths previously used stein → wb (volumetric), which
  labels many depth contacts "Cerebral White Matter" (dropped); DK gives the
  nearest cortical label.
- longetal `depth_reference: car | bipolar`: `bipolar` pairs adjacent contacts
  on each depth lead and keeps the common average for grids/strips only
  (get_eeg builds contact differences; data_check drops a pair if either
  contact is flat). Diagnostic on depth-only subjects: CAR suppresses depth
  responses, within-lead bipolar recovers them. Juee (default) path verified
  unchanged. Being piloted on 12 subjects before the full recompute.
- longetal settings for choices Long's text leaves open (defaults = current
  behaviour): `hg_bands` (1 = one 70–150 band-pass; 8 = mean amplitude over 8
  log-spaced Gaussian bands, frequency-domain Hilbert, Mesgarani-lab style),
  `baseline` (fixed pre_win; `full_isi` = each trial's whole blank from the
  previous word's offset, pre samples outside it set to NaN and skipped),
  `include_incomplete_sessions` (all sessions of subjects with ≥1 complete
  one), `include_first_word` (keep serial position 1). Piloted one at a time.
- Convention: "juee flags" = the default methods (bipolar, all experiments,
  multitaper, own windows/stats); their results are on hold and never
  overwritten. longetal results are wiped and regenerated on every method
  change. Full-cohort longetal now: 262 sessions / 150 subjects; responsive at
  p<1e-8: 2.7% (per trial), 13.2% (per sample), vs Long 25.3%.

---

## 2026-09-24 — longetal: Long et al. 2020 replication

`snakemake [all|simulations] --config longetal=true` (settings in config
`longetal_params:`; `WOA_LONGETAL` in project_paths; outputs `*.longetal`).
Default runs are unchanged.

- FR1 only; complete sessions only (≥300 WORD events, rule `incomplete_session`).
- Monopolar contacts (one "pair" per contact, distance 0; ECOG/SEEG channels
  only) + common average reference per sample over the kept contacts, applied
  after any simulated EEG so simulations see it too.
- No resample; `--fc-mode hilbert`: band-pass 70–150, Hilbert amplitude at the
  native rate, 500 ms buffer trimmed, envelope → 100 Hz, mean per window (or
  50 ms bins). Pickles store amplitude (`measure: amplitude`); change_dB and
  recovery use 20·log10.
- Windows: blank −750–0 ms vs word 0–1600 ms (not length-equalized).
- Only word_on events required. Responsiveness figure keeps regions with ≥50
  responsive electrodes (CSV keeps all). Power only, no synchrony.
- `exclude_lobes: [limbic, hippocampus, subcortical]` (Long excluded limbic and
  sublobar electrodes): those ROIs map to None under longetal.
- `--t-unit {trial,sample}` (plot stage): Long doesn't say whether the
  responsiveness t-test used trial means or every envelope sample. Hilbert
  pickles now also store `cohens_d_samples` / `n_{lo,hi}_samples`. Smoke:
  6.6% responsive per trial vs 19.3% per sample (Long 25.3%).
- `--combine {d_mean,word_average}` (longetal default word_average): Long
  averaged each word over repeated sessions before testing. Hilbert pickles
  store per-event envelopes (`env_lo`/`env_hi`, float32) and words (`items`);
  `word_averaged_rows` averages per word within subject (labels present in all
  sessions), then d across words or samples. `get_eeg` now labels each epoch
  with its position in the input events (was 0..n-1), so dropped events keep
  their identity. Smoke: 23.1% responsive (word_average, sample) vs Long 25.3%.
- `long_regions.csv`: approximate map from our region names to Long's 16
  subregions (hemispheres pooled); used for longetal `--fine-labels`.
  `exclude_regions: [posterior cingulate gyrus]` (limbic in her atlas).
- `get_eeg` drops events whose clip isn't fully inside the recording before
  epoching (MNE raised instead; truncated OpenNeuro EDFs, e.g. R1156D, R1161E).

---

## 2026-09-24 — Recovery curves

- `sweeps:` in `config/simulation_config.yaml` expand (simulate_eeg loader) to
  one tag per planted value: power gain 1–4 (0–12 dB) and frontal PPC 0–0.99,
  each with and without pink noise. `snakemake simulations` runs them
  compute-only and `plot_recovery.py` draws measured vs planted →
  `<figures>/simulations/recovery.png`.
- Smoke result: noise-free power on the identity line; noisy power below it
  (pink noise shares the band); PPC slightly below identity mid-range (≈0.46 at
  0.5) with or without noise; non-target electrodes 0 throughout.

---

## 2026-09-23 — Snakefile, smokescreen, simulations, no log power

- **Snakefile** runs prepare → ROI power + ROI synchrony → power-synchrony for
  each config `runs:` entry. `--config smokescreen=true` = first 3 subjects,
  outputs under `*.smokescreen` (`WOA_SMOKESCREEN` in project_paths).
  `profiles/default` sets the greedy scheduler (default solver is x86-only).
- **`snakemake simulations`**: `--simulation-tag` on all build scripts; EEG is
  replaced by a `config/simulation_config.yaml` generator, pickles go to
  `<scratch>/sim/<tag>`, figures to `<figures>/simulations/<tag>`. New tags:
  `hg_null`, `hg_power_frontal` (70-150 Hz gain after onset, frontal only),
  `hg_ppc_frontal` (110 Hz phase coupling after onset, frontal only).
  Smoke result: effects recovered in frontal only (power d ≈ +5.8, synchrony
  +1.0), null ≈ 0 everywhere — after the buffer fix below.
- **`real_data_buffer_ms` 50 → 500, and build_roi_power now uses it** (it loaded
  0 ms for multitaper, ~45 ms for Morlet). The 4 Hz-wide 100/120/150 Hz notches
  ring for a few hundred ms; with the windows 0–50 ms from the clip edges, null
  power read d ≈ -0.08 in every ROI. Changes every prepost result.
- All simulation code moved from `helper.py` to `simulate_eeg.py`.
- **Power is no longer log-transformed** (PI): Cohen's d on raw band power.
  Pickle keys `log10_lo/hi` → `pow_lo/hi`, so old pickles recompute.
- `fc.run_sessions` writes `<scratch>/logs/<stage>_errors.log`, one capped line
  per failed session, overwritten each run.

---

## 2026-09-21 — OpenNeuro / BIDS data; no cluster dependency

The pipeline no longer needs rhino. Data comes from CML's public BIDS datasets
on OpenNeuro through `bidsreader` (the BIDS counterpart of cmlreaders) and
`cml_data.py` (S3 listing / download / cache, copied verbatim from
COGS4290_DataMemoryBrainsSolutions `grader-autograder`); parallelism is a local
process pool (`--workers N`) instead of cmldask/SLURM. Verified end to end on
R1111M FR1 (OpenNeuro `ds004789`): prepare_sessions → build_roi_power →
build_roi_synchrony → build_power_synchrony, single- and multi-worker.

### Session key

`(sub, exp, sess)`. BIDS has no localization/montage, so `loc`/`mon` are gone
from `ftag`, `get_dfrow`, `sid` tuples, `sess_list_df*`, `excluded_sessions.csv`,
`unrecoverable_sessions.csv` and the exclusion logs. Old pickles / session
lists are not readable by the new code.

### Data loading (`helper.py`)

- `bids_reader(dfrow)` → `CMLBIDSReader` for the session, fetching its files on
  first use; `prefetch_bids(dfrows)` fetches a list up front (used before any
  multi-worker run so workers never download).
- `get_eeg` epochs the bipolar recording with `mne.Epochs` on the events'
  `eegoffset` (= BIDS `sample`) and returns the same `(event, channel, time)`
  PTSA TimeSeries as before, in microvolts with time in ms, channels in
  `get_pairs` order. Repeated onsets (WORD + its PRE_WORD copy) are epoched
  once and expanded. Events whose clip would run off the recording are dropped
  from both the EEG and the mask (reported), where cmlreaders asserted.
- `load_pairs_table(reader)` builds the pairs table from
  `load_combined_channels(acquisition='bipolar')` in the column vocabulary the
  pipeline reads: `label`, `contact_label_1/2`, `type_1/2` (D/G/S from the BIDS
  `description`), `mni.x/y/z` (pair centroid, MNI152NLin6ASym), `distance`,
  `stein.region` / `wb.region` / `ind.region`, `hemisphere`.
- **A pair takes contact 1's atlas label, or contact 2's when contact 1 has
  none.** cmlreaders' pairs.json looked the atlas up at the pair midpoint;
  BIDS has no pair-level lookup, so pairs straddling two regions can be
  labelled differently from the cmlreaders pipeline. Checked on R1111M FR1
  ses-0 against the cmlreaders test fixtures (2026-09-22): identical 141 pairs
  and per-contact labels (100/100), identical WORD onsets (288/288); Burke ROI
  agrees for 129/141 pairs, fine region for 110/141. The misses are the
  midpoint-vs-contact rule plus main's grid cascade taking `dk` where BIDS
  takes `ind`. Monopolar contacts carry the same labels in both, so a
  monopolar analysis regionalizes identically.
- Regionalization cascades trimmed to the three atlases BIDS carries:
  depths `stein → wb`, grid/strip `stein → ind`; `n/a` is a missing-label
  sentinel. The localization-table merge is gone.
- Removed: the cmlreaders loader + NFS retry, the legacy PTSA/`TalReader`
  path (`/data/eeg`), `get_localization`, `coerce_unhashable_event_fields`,
  `eeg_data_source` plumbing in the simulation hooks.

### Session preparation

- `data_check.py` rewritten: the session list is every (sub, exp, sess)
  OpenNeuro lists for FR1/catFR1/pyFR (`cml_data.session_dataframe`); the
  per-session check loads the pairs table and one WORD-locked clip through the
  production loader, drops flat pairs by scanning the recording, checks the
  phase path, writes `electrode_information/pairs/<ftag>_pairs.json`. Gone:
  the hard-coded 284-row cohort list, the curated `channels_to_drop` table
  (pairs ARE the recording's channels now), the `.mat`/`/protocols` readers,
  the mstime/eegoffset consistency check (BIDS `sample` is derived from onset).
- `load_events.py` and `match_events.py` (the stage-2 event writer this repo
  imported but did not contain) are ported from fc_methods_comparison_cml
  `riley-thesis`. `MatchedEvents.load_events` adapts BIDS events to the CML
  schema (`type`=trial_type, `mstime`=onset·1000, `eegoffset`=sample,
  `rectime`=response_time·1000, `trial`=list, one constant `eegfile`). The
  per-session `R1171M` unix-mstime fix was dropped (BIDS onsets are
  recording-relative); the cmlreaders `correct_retrieval_offsets` /
  `sort_eegfiles` corrections are assumed applied by the BIDS conversion.
- `prepare_sessions.py`: `--workers N`, `--subjects ...`; the new-experiment
  cohort (`--newexps`, ICatFR1/IFR1/RepFR1, `presentation_times.py`,
  `RepFR1_session_presentation_times.csv`, `newexps_overrides`) is removed.

### Dispatch

`fc.run_sessions(fn, items, desc, workers=1, ...)` (process pool) replaces
`run_sessions_local` / `run_sessions_cluster`; `run_compute_stage` and
`prepare_sessions` use it. `dask_client.py`, `cluster.py`, `scripts/env.sh`
and every `--local/--n-workers/--mem/--walltime/--cluster-log-dir/--cluster`
flag are gone; `--workers N` everywhere.

### Geometry

Every contact is in one space, so `pair_xyz_lead(dfrow)` → `(xyz, lead)` from
`mni.*`, and `pair_distance_mask` no longer takes `is_depth` /
`drop_cross_type` (the flag is removed from all scripts). The cmlreaders
contacts-table MNI cache and the duplicate geometry code in
`plot_phase_conn_distance.py` are deleted.

### Config

`config.yaml` / `project_paths.py` reduced to what this repo reads:
`paths.{scratch_dir, exclusion_counts, unrecoverable_sessions_csv}`, bands,
behavior lists, signal-processing constants, `computation_metrics`. Removed:
`python_env_path`, `cluster`, `compute_profiles`, `smokescreen*`,
`newexps_overrides`, `case_study`, the thesis results/intermediate path tree,
`seed_offset`, `behaviors:` per-beh block, and the corresponding constants.
Dependencies are pinned in `requirements.txt` (ptsa and bidsreader from
GitHub).

### Known gaps

- OpenNeuro coverage vs the rhino cohort (2026-09-21): FR1 149/153 subjects,
  catFR1 31/33, pyFR 42/80. The conversion fix is on rhino, not yet released.
- `ri` events fall below the 10-event threshold on many sessions (unchanged
  behaviour; `ri` is not a required behavior).
- `visualize_phase_connectivity.ipynb` still builds `loc`/`mon` dfrows.
- The `aec_envelope` simulation DGP imports `fc_aec_dgp`, which this repo
  never contained (it lives in fc_methods_comparison_cml `sim/`).

---

## 2026-08-17 — High-gamma band + Morlet FC mode

Adds a high-gamma analysis band and an alternate Morlet (time-resolved)
spectral estimator alongside the existing multitaper path.

**Design rule throughout: default behaviour is unchanged.** Every existing
result stays bit-identical and no pickle needs recomputing or migrating. The new
band, the new estimator, and harmonic notching are all opt-in.

---

### 1. Parameters (config/config.yaml)

| key | value | new? | effect when left at default |
|---|---|---|---|
| `bands.high_gamma` | `[70, 150]` | new | none — nothing selects it unless `--band high_gamma` |
| `notch_harmonics_up_to_hz` | `null` | new | none — fundamental-only notch, historical behaviour |
| `fc_mode` | `multitaper` | new | none — existing estimator |
| `cwt_fnum` | `6` | new | Morlet path only |
| `cwt_morlet_reps` | `5` | new | Morlet path only (Rao's value) |
| `cwt_buffer_n_sigma` | `4.0` | new | Morlet path only |

Unchanged: `gamma [70,110]`, `resample_hz 500`, `min_sample_rate_hz 499`,
`mirror_buffer_ms 1000`, `real_data_buffer_ms 50`, `mt_bandwidth 2`.

### Why `high_gamma` is separate from `gamma`

`gamma [70,110]` is a **filter** band — the PAC amplitude band and the AEC/AEC-c
pre-envelope filter — whose 110 Hz upper edge is set by MNE stopband fitting,
not by scientific interest. `high_gamma [70,150]` is an **analysis** band.
Merging them would silently change existing AEC/PAC results.

### Why 70–150

Field-standard high gamma, and the range Long et al. use on this same dataset,
so the two are directly comparable. Geometric centre `sqrt(70*150)` = 102.5 Hz —
i.e. centred at ~100 Hz on the log-frequency axis Morlet wavelets tile, which is
the only sense in which "centred at 100" is meaningful for a wavelet bank.

Nyquist is safe with no new guard: sessions below 499 Hz native are already
excluded upstream (`min_sample_rate_hz` → `data_check` reason `sub_500hz`), so
every retained session has Nyquist ≥ 249.5 Hz and the resample to 500 Hz never
upsamples.

### Why `cwt_buffer_n_sigma = 4.0`

Buffer is derived from the Morlet Gaussian width, σ = `morlet_reps/(2πf)`, so it
scales with frequency instead of being a fixed constant (5σ is 995 ms at 4 Hz
but only 57 ms at 70 Hz — no single number serves both).

At 4σ and fmin = 70 Hz the requirement is **45.5 ms/side**, which the existing
`real_data_buffer_ms: 50` already covers, leaving **9.1 ms of clean separation**
between the buffered `word_on` pre/post windows. So `PREPOST_SPEC` needs no
change: `pre_win (-700,-100)` and `post_win (0,600)` both stay 600 ms,
`equalize_time_length` stays a no-op, and stimulus onset stays at t = 0.

5σ would have needed 113.7 ms against a 100 ms gap, forcing a window change, in
exchange for reducing leakage from 1.1e-7 to 1.4e-11 **in power**. Not worth
23 ms of analysis window.

---

### 2. Methods changed

### `helper.notch_filter` — new `harmonics_up_to_hz` argument

Signature: `notch_filter(eeg, sub, harmonics_up_to_hz=None)`. Backwards
compatible; `None` = fundamental only = historical behaviour.

When set, notches harmonics at ±2 Hz each — the convention already assumed by
`wavelet.Wavelet.MakePlot`, which plots 58–62, 118–122, 178–182.

**Notching is site-uniform.** It removes the union of *both* mains standards'
harmonics for every subject, not just that subject's own fundamental. Per-site
notching would give subjects different effective passbands: a Freiburg (50 Hz)
subject loses 100 and 150 Hz, a US (60 Hz) subject loses 120 Hz. Within
`high_gamma` that is 10% vs 5% of the band, **and the German hole sits at the
band centre**. Group-averaging such subjects means averaging different frequency
content, so an apparent site difference could be a filtering artifact. The union
costs 15% of the band for everyone, but every subject contributes an identical
passband.

For `high_gamma`, set `notch_harmonics_up_to_hz: 150` — that notches exactly
{100, 120, 150}. Larger values only add pointless passes at 180/200 Hz.

> **Not setting this while analysing high gamma is a silent failure mode**: the
> band fills with mains, worst at Freiburg where contamination lands on 100 Hz.

### `helper.get_beh_eeg`

Now passes `NOTCH_HARMONICS_UP_TO_HZ` through to `notch_filter`. No behavioural
change at the default `null`.

### `build_roi_power.run_sess_power` — Morlet estimator

Takes `fc_mode`. `cwt_morlet` selects `band_power_morlet` instead of
`band_power`; both return raw per-event per-channel power `(E, C)`, so they are
drop-in alternatives and the caller's log10 / Cohen's d chain is untouched.

Morlet needs real data either side of the analysis window, so `run_sess_power`
widens each window by `fc.morlet_buffer_ms` before slicing and
`band_power_morlet` trims it back off after the transform — no analysed sample
sits inside the wavelet edge artifact. `n_win_samples` records the *trimmed*
length. For prepost behaviours it also calls `assert_windows_separable`, so a
band or window change that would make the buffered pre/post windows overlap
fails at compute time rather than silently.

`band_power_morlet` uses the same PTSA primitive as `helper.get_power`
(`MorletWaveletFilter(width=5, output='power', complete=True)`) but does not
call it: `get_power` is specialised for Rao's 1000 ms mirror-buffered theta
clips, hardcoding a 1000 ms buffer clip that would erase a 600 ms word_on
window, and folding in log10 and an across-event z-score at the wrong point in
this chain.

Verified on synthetic data with a 100 Hz signal in one channel of six: both
estimators pick the same channel, signal/noise power ratio 26.6 (multitaper)
vs 23.3 (Morlet).

### `fc_comparison_functions.compute_spectral_fc` — cwt grid default

The `cwt_morlet` branch previously defaulted to `np.arange(fmin, fmax+0.5, 1)`.
For 70–150 that is **81 wavelets**, but a 5-rep Morlet at 100 Hz has ~40 Hz
half-power bandwidth, so those estimates are near-duplicates. Now defaults to a
log-spaced bank via `default_cwt_freqs`.

Measured on 16 channels × 40 epochs: **2.83 s → 0.13 s (22× faster)**, grid
`[70, 81.5, 95, 110.6, 128.8, 150]`.

Only affects the `cwt_morlet` branch, which nothing called before this work. The
`multitaper` branch is untouched.

---

### `build_roi_power` — latency bins (`time_bin_ms`, default 50)

`band_power_morlet(..., bin_ms=)` returns `(E, C, n_bins)` instead of `(E, C)`,
binning with Rao's own `helper.timebin_power_timeseries` — the function behind
his 200 ms epochs. `run_sess_power` then computes Cohen's d independently within
each bin, giving **d as a function of latency**, stored as `cohens_d_bins`
`(n_ch, n_bins)` plus `bin_centers_ms`.

50 ms rather than Rao's 200 ms because high gamma affords far more temporal
resolution: a 5-cycle Morlet at 70 Hz has sigma = 11.4 ms, so 50 ms bins are
~4.4 sigma apart and effectively independent. (Rao's 200 ms bins at 3 Hz sit
INSIDE a 265 ms sigma, so his adjacent bins are correlated — his time axis is
oversampled relative to what his wavelets resolve.) 50 ms also separates the
early latencies Long et al. report on this dataset — bitmap 40 ms,
orthographic neighbourhood 80 ms, word frequency 120 ms — which 100 ms bins
would merge. Floor is ~25 ms (~2 sigma at 70 Hz).

Bins apply only to `fc_mode: cwt_morlet` AND prepost behaviours; multitaper has
no time axis, and en/rm contrast two event groups in one window so there is no
pre/post time course to resolve. 600 ms windows divide evenly into 12 bins.

Verified: a 100 Hz burst planted at 200-300 ms peaks in the bins centred at 225
and 275 ms; the noise channel stays flat.

Pickles also gained provenance keys (`fc_mode`, `notch_harmonics_up_to_hz`,
`morlet_reps`, `cwt_fnum`, `buffer_ms`) so a consumer can tell what produced a
file without inferring it from the path.

### `--min-electrodes` unified at 3

`build_roi_power` default 2 -> 3, matching `build_roi_synchrony`, so the power
and synchrony figures admit the same (subject, ROI) cells. Plot-stage only — no
recompute. `build_power_synchrony` keeps `MIN_ELEC_CORR = 5`, which is a
different quantity (electrodes entering a Pearson r across electrodes; an r from
3 points is not meaningful).

### Morlet figures land in `<out-dir>/cwt_morlet/`

All three scripts, mirroring the `<band>__cwt_morlet` split on the compute side.

### Latency stage in `build_roi_power` (Morlet only)

`run_latency_stage` -> `collect_bin_table` -> `subject_roi_bin_table` ->
`bin_stats` -> `plot_time_course`. Reads `cohens_d_bins` from the pickles and
emits a small-multiple figure (one panel per ROI, mean d +/- SEM vs latency,
significant bins marked) plus two CSVs. Runs automatically in the plot stage
when `--fc-mode cwt_morlet`; no-ops for multitaper. Applies the same
`--min-electrodes` floor as the collapsed figure so both describe the same cells.

`bin_stats` is a one-sample t per (ROI, bin) with BH-FDR over the whole
ROI x bin grid. **Interim**: the principled test for a contiguous time grid is
TFCE (Rao's `tfce.py`, the machinery behind his Fig 4B). BH ignores that
neighbouring bins form clusters rather than independent tests, so it will miss
temporally extended-but-weak effects TFCE would find.

Verified on synthetic data: an effect planted at 100-250 ms in one ROI is
recovered at exactly the 125/175/225 ms bins, with no false positives elsewhere.

### Morlet grid no longer lands on a notched line (`nudge_off_notches`)

`default_cwt_freqs(70,150,6)` ended at exactly **150.0 Hz** -- the German 3rd
harmonic, which `notch_harmonics_up_to_hz: 150` removes. One of six wavelets was
centred on a hole. Offending centres now shift to the stopband edge
(150.0 -> 153.5). Any Morlet pickle computed before this is stale.

### Windowed multitaper latency axis (`band_power_windowed`, `mt_window_ms`)

Gives the multitaper path a time course on the SAME bin centres as Morlet, so
the two are comparable bin for bin. Windows are centred on Morlet's centres and
stepped by `time_bin_ms`, not by `mt_window_ms`.

Two constraints surfaced while building it, both consequences of multitaper
being CONSTANT-BANDWIDTH (unlike Morlet, constant-Q — see the buffer note):

1. **50 ms windows are unusable.** Resolution is 1/T and the NW=2 half-bandwidth
   is NW/T: at T=50 ms that is 20 Hz resolution and a 40 Hz half-bandwidth, so
   the whole 80 Hz band collapses into ~one resolution element. 200 ms is the
   floor. Multitaper gains no time resolution by moving up in frequency.
2. **`mt_bandwidth: 2` is illegal below ~500 ms.** MNE's normalized half-
   bandwidth is NW = T*bw/2 and it refuses NW < 0.5; 2 Hz over 200 ms is NW=0.2.
   Fixed by holding the TIME-BANDWIDTH PRODUCT constant instead of the bandwidth
   in Hz: `bw_win = bandwidth * dur/window`, so 600 ms @ 2 Hz and 200 ms @ 6 Hz
   are both NW = 0.6 — identical taper count and estimator shape. The spectral
   smoothing in Hz necessarily differs (2 -> 6); that is the uncertainty
   principle, not a choice.

Bins whose full window falls outside the analysis window return NaN rather than
being truncated (a shorter window has different resolution and is not comparable
to its neighbours). For 600 ms / 50 ms bins / 200 ms windows that is centres 25,
75, 525, 575 — leaving 8 comparable centres at 125-475 ms.

**Effective temporal resolution is `mt_window_ms` (200 ms), not `time_bin_ms`
(50 ms).** The axis is merely SAMPLED at 50 ms; consecutive windows overlap by
150 ms. Morlet's 50 ms bins are ~4.4 sigma apart at 70 Hz and effectively
independent; these are not. This is a cross-check on the Morlet time course, not
an equivalent measurement, and must be labelled as such wherever both are shown.

Verified: a 100 ms burst at 200-300 ms peaks at the 275 ms bin under BOTH
estimators, but Morlet confines it to two bins (SNR 44/51) while multitaper
spreads it over ~250 ms (SNR 4/17/31/31/18/5) and loses peak amplitude to
within-window averaging.

### 3. Additions

All delegate to existing modules — no new Morlet math.

| function | file | delegates to |
|---|---|---|
| `band_dirname(band, fc_mode)` | `fc_comparison_functions.py` | — |
| `default_cwt_freqs(fmin, fmax, fnum, morlet_reps)` | `fc_comparison_functions.py` | `wavelet.Wavelet(...).freqs` |
| `morlet_buffer_ms(fmin, morlet_reps, n_sigma)` | `fc_comparison_functions.py` | `Wavelet.get_morlet_width` |
| `assert_windows_separable(pre_win, post_win, fmin, ...)` | `fc_comparison_functions.py` | `morlet_buffer_ms` |
| `FC_MODES` tuple | `fc_comparison_functions.py` | — |
| `band_power_morlet(seg, sf, fmin, fmax, fnum, morlet_reps, buf_samples)` | `build_roi_power.py` | PTSA `MorletWaveletFilter` |
| `NOTCH_HARMONICS_UP_TO_HZ`, `FC_MODE`, `CWT_FNUM`, `CWT_MORLET_REPS`, `CWT_BUFFER_N_SIGMA` | `project_paths.py` | config |

`assert_windows_separable` raises (not warns) when the buffered pre/post windows
would overlap: overlap means the same samples inform both arms of a contrast,
manufacturing agreement between conditions that must be independent.

### Output-path separation

`band_dirname` keeps the two estimators from colliding:

```
multitaper  ->  <beh>/fc_mats/<cond>/high_gamma/
cwt_morlet  ->  <beh>/fc_mats/<cond>/high_gamma__cwt_morlet/
```

Multitaper returns the bare band name, so **every existing path and pickle stays
where it is**. Without this, a Morlet run would silently overwrite multitaper
results for the same band/behaviour.

---

### 4. CLI

`--fc-mode {multitaper,cwt_morlet}` added to all three scripts, defaulting to
`fc.FC_MODE` (config).

| script | role | status |
|---|---|---|
| `build_roi_power.py` | computes power | **fully live in both modes** |
| `build_roi_synchrony.py` | computes phase FC | flag parsed; `cwt_morlet` **exits with an error** (estimator not threaded) |
| `build_power_synchrony.py` | **consumes only** | flag selects which pickles to read |

`build_roi_synchrony.py` refuses `--fc-mode cwt_morlet` rather than running:
its estimator is still multitaper, so the run would write multitaper numbers
into a directory labelled `cwt_morlet`. Failing loudly beats a mislabelled
pickle.

Note `build_power_synchrony.py` computes nothing — its lines 100/109 are
`SystemExit` messages instructing you to run the other two first. Its flag is a
path *selector*, not a compute option.

---

### 5. Verified

- config loads; `high_gamma (70,150)`, `gamma (70,110)` intact
- `fc_comparison_functions` and `helper` import cleanly
- both FC modes run on synthetic data with a known 100 Hz phase-locked pair:
  multitaper PPC 0.132, Morlet PPC 0.754, both ≈0 for the noise pair
  (Morlet higher because multitaper averages the whole band including
  noise-only frequencies)
- 22× grid speedup measured
- `assert_windows_separable` fires correctly at 5σ, passes at 4σ
- all three `--help` invocations parse

Not run: anything against real EEG (no data access from this session).

---

### 6. Not done yet

1. **`fc_mode` threading for the FC path.** Done for power
   (`run_sess_power`); still needed for `build_roi_synchrony.py`, which goes
   two levels deeper: `run_sess_phase_fc` → `compute_session_fc` →
   `compute_prepost_separate`, plus its five `cond_dir` call sites. Guarded
   until then.
2. **Time-resolved output** — the actual latency payload. `compute_spectral_fc`
   still does `out.mean(axis=-1)`. Planned route reuses existing functions:
   `helper.get_phase` → `helper.timebin_phase_timeseries(bin_width_ms=200)` →
   `fc.event_angles` → `fc.conn_from_z`, i.e. Rao's published method, with the
   200 ms binning supplying the latency axis.
3. **Vendor `tfce.py`** from `RaoEtal25JNeurosci` for time × frequency cluster
   statistics (his Fig. 4B machinery). `tfce_compute` is pure numpy +
   `skimage.measure.label`; the `xarray` / `BehavioralData` imports at the top of
   that module belong to other functions and do not need to come along.
4. **Call `assert_windows_separable` inside `compute_prepost_separate`** so a
   future window or band change cannot silently reintroduce buffer overlap.
