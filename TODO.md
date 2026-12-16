# On hold / to do

## Immediate instructions for setting up the repo (new computer)
1. `git clone https://github.com/pennmem/word_onset_analysis` (or `git pull`); branch `main`.
2. Python 3.12 venv: `pip install -r requirements.txt` (pandas, numpy, scipy, statsmodels, matplotlib, mne, ptsa,
   nilearn, snakemake 9). R with `lme4`, `data.table`, `MASS`. `tectonic` for the paper (`brew install tectonic`).
3. Edit `config/config.yaml` paths (`scratch_dir`, `bids_cache`, `word_norms`) for the new machine (macOS
   `/Users/${USER}/...` by default).
4. Paper: `cd paper && tectonic draft2.tex`. Its numbers are in the tracked results tables (`results/**/*.csv`,
   force-added 2026-12-16; `results/` is otherwise ignored, so `git add -f` any new table a run creates).
5. Rerunning anything needs the data: `run_streamed.sh` downloads from OpenNeuro (ds004789, ds004809, ds004865) and
   computes the session caches (~8 h); then `caffeinate -is snakemake paper` (~25 h, mostly the variance fits).
   Replots without the caches/pickles (`--from-pkl`, `curves.pkl`) are not possible on a new machine.

## Pick up here (2026-12-16, last day on the lab Mac)
State: draft2 (`paper/draft2.tex`, compile `tectonic draft2.tex` in paper/) is the reframed paper on the real rerun with
the screen fix (2026-12-15, `snakemake paper`, 31 h). Every cited number is from that run's CSVs. `results/` (24 GB) and
the session caches are not in git, except the 77 small real tables (force-added 2026-12-16). Pre-screen-fix results: `<scratch>/backup_prescreenfix_2026-12-10/`. New machine: Python 3.12
(pandas, numpy, scipy, statsmodels, matplotlib, mne, ptsa, nilearn, snakemake 9), R (lme4, data.table, MASS),
tectonic; paths in `config/config.yaml`; data on OpenNeuro (ds004789 FR1, ds004809 catFR1, ds004865 pyFR).

Open, from the 2026-12-16 revision list (framing/wording is done; these are not):
- Exclusions (item 11): say in Methods which exclusions follow lab convention or were fixed before the main contrasts
  (first position, unscored lists, pairs > 20 mm, flat channels, < 500 Hz, line-noise sessions); `% TODO` in Events.
- ISI text: Methods says 750-1000 ms; 142 FR1/catFR1 sessions (49 subjects, R1275D-R1425D, all 8 sites; R1374T,
  R1406M, R1415T have both kinds) run flat 775-1190 ms, and all 76 pyFR sessions are 800-1200 (2026-12-15 look at
  `results/variability/trials_high_gamma.csv`). Write the per-session ranges to a pipeline CSV, then fix the text.
  Riley called them outliers; the flat, hard-edged distribution says design. Optional check: long - short ISI
  (Fig. 5A-B) by session type.
- Waveform cut-off: S1 drawn to 800 ms (`plot_timing` xmax); single-event spikes remain at 650-780 ms (precentral,
  supramarginal, lateral occipital, amygdala), and 4A / 5A show one at ~700 ms. Cleanest: draw S1, 4A, 5A to 600 ms
  (the analysis window, as 5D). Cause: the screen is on window power (0-600 ms and the equal word-off window), so
  transients after 600 ms pass; numbers unaffected.
- Primary / secondary outcomes (items 6, 13; planning-app feedback, not adopted: the study is done). If wanted:
  gate = event share of high-gamma power with 95% CI (all regions pass: 8-23% outside occipital, delta-method CIs
  tiny); one BH family over regions for the occipital delay passed on, late-ISI -> power partial r and the recall
  power coefficient (2026-12-16 quick run: all q < .01 except hippocampus timing q = .18, frontal timing q = .015).
  A likelihood-ratio test of the event term needs refits without it (~1-1.5 days; frontal / temporal power 16-18 h).
- Robustness (item 12, as time allows): other response windows; peak / onset latency instead of cross-correlation;
  task variant and site as model terms; permutation null for the connectivity slope.
- Fig. 2C-D (item 15): mask sparse coverage or add a subject-count map; the maps show no uncertainty.
- Optional (items 16, 17): pre-word power -> recall without the response in the model (only if a stimulation-timing
  implication stays); preregistered replication of the facets in subjects recorded after the dataset cutoff.
- Simulation check (2026-12-16): no sim bias accounts for a reported result (timing / 5C / recall biases < 1 ms or
  < 0.01 r, or the planted signal). Δ word: the equal sim gives ~+0.01 outside occipital with no response, so the
  real parietal / temporal +0.015 / +0.020 stars in Fig. 2A are not a response (text says "changed little").
  Power plant's 5C previous-event r 0.12 = recall gain x neighbouring-recall correlation (planted); its late-ISI
  +0.009 = filter leakage from the planted buffer.
- Pipeline time: a full plot-stage rerun is ~25-31 h, nearly all the variance model (12 lme4 fits, 73 CPU-h; frontal and temporal power 4.3 M rows, 16-18 h each, ~11 GB each, so 3 at a time on 32 GB). Compute (download + Hilbert) is ~8 h, only when preprocessing changes. Largest-first scheduling is in (2026-12-16). Next: (1) time one small region with and without lmerControl calc.derivs (the Hessian behind the share CIs) to see its cost; (2) try MixedModels.jl (Julia, same model, typically much faster on large crossed random effects): validate shares on one region against components.csv.
- Older open decisions: Fig. 4B wording; "task <= 3%" definition (which terms); DENYLIST of 22 sessions; save the
  word random-intercept SD from a recall refit; He 2013 next to 5D in the Discussion (cited in the Introduction).

## On hold
- **Alpha vs high gamma across electrodes (2026-12-11).** Former panel S1B (`alpha_hg_across_electrodes.png`): alpha and high gamma agree on where an electrode responds more than on its sign. Dropped from the paper (alpha is not in the Results); revisit if alpha returns.
- **Late-ISI power -> latency (2026-12-11).** Quick look on the 12-08 recall table (region means, pre-screen-fix): late-ISI partial r with latency -0.016 to +0.006 vs +0.05 to +0.12 with power; previous latency -> latency +0.006 to +0.014 (frontal, temporal p < .01 uncorrected). Done the same day: Fig. 5C (plot_variance_structure state_figure), reliability-corrected.
- **Outlier screen everywhere (2026-12-08; do before the next full plot run).** The 10-MAD event screen
  (`plot_variance_structure.event_mask`) is applied in every analysis except the responsiveness test
  (`plot_latency.responsive`, all events) and the Fig. 2C site map (compute's all-event `cohens_d`). Decision: apply
  it there too (screened events -> responsive electrodes, and 2C d as `power_response` over usable events, at plot
  time; no compute rerun). Why it matters: without the screen (1.8% of event x electrode values), the smokescreen's
  Δ word outside occipital moved from slightly negative (temporal -0.042, parietal -0.031, q <= .025) to about 0
  (q >= .23), and limbic to +0.023 (q = .046): a few extreme events set the sign of a region's mean. Cost: free if
  done before the next full run (every plot stage reruns anyway for the 200-split averaging); after it, the
  responsive-electrode stages again (timing ~1 h, sites, recall ~3 h, variance latency fits) for real and every
  simulation tag. Check whether dropped events coincide across a session's electrodes (artifact signature).
- **Fig. 5D step at the late-ISI window (2026-12-07).** The other half's curves step up/down exactly at -300 ms: expected from sorting on that window, but halves can hold adjacent bipolar pairs sharing a contact (shared noise). Check: drop held electrodes sharing a contact with the sorted one.
  - Does bipolar referencing not cancel this already? (2026-12-08) It cancels noise common to a pair's two contacts (reference, far field), not noise local to one contact: contact 4's own noise enters both 3-4 and 4-5 (opposite sign, same power), so it is the montage that makes neighbouring pairs share it. Instantaneous only, so it can make the step inside the sorting window but not the 5D gap 200-400 ms away, nor 5C (each electrode's own late ISI). Same question for every held-out split (4A, 4B) and the connectivity pairs (4C excludes same-lead pairs).
- **Recall measurement-noise correction (2026-12-07; dropped 2026-12-11: figures show measured values; 2026-12-14: Fig. 6B shows each predictor's reliability, split-half r stepped up to all electrodes).** One reliability per region (subjects with more electrodes have more reliable means, so their correction is too large); the reliability's own uncertainty is not in the SEs (bootstrap over subjects if asked); limbic latency reliability 0.15, so its corrected +0.17 rests on a noisy reliability; per-coefficient division assumes uncorrelated noise between predictors (cross r between halves 0.01-0.02).
- **50 Hz harmonic notches (2026-11-20).** `helper.notch_filter` notches 100 and 150 Hz (50 Hz-mains harmonics,
  for Freiburg sites) in every subject, but none of the 361 analysed subjects is from Freiburg: all are 60 Hz US
  sites. Removes 4 Hz at the centre of the 70-150 Hz band for nothing. Fixed in code 2026-12-01 (each subject's own mains
  family; compute VERSION single_pass_9); recompute and every simulation tag pending. Done: every cached pickle is single_pass_9 (checked 2026-12-14). `compute.MAINS_HZ` still leaves
  50 / 100 Hz out of the spectrum bins (paper only).
- **ISI design per session (Riley, 2026-11-19).** 148 of 931 sessions labelled 750-1000 ms (48 subjects,
  R1275D-R1425D, catFR1/FR1; 8 subjects have both kinds) have ISIs spread evenly over ~780-1180 ms, a design,
  not stray pauses (only 1 word in all data > 1300 ms, 5.3 s). Session-median splits (3A-C) are unaffected; the
  `blank` mixed model's `hi + 40` cut drops ~1/3 of these sessions' words; paper methods say 750-1000. Decide:
  relabel design per session (observed range) and fix the methods text; check the task build / Riley.
- Done (2026-10-21): region labels for depth contacts without a volumetric label now come from
  Riley's imaging-label database (recover_labels.py, copied to <scratch>/imaging_label_recovery;
  white matter / ventricles stay unlabelled); the MNI-neighbour labels only fill pairs the
  database lacks (13%). Before: ~3,600 neighbour-labelled pairs were white matter per the
  database. All region-based figures replotted.
- **Time-locked (evoked) component in synchrony.** PI: ERP subtraction is not the answer;
  review how the literature handles stimulus-locked effects in phase / envelope coupling.
  Currently `subtract_erp: false`. Also covers the early high-gamma AEC-c hubs (0–200 ms,
  within-region pairs), which may be a shared stimulus-locked envelope rise.

## Gap / prior work (2026-11-11 search; verify before citing)
- Long vs short pre-stimulus period (Fig. 3A) is known in visual cortex: short ISI -> smaller visual-cortex response,
  recovery with longer ISI (Groen et al. 2022 J Neurosci, ECoG broadband; Brands et al. 2024 PLoS Comput Biol, slower
  recovery in higher visual areas); V1 high gamma (80-150 Hz) smaller after shorter ISI, more prior stimuli and lower
  pre-stimulus high gamma ("refractory"; Asano group, 2011 abstract / PubMed 21945696 -- confirm). Contrast: stimulus
  on vs baseline, flashes / images, not words in a memory task.
- Drift / autocorrelation (Fig. 3B neighbours): Manning et al. 2011 PNAS (pattern similarity, context reinstatement at
  recall); Folkerts et al. 2018 Nat Commun (temporal-lobe drift); Kulkarni & Lega (eLife reviewed preprint 90576,
  representational drift and boundaries in free recall). All multivariate pattern drift tied to memory; Fig. 3B is
  univariate response-size carry-over. Riley also mentioned a Broitman paper (scalp EEG context reinstatement found;
  check which one he meant).
- Ongoing vs evoked: He 2013 J Neurosci (fMRI, negative interaction); He & Zempel 2013 PLoS Comput Biol (ECoG,
  inverted-U pre- and post-stimulus vs behaviour); iEEG variability quenching blended with pre-stimulus dynamics
  (Commun Biol 2021). Circularity caution when correlating pre-stimulus and evoked activity of the same signal.
- Memory-relevant brain state: Ezzyat et al. 2017 Curr Biol / 2018 Nat Commun (encoding-state classifier, closed-loop
  stimulation) -- the multivariate precedent for "state predicts recall".
- No single-trial variance decomposition of the iEEG word response found (subject / electrode / event).

## Paper: references to check
- Edwards et al. 2009: confirm it supports "high gamma is broadband, not an oscillation" (Power Methods).
- Azarion et al. 2014: confirm it is the right citation for volumetric (depth) vs surface (grid/strip) labels.
- Lenth_2025 (emmeans): cited as R package v1.10.3 (installed version); update the year/version if re-run.
- Supplementary table (ADD): anatomical label -> 12-region mapping (region_to_burke_lobe.csv).
- Regional differences (2026-12-03; review, then add to the paper's Discussion; verify each claim and contrast before citing):
  - Murray et al. 2014 (Nat Neurosci; monkey single units, spontaneous activity): intrinsic timescales lengthen from sensory to association cortex -> carry-over largest in parietal / frontal (5C).
  - Gao et al. 2020 (eLife; human iEEG, rest): the same timescale hierarchy in human cortex (5C).
  - Honey et al. 2012 (Neuron; ECoG broadband power, story listening): higher areas accumulate information over longer windows (5C).
  - Cohen et al. 2008 (NeuroImage; fMRI, reading / word on): dorsal parietal recruited when reading turns serial, word-length effects -> long - short parietal power (6A).
  - Woolnough et al. 2021 (Nat Hum Behav; iEEG, reading / word on): lexical frequency effects in ventral occipitotemporal cortex -> rare words more power, later (6A); check the timing claim.
  - Uncapher & Wagner 2009 (Neurobiol Learn Mem; fMRI, encoding): dorsal parietal positive, ventral parietal (angular / supramarginal) negative subsequent-memory effects -> why pooled parietal is noisy.
  - Burke et al. 2014 (NeuroImage) and Kucewicz et al. 2019 (iEEG, free-recall encoding / word on): order of the average high-gamma response from visual to higher cortex (4A); check the exact ordering.
  - Gelman & Stern 2006 (Am Stat): "significant vs not" is not a difference -> report one gradient test, not a ranking of regions.

## Proposal (variability of the word response): to confirm
- Rerun with the 0-600 ms latency (2026-12-03 window change): 2B latency variance fits (6) and the 5B recall model; text numbers for both after.
- Fig. 2A occipital high-gamma (2026-12-04 every-electrode fit): (1|region) variance 8.56 (85% share) vs subregion means 0.09-0.69 d (5 subregions); a failed fit. Refit occipital high gamma before using 2A; other power fits have region shares <= 0.008.
- Fig. 1C: a few responsive electrodes have a mean latency near or below 0 ms (template half-max + a lag down to -200 ms); likely weak responses where the cross-correlation is unreliable. Check before the paper (e.g. drop electrodes whose average curve peaks below a threshold).
- Fig. 3B (connectivity vs latency difference, zero lag): with lags allowed, the best lag did not follow the latency difference (Spearman 0.03): shared fluctuation, not a delayed copy; word it so in the paper.
- Fig. 3B (large - small latency): with the 0-600 ms window-mean sort, frontal -16 / parietal -23 ms; sorted by the peak of the other half (2026-12-03) no region differs (|lag| <= 10 ms). The window mean counted late, long responses as small, so the earlier effect is likely that artifact. Decide whether a null panel earns its place in Fig. 3.
- Fig. 4A after the 2026-12-01 recompute: frontal 23 -> 11 ms (n.s.), limbic 27 -> 12 (n.s.), hippocampus 40 -> 22 (q = .10); occipital 32, temporal 27, parietal 30 (q < .001). Frontal's 11 ms is below its 5-95% range over the 50 seeds of the old data (19-31 ms), so it is not the seed: the recompute changed it. Suspect: the per-electrode template behind the sort latency (single-event latencies r = 0.79 old vs new); the notch and positions 13-15 change power only slightly. 200 splits on the current data (2026-12-03): frontal 10 ms (95% of splits 2-17, positive in 99%, q < .05 in 15%), so the drop is the recompute, not the split.
- Regions are lobes pooled over all their subregions; the 30-subject threshold only decides which subregions get their own panel (S2). Responsive electrodes per lobe: limbic = 62% parahippocampal, 22% insula, 14% amygdala; parietal = superior parietal 26%, supramarginal 19, inferior parietal 18, postcentral 17, angular 10, precuneus 6, posterior cingulate 4; frontal = precentral 29%, middle frontal 27, inferior frontal 20. Subregions with >= 30 responsive subjects: 15; >= 25 adds none; >= 20 adds superior frontal (21), postcentral (24), inferior parietal (22), angular (21). All electrodes (Fig. 1): every parietal subregion has >= 83 subjects.
- Fig. 1C (shared moment per site): strongest in lateral / superior temporal and lateral frontal-central cortex, not in visual cortex. Before the paper: does it hold for depth (sEEG) contacts vs surface grids, and during the ISI (word-off) window? Surface temporal / frontal edges are where muscle activity reaches high gamma most; superior temporal is also auditory cortex (ambient sound). Responsive vs non-responsive medians are descriptive so far (no test).
Status 2026-11-06. Memory analyses on hold (DeHaan 2026 thesis ch. 3 covers task structure in the SME);
connectivity is Aim 4 since 2026-11-08 (paper's synchrony figures; variance split planned). These items are kept here, not
in the proposal text. Every model or analysis choice and its run cost goes to the user before running.

**Data coverage (what does not use all the data yet)**
- Variance model (Figs. 1B, 1C group row, 2A; rechecked 2026-12-01): all 361 subjects, but at most 5 random electrodes
  per subject x lobe (seed 0). Power: frontal 19% of electrodes, temporal 20%, parietal 36%, limbic 45%, occipital 55%,
  hippocampus 66%. Latency: frontal 69%, occipital 69%, temporal 77%, hippocampus 84%, parietal 92%, limbic 93% of
  responsive electrodes. Options: all electrodes (power ~5x rows in frontal / temporal, untested run time), or keep
  the cap as a design choice (equal weight per subject) and check a second seed.
  Task effects, coupling and prevalence already use all electrodes.
- Serial positions 13-15 of pyFR: kept from the next recompute on (SP_RANGE = 2 on, 2026-12-01). Position 1 (no ISI
  before it) and practice lists stay out on purpose.
- Fig. 3B needs >= 5 electrodes in the lobe (135/254 subjects occipital, 157/262 hippocampus); Fig. 3A needs >= 2
  sessions as well (99-246 subjects). Inherent to the measures unless the minimum changes.

**Model**
- PI (2026-11-09): is (1|electrode) collinear with (1|subject)? Electrode is nested in subject, so the two are
  separable only through subjects with >= 2 electrodes in the ROI. Check: subject-only, electrode-only and both
  (expect electrode-only's electrode share ~ subject + electrode of the full model, same total); one ROI x band on
  the 40-subject pilot first (~10-15 min per fit).
- Planned (Aim 1, no panel; Fig. 5C is now pre-stimulus high gamma long - short, done 2026-11-10): the same variance split for power in the pre-stimulus blank alone ((word-off power - mean
  word-off power) / pooled SD per event; word-off = the existing -700..-100 ms window, as DeHaan ch. 4), control for the word-event component. ~6 h for the 12 power fits; confirm before running.
- Done 2026-11-09 (Fig. 5B, prelim): previous-word model (mixed_models.R blank): prev_resp x blank_len +
  prev2_resp + the 13 random terms, 12 fits ~4 h; kept as the check. Figure since 2026-11-10: per-subject lag-1 / lag-2 r,
  all electrodes (carryover.png); carry-over beyond drift in every ROI and band, no blank-length change.
- Synchrony test-retest (session_test_retest.png; median r 0.19 / 0.14 vs power 0.67 / 0.81) removed from proposal
  Fig. 6 on 2026-11-10; decide later where (if anywhere) it goes.
- Done 2026-11-06: per-event Cohen's d, DeHaan 2026 ch. 3 terms + electrode, electrode in session, word event.
  Single-event d has heavier tails than log power (excess kurtosis alpha 5.1 vs 0.3, high gamma 2.2 vs 0.4): check
  whether the shares depend on the tails (residuals; rank-based or log comparison).
- Confidence intervals for the variance shares (Riley: glmmTMB Wald; or bootstrap over subjects); experiment
  (FR1 / catFR1 / pyFR) as a term (list length and timing differ -> could pose as subject differences).
- The session share includes the sampling noise of each session's average; split-half reliability separates it.
  Over time and frequency the split needs per-event time-frequency power (not cached -> recompute).
- Word properties (length, frequency) for the item term.

- Region within lobe (pilot 2026-11-10, occipital, 52 subjects; proposal Fig. 1B occipital row): full run adds
  `(1 | region)` to all variance fits, only regions with >= MIN_SUBJECTS_ROI (30) subjects, as Fig. 3A (latency:
  subjects with responsive electrodes; one calcarine electrode at 460 ms inflated the first latency pilot). Decide
  the same rule for power (all electrodes) and whether electrodes outside those regions are dropped or pooled. Only 4-5 occipital regions (fusiform most electrodes;
  medial / striate under-sampled). In high gamma region also takes from subject (subregion coverage differs between
  subjects). Pilot subject share (11%) differs from the full run's (8%): update the Aim 1 numbers after the full run.
- Band coupling by timescale (Fig. 2C): word-event r is per electrode, serial-position / list r from lobe-averaged
  means (all electrodes) -> averaging favours slow coupling; matched check: per-electrode slow r (trials.csv). Slow r from 11 noisy
  position means is attenuated by noise: split-half reliability of the curves to correct. MTL positive coupling at
  every timescale: broadband / aperiodic shift? (see Analyses: alpha vs high gamma).
- Carry-over (Fig. 5B): mixed model with Aim 1's terms agrees with the correlations (prev x blank |b| <= 0.003) --
  methods / supplement, not the proposal text.

- Baseline check for Fig. 1 (2026-11-11): the response uses the electrode-session's mean word-off; refit the variance
  model with each event's own word-off (pa / pg, already computed in the pass) -> does the word-event share shrink
  (slow state present before and after the word)? Hours for all regions; confirm before running.
- Single-subject variance fits (Riley): occipital pilot done 2026-11-11 (99 subjects; scratch single_subject/): individual
  splits match the group; high-gamma electrode share 0-50% across subjects; region large in a few. Decide: Fig. 1 panel
  or supplement; other lobes; move the scripts into the repo. Older related figures: variance_partition.png
  (method of moments, stable shares over time / frequency) and carpet_example.png (git bbbc6cc).
- Timing in every magnitude analysis (user 2026-11-11): (1) wait -> latency done (no change); (2) does the momentary
  state change timing too (event-level amplitude vs latency, same electrode, as 2C's word-event column; vision: stronger
  stimuli -> larger and earlier); (3) is timing variability inherited from early visual cortex or added per stage
  (same word, occipital vs temporal / frontal latency) -> pairs with Fig. 1C (latency mostly unexplained) to question
  the feedforward picture. (2) and (3) need the cross-correlation latency first.
  Done 2026-11-11 (scratch timing/): (3) frontal timing ~independent of occipital (corrected r 0.08; temporal 0.30);
  caveats: reliability 0.17-0.34, group-level correction, different subjects per pair. (2) with each event's peak: r 0.01-0.04,
  size and timing nearly independent (the window-mean version, -0.06 to -0.17, was an artefact).
  Waveforms (scratch timing/waveforms.py): words split by occipital latency -> temporal ~50 ms earlier, frontal /
  limbic / hippocampus overlap. Early-occipital words are already elevated at onset (~0.12 vs < 0 for late): part of
  "early" is the pre-stimulus level (state) -> test with the pre-stimulus-level analysis; caveat for the latency
  estimate (template matching may lock onto an elevated start). Move the timing scripts into the repo. Narrative idea: the paper around
  timing / waiting / lengths.
- Word offset effects (user 2026-11-11, raised by Fig. 4A): after short waits occipital high gamma is still elevated at
  -700 ms, decaying by ~-500 ms -- the tail of the previous word's offset response. Plan: occipital high gamma aligned to
  the previous word's offset (time since it disappeared), short vs long waits; size of the offset response and when it
  has decayed vs the next word's onset. section 4 (offset_recovery.png) already re-aligns the word-off window but pools
  waits and has the coverage problem below. Done 2026-11-11 (offset.py): the quartiles collapse onto one offset-aligned
  decay (over ~300 ms after the offset). Open: the small onset-aligned rise in the last ~200 ms (anticipation?).
  2026-11-12 pilot (scratch timing/anticipation.py: offset- + onset-locked + period x onset-locked kernels) suggests
  the rise grows with the period (temporal q = .01, occipital n.s.), but with periods only 800-1000 ms the split from a
  slow offset-locked drift rests on an assumption; parked (user: "maybe not the best"). Also: the
  offset itself and the first ~100 ms after it are not cached (env_hi ends at 1000 ms, words stay 1.6 s).
- Fig. 2A cross-correlation latency (2026-11-12): latency = the electrode-session template's half-max + the best lag,
  so the template's half-max is a constant per electrode-session. The large electrode-in-session share (22-25% in
  temporal, limbic, hippocampus; 0.5-2% in occipital, parietal) may be that half-max varying between sessions where the
  average response is weak. Check: refit on the lag alone, or with one template per electrode across sessions.
- Unifying figure (2026-11-11): every factor as % of single-event variance explained, same units as Fig. 1, per band:
  subregion, serial position, list, pre-stimulus wait length, previous word's response, pre-stimulus level, shared
  word-event component; external vs internal. Most are model terms already; wait length / previous word / pre-stimulus
  level as extra terms.
- Pre-stimulus level as internal state: per event, the pre-stimulus HG / alpha level (cached word-off window) vs
  that event's response (per electrode-session r, as 3B) -> partner panel to Fig. 3A (wait length = external timing).
- 2C as "one state or several": done 2026-11-11 by electrode halves (corrected r -0.13 to 0.19; ceilings.py); the
  BLUP version from the Fig. 1 models is an alternative. Riley: the same pattern across regions in all 3 timescale columns looked odd -> check.
- Final figure: does any of it matter for behaviour -- do the internal-state parts (shared word-event component,
  pre-stimulus level) vs the external parts predict recall?

**Data quality**
- Fig. 5A response peak: parietal mean +0.07 with a large SEM from R1323T (4.4; the known artifact subject below);
  not significant. Recheck after artifact rejection.
- **Artifact rejection per word event in the main pipeline** (one R1323T word event makes the supramarginal spike
  in Fig. 2A; affects every analysis) -> rerun all analyses and simulations. Preliminaries already drop robust
  outliers (window mean and whole-clip peak, 10 MAD).

**Analyses**
- Alpha vs high gamma: |d| r across electrodes is 0.46 in occipital, 0.13-0.21 elsewhere; occipital alpha goes both
  ways where high gamma rises (19% down, 8% up). Check whether this is real or signal quality, and that a shared
  broadband / aperiodic shift does not drive r ~ 0 across word events; extends Marks 2021.
- Response types (alpha x high gamma, up / none / down): anatomy (MNI), latency per type, stability between
  session halves; within-region anatomical order as Pinheiro-Chagas 2024 (arithmetic vs baseline; math vs non-math).
- Latency per word event (half-max; SD ~180 ms): replace with a template / cross-correlation estimate (Woody 1967:
  slide the electrode's session-average curve over each event, best lag; choices: lag range +/-200 ms, Woody
  iterations or not, events with weak best r (< 0.2?) -> NaN). ~15 min (one pass over the cached envelopes in
  plot_variance_structure.py) + ~1 h latency variance refit + region pilot redo; Fig. 3A unchanged; does an
  electrode's latency replicate between session halves, as the amplitude pattern does (r up to 0.90)?
- What the shared word-event component is (arousal, attention, common reference).
- Blank interval (plot_variance_structure.py sections 4-5): dropped from the proposal 2026-11-06. The blank model now
  uses per-event d; the offset curve still uses the envelope and log alpha. Hazard-rate (expectation) vs recovery-from-adaptation fits (Groen 2022); whether short
  blanks contaminate the word-off baseline -> paper's methods. Offset curve: each time bin only has the word
  events whose word-off window covers it (short blanks early, long late); coverage cut or per-design panels.
- Connectivity in the same framework (decide with Riley / Mike): synchrony is per pair x session (not per word
  event), so a pair-level model: word-on - off synchrony ~ distance (spline) + (1|subject) + (1|lobe pair) +
  (1|electrode A) + (1|electrode B) + (1|pair) + (1|pair:session). Distance and lobe pair are this paper's;
  the pair / session split is FC test-retest (Riley ch. 4, joint project) -> agree the split first. Task
  factors would need per-event synchrony (high-gamma AEC from the cached envelopes is possible but not
  orthogonalized; alpha ciPLV needs a recompute).
- Paper: cite and differentiate Kucewicz et al. 2019 (same data, 165 subjects, high-gamma latency
  gradient) and Marks et al. 2021. Check the Methods line "12 trials of 12 words (25 trials of 15 words in the
  variant)": the events show up to 25 lists of 12 words (FR1, catFR1) and up to 16 lists of 15 words (pyFR).

## Reliability (final analysis of the paper, per PI)
- Done (2026-10-14, plot_reliability.py): test-retest as riley-thesis
  compute_retest_reliability.py (random session halves, >= 2 sessions per half, >= 10 regions,
  Pearson, medians), per anatomical region: power d (alpha 0.63, high gamma 0.79) and synchrony
  node strength (alpha ciPLV 0.16, high-gamma AEC-c 0.13); 91 subjects.
- Identifiability (own half-B profile vs other subjects'): a first try confounded stable
  electrode placement with a subject trait -- needs matched regions.
- Robustness (pick one): subject-subsampling replicability (how many patients to find each
  ROI effect again), or cross-cohort replication (RAM FR1/catFR1 vs pyFR).
- Supplement if asked: split-half (odd/even trials) per measure; power from the stored
  per-trial values, synchrony would need a recompute with trial splits.
- **Individual differences (later)**: subject recall rate vs onset measures (alpha d, high-gamma
  d, latency per lobe). Decide how to handle experiment (FR1 / catFR1 / pyFR recall rates
  differ) and electrode coverage before testing.

## Latency
- Done (2026-10-19): pairwise lobe tests, mixed model with fine regions as random effects
  (mixed_models.R latency). Next: show them on the latency figure (brackets or letters).

## Spectral tilt
- Frontal: low up / beta down; occipital: alpha down / gamma up. Test directly with specparam
  (aperiodic exponent change, word on vs off, per ROI) + periodic peaks (alpha) separately;
  small extra figure. Needs compute.py to store per-electrode word-off / word-on spectra
  (trial-averaged, 1 Hz) -> next recompute.

## Recall decoding (plot_decoding.py)
- Current: encoding contrast, high gamma per lobe x 100 ms window, >= 5 electrodes per lobe,
  >= 3 sessions per montage. On hold with the memory analyses.
- Done (2026-11-03): per-session AUC vs 0.5, nested CV over C, per montage (DeHaan et al. 2025).
- Check whether the small above-chance recall information at word onset (frontal / parietal,
  vs the permutation level) is serial-position / encoding-state drift (add serial position).
- Declined (2026-12-09): Fig. 6 AUC (cross-validated gain of the brain predictors over a task + word model). The paper's claim is which factors carry recall information, which the per-SD coefficients answer; practical size is given as the recall change for a typical subject. Cost: ~5x the recall fits per model. If a reviewer asks: folds over lists or sessions, per-subject AUC of task + word vs. + brain predictors, the difference across subjects.

## Open
- **Spectrum 64 Hz bin**: the 60 Hz notch ringing came from the 50 ms buffer; recheck the
  64 Hz bin with the 500 ms buffer before dropping this item.
- **Alpha in 200 ms epochs**: one taper, ±3 Hz smoothing; PI caveat on timing at low
  frequencies. Option: Hilbert phase binned per epoch (Rao / Solomon).
- **Frontal alpha power increase**: check evoked contribution and fine-region breakdown.

## Methods notes / deviations to report
- Fig. 2D resolved 2026-12-01 as a held-out split (events sorted by power at the other half of the region's electrodes;
  lag of large vs small average curves, as 2B): frontal -14, temporal -14, parietal -26 ms (q < .05), occipital -2,
  limbic -7 n.s., hippocampus -32 (26 subjects, untested); the sort carries over (+0.30 to +0.60 d at the plotted half).
  Per-event versions dropped (one noisy curve sets both measures; 24-38% of single-event maxima fall after 600 ms):
  the event's peak within 0-800 ms vs its latency, r +0.01 to +0.04
  (frontal, temporal, parietal, limbic q < .01); a peak within 0-600 ms gives -0.04 to -0.11, the window mean -0.06 to
  -0.17: a window ending before the response cuts late responses. History: power vs latency at the same electrode was r -0.06 to -0.17 (was ~0 with the half-max
  peak). Part may be built in: the power window ends at 600 ms, so a later response loses power to the window, and
  one noisy curve sets both measures. Between electrode halves (noise ceiling) the link is -0.14 to 0.00. Check with
  a 0-1000 ms window before the paper.
  2026-11-25: the flip is the peak -> window-power swap (peak vs cross-correlation latency 0.01-0.05 on the same
  events); user keeps window power (a flat response has no clear peak). Electrode halves share a truly late
  event's power loss, so the ceiling check does not remove the window effect.
- Fig. 4 word features (2026-11-25): length and frequency are correlated (long words are rarer), so the occipital
  length and frequency effects partly overlap (within-session Spearman r = -0.21; median splits agree for 59% of
  words, 50% by chance); a joint model (both at once) would separate them.
  2026-11-27: the recall model fits both at once (neither predicts recall). Caveats not in the proposal text:
  word features compete with the item random intercept (their SE is ~2x the brain terms'); the latency coefficient
  is positive (later -> recalled) and may reflect a broader / sustained response rather than a delay (4B needs
  single-event latencies, which are pulled toward the template: 4A's curve lags are ~5x the single-event differences); S4 shows
  frontal ISI power higher before recalled words (+0.041, q = .001; ISI power is the offset tail, left out of the model).
  Recalled - not recalled contrast (DeHaan's adjusted SME; `recall_sme.png`, not in the proposal since 2026-11-30, the
  model carries it): event power +0.05 to +0.13 every region (q < .01; 60-80% of the unadjusted effect), latency
  +4.6 to +6.6 ms temporal, occipital, limbic (q < .03). Brain-only model (no word features) agrees to <= 0.004.
- Fig. 2B/2C held-out splits (2026-11-25; 50 random halves 2026-11-30, `held_out_seeds.csv`): the lags are stable,
  significance in the small regions is not. 2B (seed 0 / median, 95% of seeds): occipital 27 / 29 (26-31), limbic 60 / 57
  (51-64), temporal 71 / 70 (66-73), parietal 82 / 79 (74-84), frontal 91 / 94 (91-96) ms, q < .05 in every seed
  (hippocampus, 26 subjects, untested). 2C: occipital 29 / 32 (27-37), temporal 26 / 30 (25-37), frontal 23 / 26 (19-32),
  parietal 21 / 20 (12-29), limbic 27 / 22 (13-32), hippocampus 40 / 30 (17-47) ms, all positive in every seed, but
  q < .05 in only 60% (limbic), 68% (hippocampus), 88% (parietal) of seeds; frontal, temporal, occipital 98-100%.
  The proposal's "in every other region" holds for the lag, not for significance in limbic / hippocampus.
  2B: the curve lag (frontal 95 ms) is larger than the difference of the plotted
  electrodes' mean per-event latency (220 vs 265 ms) because the late curve is also broader.
- Our settings vs DeHaan 2026 ch. 3 (user 2026-11-24: keep ours, from the FC comparison project; give the reasons in
  the methods): 6 lobes (PI) vs 11 gyral regions; high gamma only (8 x 10 Hz Hilbert sub-bands, 70-150 Hz) vs 8
  Morlet 3-180 Hz; event 0-600 vs 0-1366 ms; ISI -700..-100 vs -700..-50 ms with a 400 ms mirror buffer; no serial
  position 1; power in Cohen's d units vs log power z-scored within session (his units: `sme_stats_logz.csv`, same
  pattern); 10-MAD event outliers vs invalid-list exclusion; pyFR included (one behavioural model per experiment).
- Latency simulation (`hg_latency` tag) checked `plot_latency.py`'s half-max figure, removed 2026-12-01: point it at
  the cross-correlation latency (plot_timing / trials.csv) in the simulation round. `paper/sync_figures.sh` still lists
  the removed latency figures (fig4b_latency_fine, figS5_latency_mixed).
- Paper scripts (`plot_spectrum.py`, `plot_decoding.py`,
  `plot_reliability.py`, `plot_epoch_network.py`) still use all cached events and half-max latency; move them onto
  `event_mask` when the paper resumes.
- Region-pair floor 100 subjects (MIN_SUBJECTS_PAIR, as riley-thesis).
- Synchrony includes within-region pairs (contact-sharing pairs excluded).
- Localization caveats (Riley): grids/strips before ~R1350 not brain-shift corrected;
  FreeSurfer 5.3; provenance of the "mni" coordinates.
- 9 sessions excluded for non-mains 100 Hz peaks; R1171M_FR1_2 fails event extraction.

## Cleanup
- `match_events.py`: encoding/retrieval matching code now unused.
- `build_roi_power.py --band spectrum` plot stage: stale (bin count no longer matches FREQ_EDGES; crashes);
  the paper's spectrum comes from `plot_spectrum.py`. Its ROI box plots duplicate `plot_boxplots.py` with another y label.
- ~30 GB raw EEG from the null simulations under `bids_data/` (delete by hand).
