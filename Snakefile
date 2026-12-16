# The paper pipeline, for the real data and every simulation tag (config simulations):
#   A-B  compute (run_streamed.sh)         session list; per batch: download -> data check + events ->
#                                          compute.py for each tag -> delete raw EEG
#   C  plot stages per tag                 power -> timing -> sites; variance; recall; variability
#   D  paper (real) / simulations (tags)   paper/img + draft2.pdf / figures/simulations/sim_summary_*.png
# Cores and per-rule threads ({threads} -> each script's --workers / --cores): profiles/default/config.yaml.
#   caffeinate -is snakemake                            # everything (Mac sleep stretches long runs)
#   caffeinate -is snakemake paper | simulations        # one branch
#   snakemake --config smokescreen=true                 # plot stages on smokescreen_n_subjects of the cache
#   snakemake -n                                        # dry run
import os, shutil, sys

configfile: "config/config.yaml"
workdir: workflow.basedir

SMOKE = str(config["smokescreen"]).lower() == "true"
if SMOKE:
    os.environ["WOA_SMOKESCREEN"] = "1"   # fc.session_files: smokescreen_n_subjects random subjects
os.environ["CML_AUTO_APPROVE"] = "1"      # cml_data would otherwise prompt before downloading
os.environ["CML_DATA_SOURCE"] = "local"   # plot stages read the cache only

PY = sys.executable   # the env snakemake runs in
SUFFIX = ".smokescreen" if SMOKE else ""
SIMS = config["simulations"]
TAGS = ["real", *SIMS]
DONE = f"results{SUFFIX}/.done"   # run markers: figures/ holds figures only


def fig(w):   # a tag's figure root
    return f"figures{SUFFIX}" + ("" if w.tag == "real" else f"/simulations/{w.tag}")


def sim(w):   # sims -> <scratch>/sim/<tag>
    return "" if w.tag == "real" else f"--simulation-tag {w.tag}"


def computed(w):   # smokescreen: the cache must exist
    return [] if SMOKE else f"{DONE}/{w.tag}/compute"


rule all:
    input: f"{DONE}/paper", f"{DONE}/simulations"

# ── A-B: sessions and the per-session cache ─────────────────────────────────
rule compute:        # session list, then every tag in one pass over the batches (shared downloads); resumable per tag
    output: touch(expand(f"{DONE}/{{tag}}/compute", tag=TAGS))
    shell: f"SIM_TAGS='{' '.join(TAGS)}' WORKERS={{threads}} zsh run_streamed.sh"

# ── C: plot stages (figure numbers: paper/draft2.tex) ───────────────────────
rule power:          # per-subject Δ word table (Fig. 2A, drawn by timing; sim composites)
    input: computed
    output: touch(f"{DONE}/{{tag}}/power")
    params: fig=fig, sim=sim
    shell: f"{PY} plot_boxplots.py {{params.sim}} --out-dir {{params.fig}}"

rule timing:         # Figs. 2A-B, 4, 5, S2-S4; random electrode halves averaged over N_SPLITS (plot_variance_structure)
    input: rules.power.output
    output: touch(f"{DONE}/{{tag}}/timing")
    params: fig=fig, sim=sim
    shell: f"{PY} plot_timing.py --workers {{threads}} {{params.sim}} --out-dir {{params.fig}}/timing"

rule sites:          # Figs. 1B-C, 2C-D, cohort and responsive counts (reads timing's electrode latencies)
    input: rules.timing.output
    output: touch(f"{DONE}/{{tag}}/sites")
    params: fig=fig, sim=sim
    shell: f"{PY} plot_study_figure.py {{params.sim}} --out-dir {{params.fig}}/study"

rule variance:       # Figs. 3, S1B (R fits on every electrode; simulations: 5 per subject and region)
    input: computed
    output: touch(f"{DONE}/{{tag}}/variance")
    params: fig=fig, sim=sim, cap=lambda w: "" if w.tag == "real" else "--max-electrodes 5"
    shell: f"{PY} plot_variance_structure.py --cores {{threads}} {{params.cap}} {{params.sim}} --out-dir {{params.fig}}/variance_structure"

rule recall:         # Fig. 6
    input: computed
    output: touch(f"{DONE}/{{tag}}/recall")
    params: fig=fig, sim=sim
    shell: f"{PY} plot_variance_structure.py --recall --cores {{threads}} {{params.sim}} --out-dir {{params.fig}}/recall"

rule variability:    # Fig. S1A
    input: computed
    output: touch(f"{DONE}/{{tag}}/variability")
    params: fig=fig, sim=sim
    shell: f"{PY} plot_variability.py {{params.sim}} --out-dir {{params.fig}}/variability"

STAGES = ("power", "timing", "sites", "variance", "recall", "variability")
SIM_STAGES = [s for s in STAGES if s != "sites"]   # simulations: no maps, coverage or example electrode

# ── D: paper and simulation composites ──────────────────────────────────────
rule paper:          # copy the paper's figures (config paper_figures), recompile draft2 (full run only)
    input: expand(f"{DONE}/real/{{stage}}", stage=STAGES)
    output: touch(f"{DONE}/paper")
    run:
        if not SMOKE:
            for name, path in config["paper_figures"].items():
                shell(f"cp figures/{path} paper/img/{name}.png")
            shell(f"cd paper && {shutil.which('tectonic') or '/opt/homebrew/bin/tectonic'} --keep-logs draft2.tex")   # not on snakemake's PATH

rule simulations:    # one composite per paper figure, a column per simulation: figures/simulations/composite/<figure>.png
    input: expand(f"{DONE}/{{tag}}/{{stage}}", tag=SIMS, stage=SIM_STAGES)
    output: touch(f"{DONE}/simulations")
    shell: f"{PY} plot_sim_summary.py --tags {' '.join(SIMS)} --results results{SUFFIX} --out-dir figures{SUFFIX}/simulations/composite"
