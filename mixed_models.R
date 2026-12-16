# mixed_models.R -- mixed-effects models on CSVs written by the Python plot scripts (word-on contrast).
#
#   Rscript mixed_models.R variance results/variance_structure [cores]   (plot_variance_structure.py; Fig. 3)
#   Rscript mixed_models.R predict  results/recall [cores]               (plot_variance_structure.py --recall; Fig. 6)
#
# Tests are asymptotic (z).
suppressMessages({library(lme4); library(data.table)})
args <- commandArgs(trailingOnly = TRUE)
mode <- args[1]; path <- args[2]
# DeHaan 2026 ch. 3's 10 task terms + electrode, electrode:session and word event
add_terms <- function(trials) {
  if ("electrode" %in% names(trials)) trials[, elsess := paste(electrode, session)]
  trials[, `:=`(sess_list = paste(session, list), event = paste(session, event), subj_item = paste(subject, item),
                subj_sp = paste(subject, sp), list_sp = paste(list, sp), sess_sp = paste(session, sp))]
}
rand <- "(1 | item) + (1 | sp) + (1 | list) + (1 | subject) + (1 | subj_item) + (1 | session) + (1 | subj_sp) +
  (1 | list_sp) + (1 | sess_list) + (1 | sess_sp) + (1 | electrode) + (1 | elsess) + (1 | event)"
cores <- if (length(args) >= 3) as.integer(args[3]) else 6
fit_minutes <- function(start) round(difftime(Sys.time(), start, units = "mins"), 1)

if (mode == "variance") {
  # per lobe and measure, single word events: y ~ rand (+ (1|region) where the lobe has >= 2 subregions).
  # Share of a term = its variance / total. trials.csv: the electrodes plot_variance_structure.py chose.
  # Uncertainty of the shares (delta method): each share is theta_k^2 / (1 + sum theta^2) with theta the relative SDs
  # (sigma profiled out); cov(theta) = 2 * inverse Hessian of the deviance (lme4 calc.derivs; ginv: terms at 0)
  # -> components_cov.csv, the covariance of the shares (sums of terms: plot_variance_structure GROUPS).
  suppressMessages({library(parallel); library(MASS)})
  trials <- add_terms(fread(file.path(path, "trials.csv")))
  jobs <- CJ(lobe = unique(trials$lobe), band = c("high_gamma", "latency"))
  jobs[, n := mapply(function(l, b) trials[lobe == l & is.finite(get(b)) & (b == "latency" | in_power), .N], lobe, band)]
  setorder(jobs, -n)   # largest fits first, each worker takes the next free one (fit time grows with rows)
  fits <- mclapply(seq_len(nrow(jobs)), function(i) {
    lobe_name <- jobs$lobe[i]; band <- jobs$band[i]
    rows <- trials[lobe == lobe_name & is.finite(get(band)) & (band == "latency" | in_power)]   # latency: its own electrodes
    if (uniqueN(rows$subject) < 5) return(NULL)
    start <- Sys.time()
    region_term <- if (uniqueN(rows$region) >= 2) "+ (1 | region)" else ""
    model <- tryCatch(lmer(as.formula(paste(band, "~", rand, region_term)), data = rows,
                           control = lmerControl(optimizer = "bobyqa", calc.derivs = TRUE)),
                      error = function(e) { message(lobe_name, " ", band, ": ", conditionMessage(e)); NULL })
    if (is.null(model)) return(NULL)
    message(lobe_name, " ", band, ": ", nrow(rows), " rows, ", fit_minutes(start), " min")
    theta <- getME(model, "theta"); total <- 1 + sum(theta^2); share <- c(theta^2, 1) / total
    jacobian <- rbind(diag(2 * theta / total, length(theta)), 0) - outer(share, 2 * theta / total)
    terms <- c(sub("\\.\\(Intercept\\)$", "", names(theta)), "Residual")
    share_cov <- jacobian %*% (2 * ginv(model@optinfo$derivs$Hessian)) %*% t(jacobian)
    list(components = as.data.table(VarCorr(model))[, .(term = grp, var = vcov)][, `:=`(
           lobe = lobe_name, band = band, n = nrow(rows), nsub = uniqueN(rows$subject), nel = uniqueN(rows$electrode))],
         cov = data.table(term = rep(terms, length(terms)), term2 = rep(terms, each = length(terms)),
                          cov = as.vector(share_cov), lobe = lobe_name, band = band))
  }, mc.cores = min(nrow(jobs), cores), mc.preschedule = FALSE)
  fits <- Filter(is.list, fits)
  for (part in c("components", "cov"))
    fwrite(rbindlist(lapply(fits, `[[`, part)), file.path(path, if (part == "cov") "components_cov.csv" else "components.csv"))
} else if (mode == "predict") {
  # per region: recalled ~ the brain predictors (+ word length and frequency) + DeHaan's 10 task terms (logistic)
  suppressMessages(library(parallel))
  words <- add_terms(fread(file.path(path, "recall_model.csv")))
  task_terms <- gsub("\\s*\\+ \\(1 \\| (electrode|elsess|event)\\)", "", rand)
  predictors <- list(brain = "event_power + latency + late_isi + prev_power",
                     word = "event_power + latency + late_isi + prev_power + word_length + word_frequency")
  jobs <- CJ(lobe = unique(words$lobe), model = names(predictors))
  fits <- mclapply(seq_len(nrow(jobs)), function(i) {
    rows <- words[lobe == jobs$lobe[i]]
    if (jobs$model[i] == "word") rows <- rows[is.finite(word_length) & is.finite(word_frequency)]
    start <- Sys.time()
    model <- tryCatch(glmer(as.formula(paste("recalled ~", predictors[[jobs$model[i]]], "+", task_terms)), data = rows,
                            family = binomial, nAGQ = 0, control = glmerControl(optimizer = "bobyqa", calc.derivs = FALSE)),
                      error = function(e) { message(jobs$lobe[i], " ", jobs$model[i], ": ", conditionMessage(e)); NULL })
    if (is.null(model)) return(NULL)
    message(jobs$lobe[i], " ", jobs$model[i], ": ", nrow(rows), " rows, ", fit_minutes(start), " min")
    data.table(term = names(fixef(model)), est = fixef(model), se = sqrt(diag(as.matrix(vcov(model)))),
               lobe = jobs$lobe[i], model = jobs$model[i], n = nrow(rows), nsub = uniqueN(rows$subject))
  }, mc.cores = cores)
  fwrite(rbindlist(Filter(is.data.frame, fits)), file.path(path, "recall_model_fixed.csv"))
}
