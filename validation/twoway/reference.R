# Two-way ANOVA references for every data set in data.csv.
# Rscript validation/twoway/reference.R validation/twoway/data.csv validation/twoway/r_ref.csv
suppressPackageStartupMessages({library(car); library(emmeans); library(multcompView)})
options(contrasts = c("contr.sum", "contr.poly"))  # Type III needs sum-to-zero coding
args <- commandArgs(TRUE); d <- read.csv(args[1], stringsAsFactors = FALSE); res <- list()
put <- function(ds, test, where, a, b, value) res[[length(res) + 1]] <<- data.frame(
  dataset = ds, test = test, cluster = where, a = a, b = b, value = value)
holm_sidak <- function(p) {  # step-down Šídák, as in Prism
  m <- length(p); o <- order(p); adj <- numeric(m); run <- 0
  for (r in seq_len(m)) { run <- max(run, 1 - (1 - p[o[r]])^(m - r + 1)); adj[o[r]] <- run }
  adj
}
cld <- function(means, pmat, upper = FALSE) {  # letters, largest mean first
  ord <- names(sort(means, decreasing = TRUE)); m <- pmat[ord, ord] < 0.05; diag(m) <- FALSE
  multcompLetters(m, Letters = if (upper) LETTERS else letters)$Letters
}
split2 <- function(contrast, levels) {  # "A - B" -> c("A", "B"), level names may hold " - "
  for (a in levels) for (b in levels)
    if (identical(contrast, paste(a, "-", b)) ||
        identical(contrast, paste0("(", a, ") - (", b, ")")) ||
        identical(contrast, paste0("(", a, ") - ", b)) ||
        identical(contrast, paste0(a, " - (", b, ")"))) return(c(a, b))
  stop("cannot read contrast ", contrast)
}
for (ds in unique(d$dataset)) {
  x <- d[d$dataset == ds, ]
  rl <- unique(x$row); cl <- unique(x$column)
  x$row <- factor(x$row, levels = rl); x$column <- factor(x$column, levels = cl)
  fit <- lm(value ~ row * column, data = x)
  a3 <- Anova(fit, type = 3); sse <- a3["Residuals", "Sum Sq"]
  for (term in c("row", "column", "row:column")) {
    put(ds, "ss", term, "", "", a3[term, "Sum Sq"]); put(ds, "df", term, "", "", a3[term, "Df"])
    put(ds, "F", term, "", "", a3[term, "F value"]); put(ds, "p", term, "", "", a3[term, "Pr(>F)"])
    put(ds, "partial_eta2", term, "", "", a3[term, "Sum Sq"] / (a3[term, "Sum Sq"] + sse))
  }
  put(ds, "ss", "residual", "", "", sse); put(ds, "df", "residual", "", "", a3["Residuals", "Df"])

  # Columns within each row: pooled error, one family per row
  emm <- emmeans(fit, ~ column | row)
  if (length(cl) == 2) {
    # One comparison in each row: the rows together are one family
    raw <- as.data.frame(pairs(emm, adjust = "none"))
    sid <- as.data.frame(summary(pairs(emm), by = NULL, adjust = "sidak"))
    bon <- as.data.frame(summary(pairs(emm), by = NULL, adjust = "bonferroni"))
    hs <- holm_sidak(raw$p.value)
    for (i in seq_len(nrow(raw))) {
      r <- as.character(raw$row[i]); stopifnot(identical(r, as.character(sid$row[i])))
      put(ds, "within_t", r, cl[1], cl[2], raw$t.ratio[i])
      put(ds, "across_sidak_p", r, cl[1], cl[2], sid$p.value[i])
      put(ds, "across_bonferroni_p", r, cl[1], cl[2], bon$p.value[i])
      put(ds, "across_holm_sidak_p", r, cl[1], cl[2], hs[i])
      e <- as.data.frame(emm); e <- e[e$row == r, ]; mu <- setNames(e$emmean, as.character(e$column))
      pm <- matrix(1, 2, 2, dimnames = list(cl, cl)); pm[1, 2] <- pm[2, 1] <- sid$p.value[i]
      L <- cld(mu, pm)
      for (g in cl) put(ds, paste0("within_letters=", L[g]), r, g, "", 0)
    }
  } else {
    tuk <- as.data.frame(pairs(emm, adjust = "tukey"))
    raw <- as.data.frame(pairs(emm, adjust = "none"))
    bon <- as.data.frame(pairs(emm, adjust = "bonferroni"))
    for (r in rl) {
      k <- tuk$row == r
      for (i in which(k)) {
        ab <- split2(as.character(tuk$contrast[i]), cl)
        put(ds, "within_t", r, ab[1], ab[2], tuk$t.ratio[i])
        put(ds, "within_tukey_p", r, ab[1], ab[2], tuk$p.value[i])
        put(ds, "within_bonferroni_p", r, ab[1], ab[2], bon$p.value[i])
      }
      hs <- holm_sidak(raw$p.value[k])
      for (n in seq_along(which(k))) {
        i <- which(k)[n]; ab <- split2(as.character(raw$contrast[i]), cl)
        put(ds, "within_holm_sidak_p", r, ab[1], ab[2], hs[n])
      }
      # Letters within the row, from the Tukey P values
      pm <- matrix(1, length(cl), length(cl), dimnames = list(cl, cl))
      for (i in which(k)) { ab <- split2(as.character(tuk$contrast[i]), cl)
        pm[ab[1], ab[2]] <- tuk$p.value[i]; pm[ab[2], ab[1]] <- tuk$p.value[i] }
      e <- as.data.frame(emm); e <- e[e$row == r, ]; mu <- setNames(e$emmean, as.character(e$column))
      L <- cld(mu, pm)
      for (g in cl) put(ds, paste0("within_letters=", L[g]), r, g, "", 0)
    }
    # Each column against the first, exact Dunnett (multivariate t)
    set.seed(1)
    dun <- as.data.frame(contrast(emm, "trt.vs.ctrl", ref = 1, adjust = "mvt"))
    for (i in seq_len(nrow(dun))) {
      ab <- split2(as.character(dun$contrast[i]), cl)
      put(ds, "within_dunnett_p", as.character(dun$row[i]), ab[2], ab[1], dun$p.value[i])
    }
  }
  # Rows: estimated marginal means, Tukey
  emr <- suppressMessages(emmeans(fit, ~ row))
  mar <- as.data.frame(pairs(emr, adjust = "tukey"))
  pm <- matrix(1, length(rl), length(rl), dimnames = list(rl, rl))
  for (i in seq_len(nrow(mar))) {
    ab <- split2(as.character(mar$contrast[i]), rl)
    put(ds, "between_t", "", ab[1], ab[2], mar$t.ratio[i])
    put(ds, "between_tukey_p", "", ab[1], ab[2], mar$p.value[i])
    pm[ab[1], ab[2]] <- mar$p.value[i]; pm[ab[2], ab[1]] <- mar$p.value[i]
  }
  e <- as.data.frame(emr); mu <- setNames(e$emmean, as.character(e$row)); L <- cld(mu, pm, TRUE)
  for (g in rl) { put(ds, "between_mean", "", g, "", mu[g]); put(ds, paste0("between_letters=", L[g]), "", g, "", 0) }
}
out <- do.call(rbind, res); out$value <- format(out$value, digits = 17, trim = TRUE)
write.csv(out, args[2], row.names = FALSE)
writeLines(c(R.version.string, paste("car", packageVersion("car")),
             paste("emmeans", packageVersion("emmeans")),
             paste("multcompView", packageVersion("multcompView")),
             paste("mvtnorm", packageVersion("mvtnorm"))),
           file.path(dirname(args[2]), "r_ref_versions.txt"))
