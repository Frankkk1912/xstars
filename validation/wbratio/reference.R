# Ratio paired t-test and repeated-measures ANOVA on log ratios, from the raw bands.
args <- commandArgs(TRUE); d <- read.csv(args[1]); res <- list()
put <- function(ds, test, a, b, value) res[[length(res) + 1]] <<- data.frame(dataset=ds, test=test, a=a, b=b, value=value)
for (ds in unique(d$dataset)) {
  x <- d[d$dataset == ds, ]; lv <- unique(x$group); ctrl <- lv[1]
  x$ratio <- x$target / x$reference
  wide <- sapply(lv, function(g) log(x$ratio[x$group == g][order(x$membrane[x$group == g])]))
  if (length(lv) == 2) {
    t <- t.test(wide[, 2], wide[, 1], paired = TRUE)
    put(ds, "ratio_t", ctrl, lv[2], abs(t$statistic)); put(ds, "ratio_t_p", ctrl, lv[2], t$p.value)
    w <- wilcox.test(wide[, 2], wide[, 1], paired = TRUE, exact = TRUE)
    put(ds, "wilcoxon_log_p", ctrl, lv[2], w$p.value)
  } else {
    av <- summary(car::Anova(lm(wide ~ 1), idata = data.frame(group = factor(lv)), idesign = ~group, type = "III"), multivariate = FALSE)
    put(ds, "rm_F", "", "", av$univariate.tests["group", "F value"])
    put(ds, "rm_gge", "", "", av$pval.adjustments["group", "GG eps"])
    gge <- av$pval.adjustments["group", "GG eps"]
    put(ds, "rm_p_gg", "", "", if (is.na(gge)) NA else av$pval.adjustments["group", "Pr(>F[GG])"])
    raw <- sapply(lv[-1], function(g) t.test(wide[, g], wide[, ctrl], paired = TRUE)$p.value)
    adj <- p.adjust(raw, "holm")
    for (i in seq_along(adj)) put(ds, "ratio_holm_ctrl", ctrl, lv[-1][i], adj[i])
    fr <- friedman.test(wide)
    put(ds, "friedman_Q", "", "", fr$statistic)  # XSTARS's P is exact at these sizes, as Prism's
  }
}
write.csv(do.call(rbind, res), args[2], row.names = FALSE)
writeLines(c(R.version.string, paste("car", packageVersion("car"))), file.path(dirname(args[2]), "r_ref_versions.txt"))
