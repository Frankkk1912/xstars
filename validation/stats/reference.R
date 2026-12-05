suppressPackageStartupMessages({library(rstatix); library(multcomp); library(mvtnorm)})
args <- commandArgs(TRUE); d <- read.csv(args[1]); res <- list()
put <- function(ds, test, a, b, value) res[[length(res) + 1]] <<- data.frame(dataset=ds, test=test, a=a, b=b, value=value)
for (ds in unique(d$dataset)) {
  x <- d[d$dataset == ds, ]; lv <- unique(x$group); x$group <- factor(x$group, levels = lv); ctrl <- lv[1]
  if (x$paired[1] != "True") {
    w <- oneway.test(value ~ group, x, var.equal = FALSE)
    put(ds, "welch_anova_F", "", "", w$statistic); put(ds, "welch_anova_df2", "", "", w$parameter[2]); put(ds, "welch_anova_p", "", "", w$p.value)
    gh <- games_howell_test(x, value ~ group)
    for (i in seq_len(nrow(gh))) put(ds, "games_howell", gh$group1[i], gh$group2[i], gh$p.adj[i])
    fit <- aov(value ~ group, x); s <- summary(fit)[[1]]
    put(ds, "anova_p", "", "", s$`Pr(>F)`[1])
    tk <- TukeyHSD(fit)$group
    for (nm in rownames(tk)) { p <- strsplit(nm, "-")[[1]]; put(ds, "tukey", p[2], p[1], tk[nm, "p adj"]) }
    set.seed(1); dn <- summary(glht(fit, linfct = mcp(group = "Dunnett")))$test
    for (i in seq_along(dn$coefficients)) put(ds, "dunnett", ctrl, trimws(strsplit(names(dn$coefficients)[i], " - ")[[1]][1]), dn$pvalues[i])
    bt <- pairwise.t.test(x$value, x$group, p.adjust.method = "bonferroni", pool.sd = TRUE)$p.value
    raw <- pairwise.t.test(x$value, x$group, p.adjust.method = "none", pool.sd = TRUE)$p.value
    for (r in rownames(bt)) for (cc in colnames(bt)) if (!is.na(bt[r, cc])) put(ds, "bonferroni_all", cc, r, bt[r, cc])
    # Holm-Sidak over the control comparisons
    pc <- sapply(lv[-1], function(g) raw[g, ctrl]); o <- order(pc); m <- length(pc); adj <- numeric(m); run <- 0
    for (r in seq_along(o)) { v <- 1 - (1 - pc[o[r]])^(m - r + 1); run <- max(run, v); adj[o[r]] <- run }
    for (i in seq_along(pc)) put(ds, "holm_sidak_ctrl", ctrl, lv[-1][i], adj[i])
    put(ds, "kruskal_p", "", "", kruskal.test(value ~ group, x)$p.value)
    dt <- dunn_test(x, value ~ group, p.adjust.method = "bonferroni")
    for (i in seq_len(nrow(dt))) put(ds, "dunn_all", dt$group1[i], dt$group2[i], dt$p.adj[i])
    for (i in seq_len(nrow(dt))) if (dt$group1[i] == ctrl) put(ds, "dunn_ctrl", ctrl, dt$group2[i], min(1, dt$p[i] * (length(lv) - 1)))
    # Studentized maximum modulus at whole-number df, for Dunnett T3
    for (g in lv[-1]) {
      a <- x$value[x$group == ctrl]; b <- x$value[x$group == g]
      va <- var(a)/length(a); vb <- var(b)/length(b); t <- (mean(a) - mean(b))/sqrt(va + vb)
      df <- (va + vb)^2/(va^2/(length(a) - 1) + vb^2/(length(b) - 1)); m <- length(lv) - 1
      set.seed(1); pr <- pmvt(lower = rep(-abs(t), m), upper = rep(abs(t), m), df = round(df), corr = diag(m), abseps = 1e-6)
      put(ds, "t3_t", ctrl, g, t); put(ds, "t3_df", ctrl, g, df); put(ds, "smm_rounded_df", ctrl, g, 1 - pr)
    }
  } else {
    x$subject <- factor(x$subject)
    wide <- sapply(lv, function(g) x$value[x$group == g][order(x$subject[x$group == g])])
    av <- summary(car::Anova(lm(wide ~ 1), idata = data.frame(group = factor(lv)), idesign = ~group, type = "III"), multivariate = FALSE)
    put(ds, "rm_F", "", "", av$univariate.tests["group", "F value"])
    put(ds, "rm_gge", "", "", av$pval.adjustments["group", "GG eps"])
    put(ds, "rm_p_gg", "", "", av$pval.adjustments["group", "Pr(>F[GG])"])
    x <- x[order(x$group, x$subject), ]
    ph <- pairwise.t.test(x$value, x$group, paired = TRUE, p.adjust.method = "holm")$p.value
    for (r in rownames(ph)) for (cc in colnames(ph)) if (!is.na(ph[r, cc])) put(ds, "paired_holm_all", cc, r, ph[r, cc])
    raw <- pairwise.t.test(x$value, x$group, paired = TRUE, p.adjust.method = "none")$p.value
    pc <- sapply(lv[-1], function(g) raw[g, ctrl]); adj <- p.adjust(pc, "holm")
    for (i in seq_along(pc)) put(ds, "paired_holm_ctrl", ctrl, lv[-1][i], adj[i])
    mat <- sapply(lv, function(g) x$value[x$group == g])
    put(ds, "friedman_p", "", "", friedman.test(mat)$p.value)
  }
}
write.csv(do.call(rbind, res), args[2], row.names = FALSE)
# R and package versions, next to the output: r_ref.csv -> r_ref_versions.txt
pkgs <- c("rstatix", "multcomp", "mvtnorm", "car")
writeLines(c(R.version.string, paste(pkgs, sapply(pkgs, function(p) as.character(packageVersion(p))))),
           sub("\\.csv$", "_versions.txt", args[2]))
