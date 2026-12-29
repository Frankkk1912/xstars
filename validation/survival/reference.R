# R references for XSTARS survival validation.
# Usage: Rscript validation/survival/reference.R data.csv r_ref.csv
#
# log-rank: survdiff(..., rho = 0)
# Gehan–Breslow–Wilcoxon: weighted log-rank with weight = number at risk.
#   This is not survdiff rho = 1 (Peto & Peto). rho = 1 is written on its
#   own rows and is not mixed with the Gehan–Breslow comparison.
# Median CI: survfit(..., conf.type = "log-log") then quantile(..., 0.5).
#   The default conf.type = "log" median CI is written separately and is
#   not the XSTARS / Prism complementary log-log interval.
# Point median: R's first time S(t) <= 0.5. When the curve is horizontal
#   at 50%, XSTARS uses the Machin average; those rows are marked.

args <- commandArgs(trailingOnly = TRUE)
data_path <- args[[1]]
out_path <- args[[2]]

suppressPackageStartupMessages(library(survival))

raw <- read.csv(data_path, stringsAsFactors = FALSE)
rows <- list()

add <- function(dataset, quantity, group, value, note = "") {
  rows[[length(rows) + 1]] <<- data.frame(
    dataset = dataset, quantity = quantity, group = group,
    value = value, note = note, stringsAsFactors = FALSE
  )
}

gehan_chisq <- function(time, event, group) {
  group <- factor(group)
  k <- nlevels(group)
  event_times <- sort(unique(time[event == 1]))
  O <- E <- numeric(k)
  V <- matrix(0, k, k)
  for (tt in event_times) {
    n_i <- sapply(levels(group), function(g) sum(time[group == g] >= tt))
    d_i <- sapply(levels(group), function(g) sum(time[group == g] == tt & event[group == g] == 1))
    n <- sum(n_i)
    d <- sum(d_i)
    w <- n
    O <- O + w * d_i
    E <- E + w * n_i * d / n
    if (n > 1) {
      factor <- w^2 * d * (n - d) / (n - 1)
      for (a in seq_len(k)) for (b in seq_len(k)) {
        V[a, b] <- V[a, b] + factor * (n_i[a] / n) * ((a == b) - n_i[b] / n)
      }
    }
  }
  df <- k - 1
  diff <- (O - E)[seq_len(df)]
  chi2 <- as.numeric(t(diff) %*% solve(V[seq_len(df), seq_len(df), drop = FALSE], diff))
  c(chi2 = chi2, p = pchisq(chi2, df, lower.tail = FALSE), df = df)
}

for (name in unique(raw$dataset)) {
  part <- raw[raw$dataset == name, ]
  time <- part$time
  event <- part$event
  group <- factor(part$group, levels = unique(part$group))
  fit_ll <- survfit(Surv(time, event) ~ group, conf.type = "log-log")
  fit_log <- survfit(Surv(time, event) ~ group)  # default conf.type = "log"
  tab <- summary(fit_ll)$table
  if (is.null(dim(tab))) tab <- t(tab)
  q_ll <- quantile(fit_ll, 0.5)
  q_log <- quantile(fit_log, 0.5)
  groups <- sub("^group=", "", rownames(tab))
  for (i in seq_along(groups)) {
    g <- groups[[i]]
    add(name, "n", g, tab[i, "n.max"])
    add(name, "events", g, tab[i, "events"])
    med <- q_ll$quantile[i, 1]
    add(name, "median_r_first_crossing", g, ifelse(is.na(med), NA, med),
        "R reports the first time S(t) <= 0.5")
    add(name, "median_ci_low_loglog", g, q_ll$lower[i, 1],
        "survfit conf.type=log-log")
    add(name, "median_ci_high_loglog", g, q_ll$upper[i, 1],
        "survfit conf.type=log-log")
    add(name, "median_ci_low_log_default", g, q_log$lower[i, 1],
        "R default conf.type=log; not compared with XSTARS")
    add(name, "median_ci_high_log_default", g, q_log$upper[i, 1],
        "R default conf.type=log; not compared with XSTARS")
  }
  sd0 <- survdiff(Surv(time, event) ~ group, rho = 0)
  df0 <- length(sd0$n) - 1
  add(name, "logrank_chi2", "", sd0$chisq)
  add(name, "logrank_df", "", df0)
  add(name, "logrank_p", "", pchisq(sd0$chisq, df0, lower.tail = FALSE))
  gehan <- gehan_chisq(time, event, group)
  add(name, "gehan_breslow_chi2", "", gehan[["chi2"]], "weight = n at risk")
  add(name, "gehan_breslow_p", "", gehan[["p"]], "weight = n at risk")
  sd1 <- survdiff(Surv(time, event) ~ group, rho = 1)
  df1 <- length(sd1$n) - 1
  add(name, "peto_rho1_chi2", "", sd1$chisq, "survdiff rho=1; not Gehan-Breslow")
  add(name, "peto_rho1_p", "", pchisq(sd1$chisq, df1, lower.tail = FALSE),
      "survdiff rho=1; not Gehan-Breslow")
  if (nlevels(group) == 2) {
    O <- sd0$obs
    E <- sd0$exp
    hr <- (O[[1]] / E[[1]]) / (O[[2]] / E[[2]])
    se <- sqrt(1 / E[[1]] + 1 / E[[2]])
    z <- qnorm(0.975)
    add(name, "hr_logrank", paste(levels(group), collapse = "/"), hr, "O/E")
    add(name, "hr_logrank_low", paste(levels(group), collapse = "/"), exp(log(hr) - z * se))
    add(name, "hr_logrank_high", paste(levels(group), collapse = "/"), exp(log(hr) + z * se))
  }
}

out <- do.call(rbind, rows)
write.csv(out, out_path, row.names = FALSE)
versions <- c(
  paste("R", paste(R.version$major, R.version$minor, sep = ".")),
  paste("survival", as.character(packageVersion("survival")))
)
writeLines(versions, file.path(dirname(out_path), "r_ref_versions.txt"))
