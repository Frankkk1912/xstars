# Letters from multcompView for every pattern in patterns.csv.
# Rscript validation/letters/reference.R validation/letters/patterns.csv validation/letters/r_ref.csv
suppressPackageStartupMessages(library(multcompView))
args <- commandArgs(TRUE); d <- read.csv(args[1], stringsAsFactors = FALSE); out <- list()
for (r in seq_len(nrow(d))) {
  k <- d$groups[r]; names <- paste0("g", seq_len(k))
  m <- matrix(FALSE, k, k, dimnames = list(names, names))
  if (nzchar(d$differ[r])) for (pair in strsplit(d$differ[r], ";")[[1]]) {
    ab <- strsplit(pair, "-")[[1]]; m[ab[1], ab[2]] <- TRUE; m[ab[2], ab[1]] <- TRUE
  }
  letters_ <- multcompLetters(m)$Letters
  out[[r]] <- data.frame(pattern = d$pattern[r], group = names, letters = unname(letters_[names]))
}
write.csv(do.call(rbind, out), args[2], row.names = FALSE, quote = FALSE)
writeLines(c(R.version.string, paste("multcompView", packageVersion("multcompView"))),
           file.path(dirname(args[2]), "r_ref_versions.txt"))
