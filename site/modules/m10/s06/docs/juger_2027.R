# Module 4, séance 4.6 — Juger la prévision de 2027. À relancer quand de nouveaux mois sont publiés.
# Rscript juger_2027.R [fichier des indices]     (colonnes date, indice ; par défaut ipc_alger_2002_2026.csv, à compléter)
invisible(suppressWarnings(Sys.setlocale("LC_CTYPE", "C.UTF-8")))
f <- function(v, k = 2) sprintf(paste0("%.", k, "f"), ifelse(abs(v) < 0.5 * 10^-k, 0, v)); a <- commandArgs(TRUE); fich <- if (length(a)) a[1] else "ipc_alger_2002_2026.csv"
if (unname(tools::md5sum("previsions_figees_2027.csv")) != "b5b9cc2e2e9c55b726a6be643367a62a") stop("le fichier figé a été modifié")
P <- read.csv("previsions_figees_2027.csv", fileEncoding = "UTF-8", stringsAsFactors = FALSE); D <- read.csv(fich); I <- D$indice; names(I) <- D$date
note <- function(y, l, u) (u - l) + 10 * (max(l - y, 0) + max(y - u, 0)); mois <- c("2026-11", "2026-12", sprintf("2027-%02d", 1:12)); avant <- c("2026-10", mois[-14]); modeles <- unique(P$modele); S <- list(); n <- 0
for (i in 1:14) if (all(c(mois[i], avant[i]) %in% names(I))) {
  y <- 100 * (I[[mois[i]]] / I[[avant[i]]] - 1); L <- P[P$mesure == paste0("mois ", substr(mois[i], 6, 7), "/", substr(mois[i], 1, 4)), ]; n <- n + 1; S[[n]] <- mapply(function(l, u) note(y, l, u), L$q100, L$q900); m <- L[3, ]
  cat(mois[i], " : observé ", f(y), ", prévu ", f(m$q500), " [", f(m$q100), " ; ", f(m$q900), "] ", if (y >= m$q100 && y <= m$q900) "dans les 80 %" else "hors des 80 %", "\n", sep = "")
}
if (n == 0) cat("aucun mois à juger pour l'instant : la prévision commence en novembre 2026\n") else cat(n, " mois jugés ; score moyen : ", paste(modeles, f(rowMeans(do.call(cbind, S))), collapse = ", "), "\n", sep = "")
if (all(mois %in% names(I))) { a6 <- I[sprintf("2026-%02d", 1:12)]; a7 <- I[sprintf("2027-%02d", 1:12)]; v <- c(100 * (mean(a7) / mean(a6) - 1), 100 * (a7[[12]] / a6[[12]] - 1))
  for (j in 1:2) { L <- P[P$mesure == c("moyenne annuelle 2027", "glissement decembre 2027")[j], ]; cat(L$mesure[1], " : observé ", f(v[j]), " ; scores : ", paste(L$modele, f(mapply(function(l, u) note(v[j], l, u), L$q100, L$q900)), collapse = ", "), "\n", sep = "") } }
