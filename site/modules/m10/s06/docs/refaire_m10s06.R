# Séance 10.6 — Refaire le mémoire : calculer tous les nombres, remplir les trous de modele_memoire.txt, écrire memoire.md
#  Rscript refaire_m10s06.R        (dans le dossier de tp_m10s06.R, credit.csv et modele_memoire.txt ; quelques secondes)
source("tp_m10s06.R")
fr <- function(v, k = 0) paste0("$", sub(".", "{,}", f(v, k), fixed = TRUE), "$")
r <- resultats(); y <- MAUVAIS[EXA]; g <- FAMILLE[EXA]; A <- reduire(X[APP, ], X[APP, ]); B <- reduire(X[APP, ], X[EXA, ])
p <- chance(logit(A, MAUVAIS[APP] * 1), B); a <- (p > SEUIL)[g == "célibataire" & !y]; b <- (p > SEUIL)[g == "marié" & !y]; v <- function(u) mean(u) * (1 - mean(u)) / length(u)
n <- sapply(1060 + 97 * (0:19), function(s) aire(reseau(A, MAUVAIS[APP] * 1, B, s), y))
N <- c(lapply(r, function(t) fr(t[1], t[2])), list(md5 = md5("credit.csv"), mauvais = fr(100 * mean(MAUVAIS), 1), appris = fr(length(APP)), seuil = fr(100 * SEUIL), reperes = fr(100 * mean((p > SEUIL)[y]), 1),
  ecart = fr(100 * (mean(a) - mean(b)), 1), se = fr(100 * sqrt(v(a) + v(b)), 1), reseau_min = fr(min(n), 3), reseau_max = fr(max(n), 3), reseau_moy = fr(mean(n), 3)))
t <- readLines("modele_memoire.txt", encoding = "UTF-8"); for (k in names(N)) t <- gsub(paste0("{{", k, "}}"), N[[k]], t, fixed = TRUE)
stopifnot(!any(grepl("{{", t, fixed = TRUE)))  # un trou oublié arrête le programme
writeLines(t, "memoire.md", useBytes = TRUE); dire("memoire.md : ", length(N), " nombres écrits, aucun trou oublié")
