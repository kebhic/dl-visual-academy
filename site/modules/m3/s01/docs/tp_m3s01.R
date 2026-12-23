# Module 3, séance 3.1 — La question et les données : l'inflation mensuelle d'Alger, 2002-2025.
# TP en R de base ; sorties identiques au programme Python (NumPy, SciPy).
#
#     Rscript tp_m3s01.R        exécute les sept parties
#     Rscript tp_m3s01.R 4      exécute seulement la partie 4
#
# Données RÉELLES : indice des prix à la consommation de la ville d'Alger (ONS, base 2001 = 100), janvier 2002 à
# décembre 2025, d'après le classeur de la Banque d'Algérie « Indice des prix à la consommation, base 2001 » (indice
# global, huit groupes de produits) et son classeur « Inflation en moyenne annuelle ». Second fichier : les 120 indices
# de la note annuelle de l'ONS 2015-2024, recopiés à part, pour comparer deux sources.
# Troisième fichier (partie 7) : base_mensuelle_2002_2025.csv, dinar, billets, M2 et taux interbancaire (Banque d'Algérie).

f <- function(v, k = 4) sprintf(paste0("%.", k, "f"), v)
montrer <- function(nom, v, k = 4) {
  v[abs(v) < 0.5 * 10^-k] <- 0                          # évite l'affichage -0.0000
  cat(nom, " : ", paste(f(v, k), collapse = " "), "\n", sep = "")
}
MOIS <- c("janv.", "févr.", "mars", "avr.", "mai", "juin", "juil.", "août", "sept.", "oct.", "nov.", "déc.")

# Calendrier hégirien arithmétique (tabulaire) : 354 ou 355 jours, 11 années abondantes sur 30.
# Jour julien d'une date hégirienne ; 1948439,5 = 1er muharram de l'an 1.
jj_hegire <- function(an, mois, jour)
  jour + ceiling(29.5 * (mois - 1)) + (an - 1) * 354 + floor((3 + 11 * an) / 30) + 1948439.5 - 1

date_jj <- function(jj) as.Date(jj - 2440587.5, origin = "1970-01-01")   # jour julien -> date grégorienne

# Premier jour de Ramadan (mois 9) et premier jour de Chawwal (mois 10), années 1422 à 1450 de l'hégire.
ramadans <- function(a0 = 1422, a1 = 1450)
  data.frame(debut = date_jj(jj_hegire(a0:a1, 9, 1)), fin = date_jj(jj_hegire(a0:a1, 10, 1)))

# Part des jours du mois (an, mois) qui tombent en Ramadan.
part_ramadan <- function(an, mois, P) {
  d0 <- as.Date(sprintf("%d-%02d-01", an, mois))
  d1 <- as.Date(sprintf("%d-%02d-01", an + mois %/% 12, mois %% 12 + 1))
  sum(pmax(0, as.numeric(pmin(d1, P$fin) - pmax(d0, P$debut)))) / as.numeric(d1 - d0)
}

# Les données. pi_t = 100 (I_t / I_{t-1} - 1), à partir de février 2002 : décembre 2001 n'existe que dans l'ancienne base
# (1989 = 100), avec un autre panier. t = 1 désigne janvier 2002 ; pi[1] n'est jamais utilisé.
D <- read.csv("ipc_alger_2002_2025.csv"); I <- D$indice; G <- as.matrix(D[, 3:10]); OFF <- D$inflation_annuelle_publiee_pct
POIDS <- c(430.9, 74.5, 92.9, 49.6, 62, 158.5, 45.2, 86.4) / 1000
N <- length(I); A0 <- as.integer(substr(D$date[1], 1, 4)); pi <- c(NA, 100 * (I[-1] / I[-N] - 1))
P <- ramadans()
r <- sapply(0:(N + 11), function(k) part_ramadan(A0 + k %/% 12, k %% 12 + 1, P))      # r[t] : mois t
rp <- c(part_ramadan(A0 - 1, 12, P), r)                                                # rp[t] : r_{t-1}

# Régression de pi_t sur douze indicatrices de mois, r_t et r_{t-1}, pour les mois de k.
regression <- function(k) {
  X0 <- diag(12)[(k - 1) %% 12 + 1, ]; X <- cbind(X0, r[k], rp[k]); y <- pi[k]; n <- length(k)
  b <- solve(crossprod(X), crossprod(X, y))[, 1]; e <- as.vector(y - X %*% b); s2 <- sum(e^2) / (n - 14); se <- sqrt(diag(s2 * solve(crossprod(X))))
  e0 <- y - X0 %*% solve(crossprod(X0), crossprod(X0, y)); tss <- sum((y - mean(y))^2); F <- ((sum(e0^2) - sum(e^2)) / 2) / s2
  list(b = b, se = se, e = e, R0 = 1 - sum(e0^2) / tss, R2 = 1 - sum(e^2) / tss, F = F, p = pf(F, 2, n - 14, lower.tail = FALSE), n = n)
}

T1 <- 2:N                                               # tous les mois où pi est connu (287)

# Les autres données de la Banque d'Algérie, en variations : v[t] est la variation du mois t (en %, en points pour le taux).
autres <- function() {
  B <- as.matrix(read.csv("base_mensuelle_2002_2025.csv")[, -1]); n <- nrow(B)          # ligne 1 : décembre 2001
  V <- 100 * (B[-1, ] / B[-n, ] - 1); V[, 5] <- B[-1, 5] - B[-n, 5]; V
}

# Les trois retards v[t-1], v[t-2], v[t-3] ajoutent-ils quelque chose à la saison, au Ramadan et à pi[t-1] ? Test F, 2002-2017.
apport <- function(v) {
  t <- 5:192; W <- cbind(v[t - 1], v[t - 2], v[t - 3]); k <- !is.na(rowSums(W)); t <- t[k]; W <- W[k, ]
  X <- cbind(diag(12)[(t - 1) %% 12 + 1, ], r[t], rp[t], pi[t - 1]); Z <- cbind(X, W)
  scr <- function(M) sum((pi[t] - M %*% solve(crossprod(M), crossprod(M, pi[t])))^2); s0 <- scr(X); s1 <- scr(Z); d <- length(t) - 18
  F <- ((s0 - s1) / 3) / (s1 / d); c(F, d, pf(F, 3, d, lower.tail = FALSE))
}

partie1 <- function() {
  cat(sprintf("%d mois, de %s à %s ; valeurs manquantes : %d\n", N, D$date[1], D$date[N], sum(is.na(I)) + sum(is.na(G))))
  cat(sprintf("indice : de %s (%s) à %s (%s) ; dernier %s\n", f(min(I), 2), D$date[which.min(I)], f(max(I), 2), D$date[which.max(I)], f(I[N], 2)))
  cat(sprintf("moyenne pondérée des huit groupes moins indice global : écart maximal %s\n", f(max(abs(G %*% POIDS - I)), 4)))
}

partie2 <- function() {
  a <- c(rep(NA, 23), sapply(24:N, function(t) 100 * (mean(I[t - 11:0]) / mean(I[t - 23:12]) - 1))); k <- which(!is.na(OFF)); e <- abs(a[k] - OFF[k])
  cat(sprintf("inflation annuelle recalculée moins publiée, %d mois (de %s à %s) : écart maximal %s, moyen %s\n", length(k), D$date[k[1]], D$date[N], f(max(e), 4), f(mean(e), 4)))
  J <- read.csv("ipc_alger_2015_2024.csv")$indice_2001_100; u <- abs(I[157:276] - J)
  cat(sprintf("Banque d'Algérie moins ONS, %d mois (2015-2024) : écart maximal %s ; en 2024 (deux décimales) : %s\n", length(J), f(max(u), 3), f(max(tail(u, 12)), 3)))
}

partie3 <- function() {
  m <- sapply(0:(N / 12 - 1), function(k) mean(I[12 * k + 1:12])); d <- I[seq(12, N, 12)]; n <- length(m)
  v <- list("moyenne annuelle" = 100 * (m[-1] / m[-n] - 1), "glissement de décembre" = 100 * (d[-1] / d[-n] - 1))
  for (nom in names(v)) { montrer(sprintf("inflation, %s, 2003 à 2013 (%%)", nom), v[[nom]][1:11], 2); montrer(sprintf("inflation, %s, 2014 à 2025 (%%)", nom), v[[nom]][12:23], 2) }
}

partie4 <- function() {
  x <- pi[T1]; n <- length(x); k0 <- T1[which.min(x)]; k1 <- T1[which.max(x)]
  cat(sprintf("inflation mensuelle (%d mois) : moyenne %s, écart-type %s ; minimum %s (%s), maximum %s (%s) ; mois négatifs : %s\n", n,
              f(mean(x), 3), f(sd(x), 3), f(min(x), 3), D$date[k0], f(max(x), 3), D$date[k1], f(mean(x < 0), 3)))
  montrer("moyenne par mois du calendrier, janvier ... décembre", sapply(1:12, function(m) mean(x[(T1 - 1) %% 12 + 1 == m])), 2)
  montrer("autocorrélations aux retards 1, 2, 3 et 12", sapply(c(1, 2, 3, 12), function(k) cor(x[(k + 1):n], x[1:(n - k)])), 3)
  C <- 100 * sweep(G[-1, ] - G[-N, ], 2, POIDS, "*") / I[-N]                            # contributions : leur somme est pi_t
  montrer("part de chaque groupe dans la variance de pi (%)", 100 * cov(C, x)[, 1] / var(x), 1)
}

partie5 <- function() {
  fort <- r[T1] >= 0.5; apres <- rp[T1] >= 0.5; autres <- !fort & !apres; x <- pi[T1]
  cat(sprintf("moyenne de pi : mois à moitié au moins en Ramadan (%d) %s ; mois suivants (%d) %s ; autres (%d) %s\n",
              sum(fort), f(mean(x[fort]), 3), sum(apres), f(mean(x[apres]), 3), sum(autres), f(mean(x[autres]), 3)))
  k <- list("2002-2025" = T1, "2002-2017" = T1[T1 <= 192], "2018-2025" = T1[T1 > 192])
  for (lib in names(k)) { R <- regression(k[[lib]])
    cat(sprintf("%s (%d mois) : r_t %s (%s), r_{t-1} %s (%s) ; R2 %s (mois seuls %s) ; F = %s, p = %s\n", lib, R$n, f(R$b[13], 3), f(R$se[13], 3),
                f(R$b[14], 3), f(R$se[14], 3), f(R$R2, 3), f(R$R0, 3), f(R$F, 2), format(signif(R$p, 2), digits = 2, scientific = R$p < 1e-4))) }
}

partie6 <- function() {
  s <- list("estimation" = 2:192, "validation" = 193:228, "test" = 229:288)
  for (nom in names(s)) { k <- s[[nom]]
    cat(sprintf("%-10s %s à %s : %3d mois, moyenne %s, écart-type %s, mois touchés par le Ramadan %d\n", nom, D$date[k[1]], D$date[k[length(k)]],
                length(k), f(mean(pi[k]), 3), f(sd(pi[k]), 3), sum(r[k] > 0))) }
}

partie7 <- function() {
  V <- autres(); noms <- c("euro", "dollar", "billets", "M2", "taux interbancaire")
  for (j in 1:5) { k <- which(!is.na(V[, j])); a <- apport(V[, j])
    cat(sprintf("%-18s : %d variations, dernière %s, écart-type %s | trois retards, 2002-2017 : F(3, %d) = %s, p = %s\n", noms[j], length(k), D$date[k[length(k)]],
                f(sd(V[k, j]), 3), a[2], f(a[1], 2), f(a[3], 4))) }
}

PARTIES <- list(partie1, partie2, partie3, partie4, partie5, partie6, partie7)
if (sys.nframe() == 0) {
  args <- commandArgs(trailingOnly = TRUE)
  choix <- if (length(args)) as.integer(args) else seq_along(PARTIES)
  for (k in choix) { cat(sprintf("--- partie %d\n", k)); PARTIES[[k]]() }
}
