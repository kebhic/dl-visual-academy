# Module 3, séance 3.6 — Rédiger et présenter : de la référence à la note de prévision
# TP en R de base ; sorties identiques au programme Python (NumPy et SciPy).
#
#     Rscript tp_m3s06.R        exécute les huit parties (quelques secondes)
#     Rscript tp_m3s06.R 4      exécute seulement la partie 4
#
# Données RÉELLES : indice des prix à la consommation de la ville d'Alger (ONS, base 2001 = 100), janvier 2002 à
# décembre 2025, d'après les classeurs de la Banque d'Algérie (fichier ipc_alger_2002_2025.csv de la séance 3.1).
# pi_t = 100 (I_t / I_{t-1} - 1), à partir de février 2002.
M <- 2147483647
f <- function(v, k = 4) sprintf(paste0("%.", k, "f"), v)
montrer <- function(nom, v, k = 4) {
  v[abs(v) < 0.5 * 10^-k] <- 0                          # évite l'affichage -0.0000
  cat(nom, " : ", paste(f(v, k), collapse = " "), "\n", sep = "")
}

# Générateur de Park et Miller : s <- 16807 s mod (2^31 - 1) ; dix valeurs jetées ; normale = somme de 12 uniformes - 6.
pm_nouveau <- function(graine) { g <- new.env(); g$s <- graine; pm_uniformes(g, 10); g }
pm_uniformes <- function(g, n) {
  u <- numeric(n)
  for (i in seq_len(n)) { g$s <- (16807 * g$s) %% M; u[i] <- g$s / M }
  u
}
pm_normales <- function(g, n) sapply(seq_len(n), function(i) sum(pm_uniformes(g, 12)) - 6)

# Calendrier hégirien arithmétique (tabulaire) : 354 ou 355 jours, 11 années abondantes sur 30.
# Jour julien d'une date hégirienne ; 1948439,5 = 1er muharram de l'an 1.
jj_hegire <- function(an, mois, jour)
  jour + ceiling(29.5 * (mois - 1)) + (an - 1) * 354 + floor((3 + 11 * an) / 30) + 1948439.5 - 1

date_jj <- function(jj) as.Date(jj - 2440587.5, origin = "1970-01-01")   # jour julien -> date grégorienne

# Premier jour de Ramadan (mois 9) et premier jour de Chawwal (mois 10), années 1420 à 1450 de l'hégire.
ramadans <- function(a0 = 1420, a1 = 1450)
  data.frame(debut = date_jj(jj_hegire(a0:a1, 9, 1)), fin = date_jj(jj_hegire(a0:a1, 10, 1)))

# Part des jours du mois (an, mois) qui tombent en Ramadan.
part_ramadan <- function(an, mois, P) {
  d0 <- as.Date(sprintf("%d-%02d-01", an, mois))
  d1 <- as.Date(sprintf("%d-%02d-01", an + mois %/% 12, mois %% 12 + 1))
  sum(pmax(0, as.numeric(pmin(d1, P$fin) - pmax(d0, P$debut)))) / as.numeric(d1 - d0)
}

# La série réelle et la part de Ramadan. r[k] : part de Ramadan du mois k, compté depuis le décembre qui précède
# la série (r[1] = décembre 2001), et 12 mois au-delà.
charger_serie <- function(fichier = "ipc_alger_2002_2025.csv") {
  x <- read.csv(fichier); I <- x$indice; a0 <- as.integer(substr(x$date[1], 1, 4)); n <- length(I)
  pi <- c(NA, 100 * (I[-1] / I[-n] - 1)); P <- ramadans()
  r <- sapply(0:(n + 12), function(k) part_ramadan(a0 + (k - 1) %/% 12, (k - 1) %% 12 + 1, P))
  list(pi = pi, r = r, a0 = a0, source = "IPC d'Alger (ONS), données réelles")
}

rmse <- function(e) sqrt(mean(e^2))

# Référence du projet : 12 indicatrices de mois, pi_{t-1}, pi_{t-2}, r_t et r_{t-1} (16 coefficients), par MCO sur les fin
# premiers mois. Ici t = 1 désigne janvier 2002 ; r[t + 1] est la part de Ramadan du mois t ; premier mois utilisable : t = 4.
matrice <- function(y, r, T) cbind(diag(12)[(T - 1) %% 12 + 1, , drop = FALSE], y[T - 1], y[T - 2], r[T + 1], r[T])

# Estimation complète : coefficients, écarts-types, sigma (racine de SCR / ddl), résidus.
estimer <- function(y, r, fin) {
  X <- matrice(y, r, 4:fin); b <- solve(crossprod(X), crossprod(X, y[4:fin]))[, 1]; e <- as.vector(y[4:fin] - X %*% b); ddl <- length(e) - 16; s2 <- sum(e^2) / ddl
  list(b = b, se = sqrt(diag(s2 * solve(crossprod(X)))), sigma = sqrt(s2), ddl = ddl, e = e)
}

# Prévision itérée à H mois : chaque prévision sert de retard aux deux suivantes ; saison et Ramadan connus d'avance.
# chocs : erreurs ajoutées chaque mois (zéro pour la prévision, tirées au hasard pour le bootstrap).
prevoir <- function(b, r, hist, H, chocs = numeric(H)) {
  n <- length(hist); y1 <- hist[n]; y2 <- hist[n - 1]; out <- numeric(H)
  for (h in 1:H) {
    t <- n + h; y <- b[(t - 1) %% 12 + 1] + b[13] * y1 + b[14] * y2 + b[15] * r[t + 1] + b[16] * r[t] + chocs[h]
    y2 <- y1; y1 <- y; out[h] <- y
  }
  out
}

# Écart-type de l'erreur à h mois d'un AR(2) : sigma x racine(psi_0^2 + ... + psi_{h-1}^2), avec psi_0 = 1,
# psi_1 = phi_1, puis psi_j = phi_1 psi_{j-1} + phi_2 psi_{j-2}.
ecart_h <- function(E, h) {
  psi <- c(1, E$b[13])
  while (length(psi) < h) { n <- length(psi); psi <- c(psi, E$b[13] * psi[n] + E$b[14] * psi[n - 1]) }
  E$sigma * sqrt(sum(psi[1:h]^2))
}

# Test de couverture de Kupiec (1995) : x sorties sur n quand on en attend une proportion p0 ; LR suit un khi-deux à 1 ddl.
kupiec <- function(x, n, p0) {
  q <- x / n; l0 <- (n - x) * log(1 - p0) + x * log(p0)
  l1 <- (if (q < 1) (n - x) * log(1 - q) else 0) + (if (x > 0) x * log(q) else 0)
  LR <- max(0, -2 * (l0 - l1)); c(LR, pchisq(LR, 1, lower.tail = FALSE))
}

# Indice des prix ; inflation annuelle en %, sur les m premiers mois : moyenne des mois comparée à celle des mêmes mois
# de l'année précédente, et glissement du dernier mois sur un an.
indice <- function(p, base) base * cumprod(1 + p / 100)
annuel <- function(J, J0) { m <- length(J); c(100 * (mean(J) / mean(J0[1:m]) - 1), 100 * (J[m] / J0[m] - 1)) }
lire_indice <- function(fichier) read.csv(fichier)$indice

# Les données : 288 mois ; le test 2021-2025 a servi à juger ; la prévision porte sur les 12 mois de 2026.
D <- charger_serie(); pi <- D$pi; r <- D$r; A0 <- D$a0; N <- length(pi); NV <- 228; AN <- A0 + N / 12
I <- lire_indice("ipc_alger_2002_2025.csv"); Z80 <- qnorm(0.90); Z95 <- qnorm(0.975)
MOIS <- c("janvier", "février", "mars", "avril", "mai", "juin", "juillet", "août", "septembre", "octobre", "novembre", "décembre")
PISTES <- c("référence", "MLP à 12 cases", "correction de niveau", "hybride")
cale <- function(m, n = 9) paste0(m, strrep(" ", n - length(utf8ToInt(m))))

# Au test : le modèle de l'année est réestimé en janvier. Erreurs à h mois et écarts-types annoncés.
erreurs_test <- function(h) {
  E <- lapply(seq(NV, N - 12, 12), function(fin) estimer(pi, r, fin)); o <- NV:(N - h); an <- function(k) E[[k %/% 12 - NV / 12 + 1]]
  list(e = sapply(o, function(k) pi[k + h] - prevoir(an(k)$b, r, pi[1:k], h)[h]), s = sapply(o, function(k) ecart_h(an(k), h)))
}

# Bootstrap des résidus : 999 trajectoires de l'indice sur 12 mois ; chaque mois, un résidu passé tiré au hasard (graine 3601).
trajectoires <- function(A, reps = 999) {
  g <- pm_nouveau(3601); n <- length(A$e)
  t(sapply(1:reps, function(k) indice(prevoir(A$b, r, pi, 12, A$e[floor(pm_uniformes(g, 12) * n) + 1]), I[N])))
}

# Un tableau écrit par figer_2026 : une ligne par mois, une colonne par modèle.
lire_tableau <- function(fichier) as.matrix(read.csv(fichier)[, -1])

# Les mois de 2026 déjà publiés (fichier ipc_alger_2026.csv). Le programme juge tous les mois présents : ajouter une
# ligne au fichier suffit pour mettre le verdict à jour.
observe <- function() { J <- lire_indice("ipc_alger_2026.csv"); list(J = J, obs = 100 * (J / c(I[N], J[-length(J)]) - 1)) }

partie1 <- function() {
  cat(D$source, "\n", sep = "")
  for (k in 1:2) {
    lib <- c("2002-2020", "2002-2025")[k]; E <- estimer(pi, r, c(NV, N)[k])
    montrer(sprintf("%s (%d ddl) : phi_1, phi_2, beta_0, beta_1, sigma", lib, E$ddl), c(E$b[13:16], E$sigma))
    montrer(paste(lib, ": écarts-types de phi_1, phi_2, beta_0, beta_1"), E$se[13:16])
  }
}

partie2 <- function() {
  A <- estimer(pi, r, N); p <- prevoir(A$b, r, pi, 12); cat(sprintf("prévision de %d, arrêtée en décembre %d :\n", AN, AN - 1))
  for (h in 1:12) { s <- ecart_h(A, h); m <- p[h]
    cat(sprintf("  %s Ramadan %s  prévision %s  écart-type %s  à 80 %% [%s ; %s]  à 95 %% [%s ; %s]\n", cale(MOIS[h]), f(r[N + h + 1], 3), f(m, 2), f(s, 3),
                f(m - Z80 * s, 2), f(m + Z80 * s, 2), f(m - Z95 * s, 2), f(m + Z95 * s, 2))) }
}

partie3 <- function() {
  for (h in c(1, 12)) {
    x <- erreurs_test(h); n <- length(x$e)
    for (niv in c(80, 95)) { k <- sum(abs(x$e) > (if (niv == 80) Z80 else Z95) * x$s); K <- kupiec(k, n, 1 - niv / 100)
      cat(sprintf("à %2d mois, intervalle à %d %% : %2d hors sur %d, couverture %s, Kupiec LR = %s, p = %s\n", h, niv, k, n, f(1 - k / n, 3), f(K[1], 3), f(K[2], 3))) }
  }
}

partie4 <- function() {
  for (a in N / 12 - 7:1) { v <- annuel(I[12 * a + 1:12], I[12 * a - 12 + 1:12]); cat(sprintf("%d (observé) : moyenne annuelle %s %%, glissement de décembre %s %%\n", A0 + a, f(v[1], 2), f(v[2], 2))) }
  v <- annuel(indice(prevoir(estimer(pi, r, N)$b, r, pi, 12), I[N]), I[N - 11:0])
  cat(sprintf("%d (prévision) : moyenne annuelle %s %%, glissement de décembre %s %%\n", AN, f(v[1], 2), f(v[2], 2)))
}

partie5 <- function() {
  S <- t(apply(trajectoires(estimer(pi, r, N)), 1, annuel, I[N - 11:0])); noms <- c("moyenne annuelle", "glissement de décembre")
  for (j in 1:2) { s <- sort(S[, j])
    cat(sprintf("bootstrap, %s : médiane %s, à 80 %% [%s ; %s], à 95 %% [%s ; %s]\n", noms[j], f(median(s), 2), f(s[100], 2), f(s[900], 2), f(s[25], 2), f(s[975], 2))) }
}

# Les prévisions figées, puis la question du protocole : combien de mois faudrait-il pour départager une piste et la
# référence, si le gain du test se répétait ? n = (2 s / moyenne)^2, avec d = e_reference^2 - e_piste^2 sur les 60 mois.
partie6 <- function() {
  P <- lire_tableau("previsions_figees_2026.csv"); E <- lire_tableau("erreurs_test_pistes.csv")
  cat(sprintf("écart maximal entre la référence figée et la partie 2 : %s\n", f(max(abs(P[, 1] - prevoir(estimer(pi, r, N)$b, r, pi, 12))), 3)))
  for (j in 1:4) montrer(paste(cale(PISTES[j], 20), "prévisions de", AN), P[, j], 2)
  for (j in 1:4) {
    d <- E[, 1]^2 - E[, j]^2; m <- mean(d); s <- sd(d)
    suite <- if (j == 1) "" else paste0(", gain moyen ", f(m, 4), ", t = ", f(m / s * sqrt(60), 2), if (m > 0) paste(", mois nécessaires pour t = 2 :", ceiling((2 * s / m)^2)) else "")
    cat(sprintf("%s RMSE au test %s%s\n", cale(PISTES[j], 20), f(rmse(E[, j]), 3), suite))
  }
}

partie7 <- function() {
  O <- observe(); J <- O$J; m <- length(J); A <- estimer(pi, r, N); p <- prevoir(A$b, r, pi, 12)[1:m]; e <- O$obs - p; s <- sapply(1:m, function(h) ecart_h(A, h))
  for (h in 1:m) {
    etat <- if (abs(e[h]) > Z95 * s[h]) "hors de l'intervalle à 95 %" else if (abs(e[h]) > Z80 * s[h]) "hors de l'intervalle à 80 %" else "dans l'intervalle à 80 %"
    cat(sprintf("  %s prévu %s  observé %s  erreur %s  %s\n", cale(MOIS[h]), f(p[h], 2), f(O$obs[h], 2), f(e[h], 2), etat))
  }
  for (niv in c(80, 95)) { x <- sum(abs(e) > (if (niv == 80) Z80 else Z95) * s); K <- kupiec(x, m, 1 - niv / 100)
    cat(sprintf("intervalle à %d %% : %d hors sur %d, Kupiec LR = %s, p = %s\n", niv, x, m, f(K[1], 3), f(K[2], 3))) }
  J0 <- I[N - 11:0]; v <- annuel(J, J0); w <- annuel(indice(p, I[N]), J0); S <- t(apply(trajectoires(A)[, 1:m], 1, annuel, J0))
  noms <- c(sprintf("moyenne des %d premiers mois", m), paste(MOIS[m], "sur un an"))
  for (j in 1:2) { k <- sort(S[, j])
    cat(sprintf("%s : prévu %s %%, à 95 %% [%s ; %s], observé %s %% ; part des trajectoires plus hautes : %s %%\n", noms[j], f(w[j], 2), f(k[25], 2), f(k[975], 2), f(v[j], 2), f(100 * mean(S[, j] > v[j]), 1))) }
}

partie8 <- function() {
  obs <- observe()$obs; m <- length(obs); P <- lire_tableau("previsions_figees_2026.csv")[1:m, ]; e0 <- obs - P[, 1]
  for (j in 1:4) {
    e <- obs - P[, j]; bat <- if (j == 1) "" else sprintf(", mieux que la référence %d mois sur %d", sum(abs(e) < abs(e0)), m)
    cat(sprintf("%s RMSE %s, erreur moyenne %s%s\n", cale(PISTES[j], 20), f(rmse(e), 3), f(mean(e), 3), bat))
  }
  for (k in 1:2) { q <- if (k == 1) pi[N - 12 + 1:m] else rep(mean(pi[-1]), m)
    cat(sprintf("%s RMSE %s, erreur moyenne %s\n", cale(c("naïf saisonnier", "constante")[k], 20), f(rmse(obs - q), 3), f(mean(obs - q), 3))) }
  cat(sprintf("moyenne de pi : 2002-2025 %s, 2025 %s, %d (%d mois) %s\n", f(mean(pi[-1]), 3), f(mean(pi[N - 11:0]), 3), AN, m, f(mean(obs), 3)))
}

PARTIES <- list(partie1, partie2, partie3, partie4, partie5, partie6, partie7, partie8)
if (sys.nframe() == 0) {
  args <- commandArgs(trailingOnly = TRUE)
  choix <- if (length(args)) as.integer(args) else seq_along(PARTIES)
  for (k in choix) { cat(sprintf("--- partie %d\n", k)); PARTIES[[k]]() }
}
