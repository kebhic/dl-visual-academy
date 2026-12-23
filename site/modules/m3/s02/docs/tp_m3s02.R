# Module 3, séance 3.2 — Une référence honnête : la saison et le Ramadan.
# TP en R de base ; sorties identiques au programme Python (NumPy, SciPy).
#
#     Rscript tp_m3s02.R        exécute les sept parties (quelques secondes)
#     Rscript tp_m3s02.R 4      exécute seulement la partie 4
#
# Données RÉELLES : indice des prix à la consommation de la ville d'Alger (ONS, base 2001 = 100), janvier 2002 à
# décembre 2025, d'après les classeurs de la Banque d'Algérie (fichier ipc_alger_2002_2025.csv de la séance 3.1), et
# billets en circulation (base_mensuelle_2002_2025.csv). pi_t = 100 (I_t / I_{t-1} - 1), à partir de février 2002.
f <- function(v, k = 4) sprintf(paste0("%.", k, "f"), v)
montrer <- function(nom, v, k = 4) {
  v[abs(v) < 0.5 * 10^-k] <- 0                          # évite l'affichage -0.0000
  cat(nom, " : ", paste(f(v, k), collapse = " "), "\n", sep = "")
}

large <- function(s, n) paste0(s, strrep(" ", n - length(utf8ToInt(s))))   # complète par des espaces

# Calendrier hégirien arithmétique (tabulaire) : 354 ou 355 jours, 11 années abondantes sur 30.
# Jour julien d'une date hégirienne ; 1948439,5 = 1er muharram de l'an 1.
jj_hegire <- function(an, mois, jour)
  jour + ceiling(29.5 * (mois - 1)) + (an - 1) * 354 + floor((3 + 11 * an) / 30) + 1948439.5 - 1

date_jj <- function(jj) as.Date(jj - 2440587.5, origin = "1970-01-01")   # jour julien -> date grégorienne

# Périodes grégoriennes d'un événement hégirien (mois m, jours j0 à j1), années 1421 à 1450 : premier jour, lendemain du dernier.
periodes <- function(m, j0, j1)
  data.frame(debut = date_jj(jj_hegire(1421:1450, m, j0)), fin = date_jj(jj_hegire(1421:1450, m, j1) + 1))

# Part des jours du mois (an, mois) qui tombent dans l'une des périodes P.
part <- function(an, mois, P) {
  d0 <- as.Date(sprintf("%d-%02d-01", an, mois))
  d1 <- as.Date(sprintf("%d-%02d-01", an + mois %/% 12, mois %% 12 + 1))
  sum(pmax(0, as.numeric(pmin(d1, P$fin) - pmax(d0, P$debut)))) / as.numeric(d1 - d0)
}

RAMADAN <- periodes(9, 1, 29); RAMADAN$fin <- date_jj(jj_hegire(1421:1450, 10, 1))
ADHA <- periodes(12, 1, 10)                              # les dix premiers jours du mois du pèlerinage ; l'Aïd el-Adha est le 10

# La série réelle. t = 1 : janvier 2002 ; pi[1] n'est pas défini (NA) et n'est jamais utilisé.
I <- read.csv("ipc_alger_2002_2025.csv")$indice; N <- length(I)
pi <- c(NA, 100 * (I[-1] / I[-N] - 1))
parts <- function(P) sapply(-1:(N - 1), function(t) part(2002 + t %/% 12, t %% 12 + 1, P))   # de décembre 2001 à la fin
r <- parts(RAMADAN); a <- parts(ADHA)                    # r[t + 1] : part de Ramadan du mois t ; de même pour a
B <- read.csv("base_mensuelle_2002_2025.csv")$billets_mds_da                                 # B[1] : décembre 2001
v <- 100 * (B[-1] / B[-(N + 1)] - 1)                     # variation des billets en circulation, mois t

retard <- function(x, k) c(rep(NA, k), x[1:(length(x) - k)])

# Les variables ajoutées aux douze effets de mois et aux p retards de pi : une ligne par mois.
SANS <- matrix(0, N, 0)
RAM <- cbind(r[-1], r[-(N + 1)])                         # r_t, r_{t-1}
EXTRA <- list("sans Ramadan" = SANS, "avec Ramadan" = RAM, "+ Aïd el-Adha" = cbind(RAM, a[-1], a[-(N + 1)]),
              "+ billets 1-3" = cbind(RAM, retard(v, 1), retard(v, 2), retard(v, 3)),
              "+ billets 13-15" = cbind(RAM, retard(v, 13), retard(v, 14), retard(v, 15)))

rmse <- function(e) sqrt(mean(e^2))

# Régresseurs du mois t : 12 indicatrices de mois, p retards de y, puis la ligne t des variables ajoutées X.
regresseurs <- function(y, X, p, t) c(diag(12)[(t - 1) %% 12 + 1, ], if (p > 0) y[t - (1:p)], X[t, ])

# MCO sur l'estimation (mois debut ... NE, lignes complètes seulement).
mco <- function(X, p, debut = 2, fin = 192) {
  T <- max(debut, p + 1):fin; L <- t(sapply(T, function(t) regresseurs(pi, X, p, t))); Y <- pi[T]
  k <- !is.na(rowSums(L)); L <- L[k, ]; Y <- Y[k]
  b <- solve(crossprod(L), crossprod(L, Y))[, 1]; e <- Y - L %*% b; ddl <- length(Y) - ncol(L)
  se <- sqrt(diag(sum(e^2) / ddl * solve(crossprod(L))))
  list(b = b, se = se, scr = sum(e^2), ddl = ddl, n = length(Y))
}

# Test F : les variables que le modèle libre l ajoute au modèle contraint c sont-elles nulles ? (mêmes observations)
test_F <- function(c, l) {
  q <- c$ddl - l$ddl; F <- ((c$scr - l$scr) / q) / (l$scr / l$ddl)
  c(F, q, l$ddl, pf(F, q, l$ddl, lower.tail = FALSE))
}

# Prévision itérée à h pas depuis l'origine o (mois 1 ... o connus) ; le calendrier des mois prévus est connu.
prevoir <- function(b, X, p, o, h) {
  y <- pi[1:o]
  for (t in (o + 1):(o + h)) y <- c(y, sum(regresseurs(y, X, p, t) * b))
  y[o + h]
}

# Test de Diebold et Mariano (1995), correction de Harvey, Leybourne et Newbold (1997) ;
# poids de Bartlett (Newey et West, 1987) si la variance à poids rectangulaires n'est pas positive.
diebold_mariano <- function(e1, e2, h) {
  d <- e1^2 - e2^2; n <- length(d); db <- mean(d)
  g <- sapply(0:(h - 1), function(k) sum((d[(k + 1):n] - db) * (d[1:(n - k)] - db)) / n)
  V <- g[1] + 2 * sum(g[-1])
  if (V <= 0) V <- g[1] + 2 * sum((1 - (1:(h - 1)) / h) * g[-1])
  s <- db / sqrt(V / n) * sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
  c(s, 2 * pt(abs(s), n - 1, lower.tail = FALSE))
}

# Le découpage de la séance 3.1 : estimation 2002-2017, validation 2018-2020 (36 mois), test 2021-2025 (60 mois) ; les
# paramètres restent fixés sur l'estimation. Erreurs réalisé - prévu à l'horizon h, pour les mois prévus de deb + 1 à fin.
NE <- 192; NV <- 228

erreurs <- function(X, p, h, deb = NV, fin = N) {
  b <- mco(X, p)$b
  sapply(deb:(fin - h), function(o) pi[o + h] - prevoir(b, X, p, o, h))
}

erreurs_naif <- function(k, h)                           # k = 1 : dernier mois connu ; k = 12 : même mois, un an avant
  sapply(NV:(N - h), function(o) pi[o + h] - pi[if (k == 1) o else o + h - 12])

choisir <- function(X) {                                 # ordre p = 0 ... 3 choisi sur la validation, à un mois
  w <- sapply(0:3, function(p) rmse(erreurs(X, p, 1, NE, NV))); list(p = which.min(w) - 1, w = w)
}

P <- choisir(RAM)$p                                      # ordre de la référence

partie1 <- function() {
  for (k in c(3, 16, 25))
    cat(sprintf("Ramadan : du %s au %s | Aïd el-Adha : %s\n", RAMADAN$debut[k], RAMADAN$fin[k] - 1, ADHA$fin[k] - 1))
  cat("dérive annuelle (jours) : ", f(365.2425 - 354.3667, 2), "\n", sep = "")
  montrer("part de Ramadan, janvier à décembre 2024", r[266:277])
  cat("mois touchés par le Ramadan, 2002-2025 :", sum(r[-1] > 0), "sur", N); cat("\n")
  s <- list("estimation" = 2:NE, "validation" = (NE + 1):NV, "test" = (NV + 1):N)
  for (nom in names(s)) { t <- s[[nom]]
    cat(sprintf("mois de Ramadan par mois civil, %s : ", nom), paste(sapply(0:11, function(m) sum(r[t + 1] > 0 & (t - 1) %% 12 == m)), collapse = " "), "\n", sep = "") }
}

partie2 <- function() {
  ch <- choisir(SANS)
  montrer("AR saisonnier, RMSE de validation, p = 0 ... 3", ch$w); cat("ordre retenu : p =", ch$p); cat("\n")
  m <- mco(SANS, ch$p); cat("observations :", m$n, "| degrés de liberté :", m$ddl); cat("\n")
  montrer("12 effets de mois", m$b[1:12], 3); montrer("retards", m$b[-(1:12)], 3); montrer("écarts-types", m$se[-(1:12)], 3)
}

partie3 <- function() {
  ch <- choisir(RAM)
  montrer("AR saisonnier + Ramadan, RMSE de validation, p = 0 ... 3", ch$w); cat("ordre retenu : p =", ch$p); cat("\n")
  c0 <- mco(SANS, ch$p); m <- mco(RAM, ch$p); j <- 13:length(m$b)
  montrer("12 effets de mois", m$b[1:12], 3); montrer("retards 1, 2 ; r_t, r_{t-1}", m$b[j], 3)
  montrer("écarts-types", m$se[j], 3); montrer("statistiques t", m$b[j] / m$se[j], 2)
  F <- test_F(c0, m)
  cat(sprintf("SCR sans et avec Ramadan : %s %s | F(%d, %d) = %s, p = %s\n", f(c0$scr, 3), f(m$scr, 3), F[2], F[3], f(F[1], 2), f(F[4])))
}

partie4 <- function() {
  d <- 17                                                # même échantillon pour tous : depuis mai 2003
  base <- mco(RAM, P, d); ad <- mco(EXTRA[["+ Aïd el-Adha"]], P, d); j <- length(ad$b) - 1:0
  montrer("a_t, a_{t-1} : coefficients", ad$b[j], 3); montrer("écarts-types", ad$se[j], 3)
  F <- test_F(base, ad); cat(sprintf("Aïd el-Adha : F(%d, %d) = %s, p = %s\n", F[2], F[3], f(F[1], 2), f(F[4])))
  for (nom in c("+ billets 1-3", "+ billets 13-15")) {
    X <- EXTRA[[nom]]; Y <- cbind(EXTRA[["+ Aïd el-Adha"]], X[, 3:5])
    F1 <- test_F(base, mco(X, P, d)); F2 <- test_F(ad, mco(Y, P, d))
    cat(sprintf("%s : sans l'Aïd F = %s, p = %s | avec l'Aïd F = %s, p = %s\n", nom, f(F1[1], 2), f(F1[4]), f(F2[1], 2), f(F2[4])))
  }
  for (nom in names(EXTRA))
    cat("validation, p = ", P, ", ", large(nom, 16), ": ", paste(sapply(c(1, 3, 12), function(h) f(rmse(erreurs(EXTRA[[nom]], P, h, NE, NV)))), collapse = " "), "\n", sep = "")
}

partie5 <- function() {
  b0 <- mco(SANS, P)$b; b1 <- mco(RAM, P)$b; o <- 266    # mars 2024 (t = 267), prévu depuis février
  montrer("janvier, février, mars 2024", pi[(o - 1):(o + 1)]); montrer("r février, r mars", r[o + 1:2])
  montrer("mars 2024 prévu, sans puis avec Ramadan", c(prevoir(b0, SANS, P, o, 1), prevoir(b1, RAM, P, o, 1)))
  L <- list("naïf" = function(h) erreurs_naif(1, h), "naïf saisonnier" = function(h) erreurs_naif(12, h),
            "AR saisonnier" = function(h) erreurs(SANS, P, h), "AR saisonnier + Ramadan" = function(h) erreurs(RAM, P, h))
  for (nom in names(L))
    cat(large(nom, 24), " RMSE à 1, 3, 12 mois : ", paste(sapply(c(1, 3, 12), function(h) f(rmse(L[[nom]](h)))), collapse = " "),
        " | erreur moyenne à 1 mois : ", f(mean(L[[nom]](1))), "\n", sep = "")
  cat("réalisé moyen, test :", f(mean(pi[(NV + 1):N])), "| estimation :", f(mean(pi[2:NE]))); cat("\n")
}

partie6 <- function() {
  for (h in c(1, 3, 12)) {
    e0 <- erreurs(SANS, P, h); e1 <- erreurs(RAM, P, h); ram <- r[NV:(N - h) + h + 1] > 0
    cat(sprintf("h = %d : %d prévisions dont %d mois de Ramadan\n", h, length(e0), sum(ram)))
    montrer("  RMSE sans Ramadan : mois de Ramadan, autres", c(rmse(e0[ram]), rmse(e0[!ram])))
    montrer("  RMSE avec Ramadan : mois de Ramadan, autres", c(rmse(e1[ram]), rmse(e1[!ram])))
    L <- list("AR saisonnier" = e0, "naïf" = erreurs_naif(1, h), "naïf saisonnier" = erreurs_naif(12, h))
    for (nom in names(L)) { s <- diebold_mariano(e1, L[[nom]], h); cat(sprintf("  Diebold-Mariano contre %s : %s, p = %s\n", nom, f(s[1], 3), f(s[2]))) }
  }
}

partie7 <- function() {
  e <- erreurs(RAM, P, 1)
  for (k in 0:4) montrer(sprintf("%d : RMSE à 1 mois, erreur moyenne", 2021 + k), c(rmse(e[12 * k + 1:12]), mean(e[12 * k + 1:12])), 3)
  for (nom in c("+ Aïd el-Adha", "+ billets 1-3", "+ billets 13-15"))         # refusés par la validation : à tort ?
    cat("test, ", large(nom, 16), ": ", paste(sapply(c(1, 3, 12), function(h) f(rmse(erreurs(EXTRA[[nom]], P, h)))), collapse = " "), "\n", sep = "")
}

PARTIES <- list(partie1, partie2, partie3, partie4, partie5, partie6, partie7)
if (sys.nframe() == 0) {
  args <- commandArgs(trailingOnly = TRUE)
  choix <- if (length(args)) as.integer(args) else seq_along(PARTIES)
  for (k in choix) { cat(sprintf("--- partie %d\n", k)); PARTIES[[k]]() }
}
