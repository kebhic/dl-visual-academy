# Module 3, séance 3.5 — Comprendre les erreurs : que reste-t-il à apprendre ?
# TP en R de base : MLP, gradient et Adam écrits à la main ;
# sorties identiques au programme Python (PyTorch).
#
#     Rscript tp_m3s05.R        exécute les sept parties (environ trois minutes)
#     Rscript tp_m3s05.R 4      exécute seulement la partie 4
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

# Premier jour de Ramadan (mois 9) et premier jour de Chawwal (mois 10), années 1422 à 1450 de l'hégire.
ramadans <- function(a0 = 1422, a1 = 1450)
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
mco <- function(y, r, fin) { X <- matrice(y, r, 4:fin); solve(crossprod(X), crossprod(X, y[4:fin]))[, 1] }
residus <- function(y, r, b, T) as.vector(y[T] - matrice(y, r, T) %*% b)   # réalisé moins prévu à un mois, coefficients b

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

# Les données : 288 mois ; ce qui est connu avant le test : 2002-2020 (228 mois) ; test 2021-2025 (60 mois).
D <- charger_serie(); PI <- D$pi; R_ <- D$r; A0 <- D$a0; N <- length(PI); NV <- 228
B0 <- mco(PI, R_, NV); E0 <- residus(PI, R_, B0, 4:NV)
SIGMA <- sqrt(sum(E0^2) / (length(E0) - 16))               # écart-type estimé du bruit

# Le laboratoire (série SIMULÉE) : la référence estimée sur 2002-2020, un bruit normal d'écart-type SIGMA, et, si
# pente > 0, un effet de seuil pente x max(pi_{t-1} - 0,7 ; 0). Même calendrier, mêmes effets de mois que la série réelle ;
RL <- R_
simuler <- function(g, n, pente) {
  e <- SIGMA * pm_normales(g, n); y <- numeric(n); prec <- prec2 <- mean(PI[2:NV])
  for (t in 1:n) {
    y[t] <- B0[(t - 1) %% 12 + 1] + B0[13] * prec + B0[14] * prec2 + B0[15] * RL[t + 1] + B0[16] * RL[t] + pente * max(prec - 0.7, 0) + e[t]
    prec2 <- prec; prec <- y[t]
  }
  y
}
SER <- list(A = PI, B = simuler(pm_nouveau(3501), N, 0.8))
NOMS <- c(A = "A (réelle)", B = "B (simulée)")

# Test de Ljung et Box (1978) sur les m premières autocorrélations des résidus.
ljung_box <- function(e, m = 12) {
  n <- length(e); e <- e - mean(e); ac <- sapply(1:m, function(k) sum(e[(k + 1):n] * e[1:(n - k)]) / sum(e^2))
  Q <- n * (n + 2) * sum(ac^2 / (n - 1:m))
  list(ac = ac, Q = Q, p = pchisq(Q, m, lower.tail = FALSE))
}

# Test F : les colonnes W ajoutent-elles quelque chose aux 16 régresseurs X ?
test_f <- function(y, X, W) {
  s0 <- sum(.lm.fit(X, y)$residuals^2); Z <- cbind(X, W); s1 <- sum(.lm.fit(Z, y)$residuals^2)
  q <- ncol(W); d <- length(y) - ncol(Z); F <- ((s0 - s1) / q) / (s1 / d)
  c(F, q, d, pf(F, q, d, lower.tail = FALSE))
}

# RESET (Ramsey, 1969) : carré et cube de l'ajustement.
reset <- function(y, r, fin) { X <- matrice(y, r, 4:fin); h <- as.vector(X %*% mco(y, r, fin)); test_f(y[4:fin], X, cbind(h^2, h^3)) }

# Teräsvirta, Lin et Granger (1993), forme F, adaptée aux petits échantillons : les sept termes d'ordre 2 et 3 des deux
# variables soupçonnées, u = pi_{t-1} et v = r_t (seuil dans l'inflation, effet du Ramadan variable avec l'inflation).
terasvirta <- function(y, r, fin) {
  T <- 4:fin; u <- y[T - 1]; v <- r[T + 1]
  test_f(y[T], matrice(y, r, T), cbind(u^2, u * v, v^2, u^3, u^2 * v, u * v^2, v^3))
}

# Le modèle hybride (Zhang, 2003) : prévision = référence + correction d'un MLP 4 -> 8 (tanh) -> 1 entraîné sur les
# résidus. Entrées du mois t : pi_{t-1} et pi_{t-2} centrés-réduits, r_t, r_{t-1}. Moyenne et
# écart-type : tous les mois sauf les 96 derniers (2002-2017 pour la série réelle, comme à la séance 3.3).
mu0 <- function(y) mean(head(y, -96), na.rm = TRUE); sd0 <- function(y) sqrt(mean((head(y, -96) - mu0(y))^2, na.rm = TRUE))
entrees <- function(y, T) unname(cbind((y[T - 1] - mu0(y)) / sd0(y), (y[T - 2] - mu0(y)) / sd0(y), RL[T + 1], RL[T]))

# Le MLP : 49 paramètres ; poids uniformes sur [-1/racine(n) ; 1/racine(n)], Park et Miller, ordre W1, b1, w2, b2.
mlp_depart <- function(graine, n = 4, H = 8) {
  g <- pm_nouveau(graine); U <- function(k, fan) (2 * pm_uniformes(g, k) - 1) / sqrt(fan)
  P <- list(); P$W1 <- matrix(U(H * n, n), H, n, byrow = TRUE); P$b1 <- U(H, n); P$w2 <- U(H, H); P$b2 <- U(1, H); P
}
mlp_avant <- function(P, X) { A <- tanh(X %*% t(P$W1) + matrix(P$b1, nrow(X), length(P$b1), byrow = TRUE)); list(A = A, s = as.vector(A %*% P$w2) + P$b2) }
mlp_gradient <- function(P, X, y) {
  M <- mlp_avant(P, X); d <- 2 * (M$s - y) / length(y); dA <- outer(d, P$w2) * (1 - M$A^2)
  list(W1 = t(dA) %*% X, b1 = colSums(dA), w2 = as.vector(t(M$A) %*% d), b2 = sum(d))
}

# Chaque janvier (fin mois connus) : référence estimée sur fin - 36 mois ; le réseau apprend ses résidus (Adam, pas 0,01,
# 300 pas) ; tous les 10 pas, RMSE de la référence corrigée sur les 36 derniers mois ; on garde le meilleur pas.
GRAINES <- 3501:3505
.reseaux <- new.env()
entrainer <- function(nom, graine, fin) {
  cle <- paste(nom, graine, fin); if (!is.null(.reseaux[[cle]])) return(.reseaux[[cle]])
  y <- SER[[nom]]; fe <- fin - 36; s <- sd0(y); b <- mco(y, RL, fe); Te <- 4:fe; Tv <- (fe + 1):fin
  Xe <- entrees(y, Te); Ye <- residus(y, RL, b, Te) / s; Xv <- entrees(y, Tv); Yv <- residus(y, RL, b, Tv) / s
  P <- mlp_depart(graine); m1 <- lapply(P, function(p) 0 * p); m2 <- m1; meilleur <- list(rv = Inf)
  for (k in 1:300) {
    G <- mlp_gradient(P, Xe, Ye)
    for (nm in names(P)) {
      m1[[nm]] <- 0.9 * m1[[nm]] + 0.1 * G[[nm]]; m2[[nm]] <- 0.999 * m2[[nm]] + 0.001 * G[[nm]]^2
      P[[nm]] <- P[[nm]] - 0.01 / (1 - 0.9^k) * m1[[nm]] / (sqrt(m2[[nm]]) / sqrt(1 - 0.999^k) + 1e-8)
    }
    if (k %% 10 == 0) {
      rv <- rmse(mlp_avant(P, Xv)$s - Yv) * s
      if (rv < meilleur$rv) meilleur <- list(rv = rv, pas = k, P = P)
    }
  }
  .reseaux[[cle]] <- list(P = meilleur$P, pas = meilleur$pas, val = meilleur$rv, ref = rmse(residus(y, RL, b, Tv)))
  .reseaux[[cle]]
}
retenue <- function(nom, fin) GRAINES[which.min(sapply(GRAINES, function(g) entrainer(nom, g, fin)$val))]   # meilleure validation
correction <- function(nom, R, X) mlp_avant(R$P, X)$s * sd0(SER[[nom]])

# Au test, chaque année : la référence réestimée sur tous les mois connus, plus la correction du réseau de l'année.
fins <- function(nom) length(SER[[nom]]) - c(60, 48, 36, 24, 12)   # les cinq mois de janvier : 228 ... 276 mois connus si 288
TEST <- (NV + 1):N
erreurs_ref <- function(nom) { y <- SER[[nom]]; unlist(lapply(fins(nom), function(fin) residus(y, RL, mco(y, RL, fin), fin + 1:12))) }
corrections <- function(nom, X, graine = NULL)    # X : entrées des 60 mois de test ; graine imposée ou retenue
  unlist(lapply(1:5, function(j) { fin <- fins(nom)[j]
    correction(nom, entrainer(nom, if (is.null(graine)) retenue(nom, fin) else graine, fin), X[12 * (j - 1) + 1:12, ]) }))

ENTREES <- c("pi_{t-1}", "pi_{t-2}", "r_t", "r_{t-1}")
GRILLE <- c(-0.5, 0, 0.5, 1, 1.5, 2)

# Importance par permutation (Breiman, 2001 ; Fisher, Rudin et Dominici, 2019) : hausse moyenne de la RMSE de test
# quand on mélange une entrée, 50 mélanges de Fisher et Yates tirés par Park et Miller (graine 3510).
permutation <- function(nom, reps = 50) {
  X <- entrees(SER[[nom]], TEST); e0 <- erreurs_ref(nom); base <- rmse(e0 - corrections(nom, X)); g <- pm_nouveau(3510); n <- nrow(X)
  imp <- sapply(1:4, function(j) mean(sapply(1:reps, function(k) {
    idx <- 1:n
    for (i in (n - 1):1) { u <- floor(pm_uniformes(g, 1) * (i + 1)); tmp <- idx[i + 1]; idx[i + 1] <- idx[u + 1]; idx[u + 1] <- tmp }
    Xp <- X; Xp[, j] <- X[idx, j]; rmse(e0 - corrections(nom, Xp)) - base
  })))
  list(base = base, imp = imp)
}

# Dépendance partielle (Friedman, 2001) : pour chaque valeur x de pi_{t-1}, correction moyenne du dernier réseau
# (janvier 2025) sur les mois connus, quand on y remplace pi_{t-1} par x.
dependance <- function(nom) {
  y <- SER[[nom]]; X <- entrees(y, 4:276); R <- entrainer(nom, retenue(nom, 276), 276)
  sapply(GRILLE, function(x) { Xg <- X; Xg[, 1] <- (x - mu0(y)) / sd0(y); mean(correction(nom, R, Xg)) })
}

# Le laboratoire répété : 40 séries par cas (graine 3503) ; l'hybride bat-il la référence sur les 60 derniers mois ?
laboratoire <- function(n, pente, reps = 40) {
  g <- pm_nouveau(3503)
  t(sapply(1:reps, function(i) {
    nom <- paste(n, pente, i, sep = "_"); SER[[nom]] <<- simuler(g, n, pente); e0 <- erreurs_ref(nom)
    eh <- e0 - corrections(nom, entrees(SER[[nom]], (n - 59):n)); c(rmse(eh) / rmse(e0), diebold_mariano(eh, e0, 1)[2]) }))
}

MOIS <- c("janvier", "février", "mars", "avril", "mai", "juin", "juillet", "août", "septembre", "octobre", "novembre", "décembre")

partie1 <- function() {
  e <- erreurs_ref("A"); o <- order(-abs(e))[1:6]
  cat(sprintf("%s ; référence réestimée chaque janvier, test 2021-2025 : RMSE %s, erreur moyenne %s, sans mai 2025 : RMSE %s\n", D$source, f(rmse(e)), f(mean(e)), f(rmse(e[-53]))))
  for (i in o) { t <- TEST[i]; cat(sprintf("  %s %d : réalisé %s, prévu %s, erreur %s, part de Ramadan %s\n", MOIS[(t - 1) %% 12 + 1], A0 + (t - 1) %/% 12, f(PI[t], 2), f(PI[t] - e[i], 2), f(e[i], 2), f(RL[t + 1], 2))) }
  cat(sprintf("part des six plus grandes erreurs dans la somme des carrés : %s\n", f(sum(e[o]^2) / sum(e^2), 3)))
  ram <- RL[TEST + 1] > 0
  cat(sprintf("mois touchés par le Ramadan (%d) : RMSE %s, erreur moyenne %s | autres mois (%d) : RMSE %s, erreur moyenne %s\n",
              sum(ram), f(rmse(e[ram])), f(mean(e[ram])), sum(!ram), f(rmse(e[!ram])), f(mean(e[!ram]))))
}

partie2 <- function() {
  m <- (4:NV - 1) %% 12 + 1; montrer("série A, 2002-2020 : moyenne des résidus par mois, janvier ... décembre", sapply(1:12, function(k) mean(E0[m == k])), 3)
  cat(sprintf("série A : écart-type estimé du bruit %s\n", f(SIGMA)))
  for (nom in names(SER)) {
    y <- SER[[nom]]; lb <- ljung_box(residus(y, RL, mco(y, RL, NV), 4:NV)); F1 <- reset(y, RL, NV); F2 <- terasvirta(y, RL, NV)
    cat(sprintf("série %s | Ljung-Box Q = %s (p = %s) | RESET F(%d, %d) = %s (p = %s) | Teräsvirta F(%d, %d) = %s (p = %s)\n", NOMS[nom],
                f(lb$Q, 2), f(lb$p, 3), F1[2], F1[3], f(F1[1], 2), f(F1[4], 3), F2[2], F2[3], f(F2[1], 2), f(F2[4], 3)))
  }
}

# Puissance : part des séries simulées où le test de Teräsvirta rejette à 5 % (500 séries par cas, graine 3502).
partie3 <- function(reps = 500) {
  for (n in c(84, 228)) for (pente in c(0, 0.4, 0.8)) {
    g <- pm_nouveau(3502); k <- sum(sapply(1:reps, function(i) terasvirta(simuler(g, n, pente), RL, n)[4] < 0.05))
    cat(sprintf("%d mois, pente du seuil %s : le test rejette dans %s %% des séries\n", n, f(pente, 1), f(100 * k / reps, 1)))
  }
}

partie4 <- function() {
  for (nom in c("A", "B")) {
    y <- SER[[nom]]; X <- entrees(y, TEST); e0 <- erreurs_ref(nom); eh <- e0 - corrections(nom, X); d <- diebold_mariano(eh, e0, 1); haut <- y[TEST - 1] > 0.7
    for (fin in fins(nom)) {
      g <- retenue(nom, fin); R <- entrainer(nom, g, fin)
      cat(sprintf("série %s, janvier %d : graine retenue %d, pas %3d, validation : référence %s, hybride %s\n", NOMS[nom], A0 + fin / 12, g, R$pas, f(R$ref), f(R$val)))
    }
    cat(sprintf("   test : référence %s, hybride %s ; Diebold-Mariano %s (p = %s)\n", f(rmse(e0)), f(rmse(eh)), f(d[1], 2), f(d[2])))
    cat(sprintf("   test, graine imposée 3501 à 3505 : %s\n", paste(sapply(GRAINES, function(g) f(rmse(e0 - corrections(nom, X, g)))), collapse = " ")))
    cat(sprintf("   pi_{t-1} <= 0,7 (%d mois) : référence %s, hybride %s\n", sum(!haut), f(rmse(e0[!haut])), f(rmse(eh[!haut]))))
    cat(sprintf("   pi_{t-1} > 0,7 (%d mois) : référence %s, hybride %s\n", sum(haut), f(rmse(e0[haut])), f(rmse(eh[haut]))))
  }
}

partie5 <- function() {
  for (nom in c("A", "B")) {
    p <- permutation(nom)
    cat(sprintf("série %s : RMSE de l'hybride %s ; hausse quand on mélange %s\n", NOMS[nom], f(p$base), paste(sprintf("%s %s", ENTREES, f(p$imp)), collapse = ", ")))
    montrer(sprintf("série %s : dépendance partielle en pi_{t-1} = %s", NOMS[nom], paste(gsub("\\.", ",", GRILLE), collapse = " ; ")), dependance(nom), 3)
  }
}

partie6 <- function() {
  for (cas in list(c(144, 0.8), c(288, 0), c(288, 0.8))) {
    n <- cas[1]; pente <- cas[2]; q <- laboratoire(n, pente); k <- q[, 1] < 1; s <- q[, 2] < 0.05
    cat(sprintf("%d mois, pente %s : l'hybride gagne %d fois sur 40 (dont %d avec p < 0,05), perd %d fois (dont %d) ; rapport de RMSE médian %s\n",
                n, f(pente, 1), sum(k), sum(k & s), sum(!k), sum(!k & s), f(median(q[, 1]), 3)))
  }
}

# Le niveau : F de Fisher sur les 60 erreurs du test, une moyenne par année, puis une par période (2021-2023, 2024-2025) ;
# enfin, le test de Teräsvirta voit-il un changement de niveau ? (500 séries sans seuil, niveau +0,34 puis -0,15.)
partie7 <- function(reps = 500) {
  e <- erreurs_ref("A"); eh <- e - corrections("A", entrees(PI, TEST)); un <- matrix(1, 60, 1); an <- diag(5)[rep(1:5, each = 12), -1]; hausse <- matrix(as.numeric(1:60 <= 36), 60, 1)
  for (lib in c("référence", "hybride")) {
    x <- if (lib == "hybride") eh else e
    montrer(paste(lib, ": erreur moyenne, 2021 ... 2025"), colMeans(matrix(x, 12, 5)), 3)
    for (k in 1:2) {
      v <- test_f(x, un, list(an, hausse)[[k]])
      cat(sprintf("%s, %s : F(%d, %d) = %s (p = %s)\n", lib, c("une moyenne par année", "2021-2023 contre 2024-2025")[k], v[2], v[3], f(v[1], 2), f(v[4])))
    }
  }
  g <- pm_nouveau(3502)
  k <- sum(sapply(1:reps, function(i) { y <- simuler(g, N, 0); y[229:264] <- y[229:264] + 0.34; y[265:288] <- y[265:288] - 0.15; terasvirta(y, RL, N)[4] < 0.05 }))
  cat(sprintf("changement de niveau simulé : le test de Teräsvirta rejette dans %s %% des séries\n", f(100 * k / reps, 1)))
}

PARTIES <- list(partie1, partie2, partie3, partie4, partie5, partie6, partie7)
if (sys.nframe() == 0) {
  args <- commandArgs(trailingOnly = TRUE)
  choix <- if (length(args)) as.integer(args) else seq_along(PARTIES)
  for (k in choix) { cat(sprintf("--- partie %d\n", k)); PARTIES[[k]]() }
}
