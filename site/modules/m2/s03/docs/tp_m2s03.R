# Module 2, séance 2.3 — Rétropropagation dans le temps.
# TP en R (R de base seul).
#
#     Rscript tp_m2s03.R        exécute les six parties
#     Rscript tp_m2s03.R 5      exécute seulement la partie 5
#
# Données SIMULÉES (générateur de Park et Miller, comme aux modules 0 et 1) :
# - parties 4 et 5 : la tâche de mémoire, produite ici même (graines 2301 et 2302) ;
# - partie 6 : serie_ar1_bruitee_simulee.csv, la série de la séance 2.2.
# Aucune valeur ne décrit une économie réelle.

M <- 2147483647

# Un nombre écrit avec k décimales (même affichage qu'en Python).
f <- function(v, k = 4) sprintf(paste0("%.", k, "f"), v)

# Affiche "nom : v1 v2 ..." avec k décimales.
montrer <- function(nom, v, k = 4) {
  v <- as.numeric(v)
  v[abs(v) < 0.5 * 10^-k] <- 0            # évite l'affichage -0.0000
  cat(nom, ":", paste(f(v, k), collapse = " "), "\n", sep = " ")
}

# Générateur de Park et Miller : s <- 16807 s mod (2^31 - 1) ; dix valeurs jetées.
park_miller <- function(graine) {
  s <- graine
  uniformes <- function(n) {
    u <- numeric(n)
    for (i in seq_len(n)) { s <<- (16807 * s) %% M; u[i] <- s / M }
    u
  }
  uniformes(10)
  list(uniformes = uniformes,
       normales = function(n) sapply(seq_len(n), function(i) sum(uniformes(12)) - 6))
}

# Exemple scalaire : h_t = tanh(w h_(t-1) + u x_t), h_0 = 0, sortie v h_T, perte (sortie - cible)^2.
# Renvoie la perte et les états (h_0, ..., h_T).
perte_scalaire <- function(w, u = 1, v = 1, x = c(1, 0, 0), cible = 1) {
  h <- 0
  for (xt in x) h <- c(h, tanh(w * h[length(h)] + u * xt))
  list(perte = (v * h[length(h)] - cible)^2, h = h)
}

# Rétropropagation dans le temps de l'exemple scalaire.
# Renvoie (dl/dw, dl/du, dl/dv) et le tableau des dates : t, g_t, delta_t, delta_t h_(t-1).
arriere_scalaire <- function(w, u = 1, v = 1, x = c(1, 0, 0), cible = 1) {
  h <- perte_scalaire(w, u, v, x, cible)$h   # h[t + 1] : h_t
  T <- length(x)
  g <- 2 * (v * h[T + 1] - cible) * v                # g_T = dl/dh_T
  dw <- 0; du <- 0
  lignes <- NULL
  for (t in T:1) {
    delta <- g * (1 - h[t + 1]^2)                    # traverser la tangente
    dw <- dw + delta * h[t]
    du <- du + delta * x[t]
    lignes <- rbind(lignes, c(t, g, delta, delta * h[t]))
    g <- delta * w                                   # traverser le poids récurrent
  }
  list(grad = c(dw, du, 2 * (v * h[T + 1] - cible) * h[T + 1]), lignes = lignes)
}

# N séquences de longueur L, deux entrées par date : le signal (+1 ou -1) à la date 1 puis 0,
# et un bruit N(0 ; 1) à chaque date. Cible : le signal.
donnees_memoire <- function(L, N, graine) {
  g <- park_miller(graine)
  s <- ifelse(g$uniformes(N) < 0.5, 1, -1)
  list(signal = s, bruit = matrix(g$normales(N * L), N, L, byrow = TRUE))
}

# Entrées de la date t pour toutes les séquences (matrice N x 2).
entree <- function(d, t) cbind(if (t == 1) d$signal else 0 * d$signal, d$bruit[, t])

# Poids uniformes sur [-0,5 ; 0,5] (Park-Miller), dans l'ordre W, U, v ; biais nuls.
poids_depart <- function(H = 4, d = 2, graine = 31) {
  g <- park_miller(graine)
  list(W = matrix(g$uniformes(H * H) - 0.5, H, H, byrow = TRUE),
       U = matrix(g$uniformes(H * d) - 0.5, H, d, byrow = TRUE),
       b = rep(0, H), v = g$uniformes(H) - 0.5, c = 0)
}

# Passage avant pour N séquences à la fois ; renvoie les états (h_0, ..., h_L) et la sortie finale.
avant <- function(P, d) {
  N <- length(d$signal); L <- ncol(d$bruit)
  Hs <- list(matrix(0, N, length(P$b)))
  for (t in 1:L)
    Hs[[t + 1]] <- tanh(Hs[[t]] %*% t(P$W) + entree(d, t) %*% t(P$U) + matrix(P$b, N, length(P$b), byrow = TRUE))
  list(Hs = Hs, sortie = as.vector(Hs[[L + 1]] %*% P$v) + P$c)
}

# Rétropropagation dans le temps de la perte quadratique moyenne.
# Renvoie le gradient, la perte et la norme de dL/dh_t pour t = L, ..., 1.
gradient <- function(P, d) {
  L <- ncol(d$bruit)
  f_ <- avant(P, d)
  dd <- 2 * (f_$sortie - d$signal) / length(d$signal)
  G <- list(W = 0 * P$W, U = 0 * P$U, b = 0 * P$b, v = as.vector(t(f_$Hs[[L + 1]]) %*% dd), c = sum(dd))
  dH <- outer(dd, P$v)
  normes <- numeric(0)
  for (t in L:1) {
    normes <- c(normes, sqrt(sum(dH^2)))
    dA <- dH * (1 - f_$Hs[[t + 1]]^2)
    G$W <- G$W + t(dA) %*% f_$Hs[[t]]
    G$U <- G$U + t(dA) %*% entree(d, t)
    G$b <- G$b + colSums(dA)
    dH <- dA %*% P$W
  }
  list(G = G, perte = mean((f_$sortie - d$signal)^2), normes = normes)
}

# Descente de gradient sur 200 séquences ; écrêtage de la norme si ecretage > 0.
# Renvoie la perte finale et la précision au test.
entrainer <- function(L, graine = 31, ecretage = 0, pas = 0.1, etapes = 2000) {
  d <- donnees_memoire(L, 200, 2301)
  dt <- donnees_memoire(L, 200, 2302)
  P <- poids_depart(graine = graine)
  for (k in 1:etapes) {
    r <- gradient(P, d); G <- r$G
    norme <- sqrt(sum(sapply(G, function(a) sum(a^2))))
    if (ecretage > 0 && norme > ecretage) G <- lapply(G, function(a) a * ecretage / norme)
    for (nm in names(P)) P[[nm]] <- P[[nm]] - pas * G[[nm]]
  }
  c(perte = r$perte, precision = mean(sign(avant(P, dt)$sortie) == dt$signal))
}

lire <- function(fichier = "serie_ar1_bruitee_simulee.csv") read.csv(fichier)$y

# RNN tanh appris par rétropropagation dans le temps sur la série (cibles des dates 2 à 200) ;
# affiche les RMSE d'estimation, de validation et de test tous les `tous` pas.
rnn_serie <- function(y, H = 4, pas = 0.05, etapes = 3000, tous = 250, echelle = 3) {
  g <- park_miller(31)
  P <- list(W = matrix(g$uniformes(H * H) - 0.5, H, H, byrow = TRUE), U = g$uniformes(H) - 0.5,
            b = rep(0, H), v = g$uniformes(H) - 0.5, c = 0)
  x <- y[1:299] / echelle; cible <- y[2:300] / echelle; tt <- 2:300
  m <- as.numeric(tt <= 200)
  etats <- function(P) {                             # hs[i + 1, ] : état après i dates
    hs <- matrix(0, 300, H)
    for (i in 1:299) hs[i + 1, ] <- tanh(as.vector(P$W %*% hs[i, ]) + P$U * x[i] + P$b)
    hs
  }
  for (k in 1:etapes) {
    hs <- etats(P)
    prev <- as.vector(hs[-1, ] %*% P$v) + P$c        # prev[i] prévoit y_(i+1)
    dp <- 2 * (prev - cible) * m / sum(m)
    G <- list(W = matrix(0, H, H), U = rep(0, H), b = rep(0, H), v = as.vector(t(hs[-1, ]) %*% dp), c = sum(dp))
    dh <- rep(0, H)
    for (i in 299:1) {
      dh <- dh + dp[i] * P$v
      da <- dh * (1 - hs[i + 1, ]^2)
      G$W <- G$W + outer(da, hs[i, ])
      G$U <- G$U + da * x[i]
      G$b <- G$b + da
      dh <- as.vector(t(P$W) %*% da)
    }
    for (nm in names(P)) P[[nm]] <- P[[nm]] - pas * G[[nm]]
    if (k %% tous == 0) {
      pr <- echelle * (as.vector(etats(P)[-1, ] %*% P$v) + P$c)
      r <- function(sel) sqrt(mean((y[2:300][sel] - pr[sel])^2))
      montrer(paste0("pas ", k, " : RMSE estimation, validation, test"), c(r(tt <= 200), r(tt > 200 & tt <= 250), r(tt > 250)))
    }
  }
}

partie1 <- function() {
  s <- perte_scalaire(0.5)
  montrer("états h_1, h_2, h_3", s$h[-1])
  montrer("perte", s$perte)
}

partie2 <- function() {
  a <- arriere_scalaire(0.5)
  for (i in 1:nrow(a$lignes))
    montrer(paste0("date ", a$lignes[i, 1], " : g_t, delta_t, delta_t h_(t-1)"), a$lignes[i, 2:4])
  montrer("rétropropagation : dl/dw, dl/du, dl/dv", a$grad, 6)
  e <- 1e-5
  df <- c((perte_scalaire(0.5 + e)$perte - perte_scalaire(0.5 - e)$perte) / (2 * e),
          (perte_scalaire(0.5, 1 + e)$perte - perte_scalaire(0.5, 1 - e)$perte) / (2 * e),
          (perte_scalaire(0.5, 1, 1 + e)$perte - perte_scalaire(0.5, 1, 1 - e)$perte) / (2 * e))
  montrer("différences finies : dl/dw, dl/du, dl/dv", df, 6)
  cat("écart maximal inférieur à 1e-8 :", if (max(abs(a$grad - df)) < 1e-8) "oui" else "non", "\n")
}

partie3 <- function() {
  h <- perte_scalaire(0.5)$h
  facteurs <- 0.5 * (1 - h[c(4, 3)]^2)
  a <- arriere_scalaire(0.5)
  montrer("facteurs w(1 - h_t^2), t = 3 puis 2", facteurs)
  montrer("g_3 x produit des facteurs, g_1", c(a$lignes[1, 2] * prod(facteurs), a$lignes[3, 2]))
  montrer("a^20 pour a = 0,5 ; 0,9 ; 0,99", c(0.5, 0.9, 0.99)^20, 7)
  montrer("1,5^20", 1.5^20, 1)
  W <- matrix(c(0.5, -0.3, 0.2, 0.4), 2, 2, byrow = TRUE)
  montrer("valeurs singulières de W", svd(W)$d)
  W20 <- diag(2); for (k in 1:20) W20 <- W20 %*% W
  cat("norme de W^20 :", sprintf("%.3e", max(svd(W20)$d)), "\n")
}

partie4 <- function() {
  d <- donnees_memoire(5, 200, 2301)
  montrer("première séquence, signal puis bruit (5 dates)", c(entree(d, 1)[1, 1], 0, 0, 0, 0, d$bruit[1, ]))
  P <- poids_depart()
  for (L in c(2, 5, 10, 20, 40)) {
    r <- gradient(P, donnees_memoire(L, 200, 2301))
    cat("L = ", L, " : perte de départ ", f(r$perte), ", rapport |dL/dh_1| / |dL/dh_L| = ",
        sprintf("%.3e", r$normes[L] / r$normes[1]), "\n", sep = "")
  }
}

partie5 <- function() {
  for (cas in list(c(10, 0), c(10, 1), c(30, 1))) {
    r <- entrainer(cas[1], 31, cas[2])
    cat("L = ", cas[1], ", écrêtage ", f(cas[2], 1), " : perte finale ", f(r["perte"]),
        ", précision au test ", f(r["precision"], 3), "\n", sep = "")
  }
}

partie6 <- function() {
  rnn_serie(lire())
}

PARTIES <- list(partie1, partie2, partie3, partie4, partie5, partie6)
choix <- as.integer(commandArgs(trailingOnly = TRUE))
if (length(choix) == 0) choix <- seq_along(PARTIES)
for (k in choix) { cat("--- partie ", k, "\n", sep = ""); PARTIES[[k]]() }
