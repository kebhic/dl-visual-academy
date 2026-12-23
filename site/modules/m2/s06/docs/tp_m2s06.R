# Module 2, séance 2.6 — Auto-attention et Transformer.
# TP en R (R de base seul) : le bloc Transformer, sa rétropropagation et Adam sont écrits à la main ;
# sorties identiques au programme Python (PyTorch).
#
#     Rscript tp_m2s06.R        exécute les six parties (la partie 6 prend environ une minute)
#     Rscript tp_m2s06.R 6      exécute seulement la partie 6
#
# Données SIMULÉES : la série "saison12" de la séance 2.5 (tendance + profil mensuel fixe + bruit),
# produite par le programme lui-même (générateur de Park et Miller, graine 2501). Aucune valeur ne décrit
# une économie réelle.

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

# Softmax de chaque ligne ; un score -Inf (date masquée) reçoit un poids nul.
softmax_lignes <- function(S) { E <- exp(S - apply(S, 1, max)); E / rowSums(E) }

# Auto-attention avec W_Q = W_K = W_V = I : chaque date est requête, clé et valeur.
auto_attention <- function(X, masque = FALSE) {
  S <- X %*% t(X) / sqrt(ncol(X))
  if (masque) S[upper.tri(S)] <- -Inf
  A <- softmax_lignes(S)
  list(S = S, A = A, Y = A %*% X)
}

# Encodage sinusoïdal : PE(t, 2i) = sin(t / 10000^(2i/d)), PE(t, 2i+1) = cos(t / 10000^(2i/d)), t = 0, 1, ...
encodage_position <- function(L, d) {
  PE <- matrix(0, L, d)
  for (i in 0:(d / 2 - 1)) {
    PE[, 2 * i + 1] <- sin((0:(L - 1)) / 10000^(2 * i / d))
    PE[, 2 * i + 2] <- cos((0:(L - 1)) / 10000^(2 * i / d))
  }
  PE
}

# Série "saison12" centrée-réduite (moyenne et écart-type des mois 1 à 200), fenêtres de L mois
# dont on retire la moyenne ; cible : le mois suivant, moins la même moyenne.
fenetres <- function(L = 24) {
  g <- park_miller(2501)
  profil <- g$normales(12); profil <- 1.5 * (profil - mean(profil))
  bruit <- g$normales(300); t <- 1:300
  y <- 10 + 0.02 * t + profil[(t - 1) %% 12 + 1] + 0.6 * bruit
  mu <- mean(y[1:200]); sd <- sqrt(mean((y[1:200] - mu)^2))   # écart-type sans correction, comme NumPy
  z <- (y - mu) / sd
  W <- t(sapply((L + 1):300, function(i) z[(i - L):(i - 1)])); mw <- rowMeans(W)
  list(X = W - mw, Y = z[(L + 1):300] - mw, t = (L + 1):300, sd = sd)
}

NOMS <- c("we", "be", "Wq", "Wk", "Wv", "Wo", "W1", "c1", "W2", "c2", "ws", "bs")

# Uniformes sur [-1/racine(n_entrée) ; 1/racine(n_entrée)], tirés dans l'ordre de NOMS (comme en Python).
poids_depart <- function(d = 8, dff = 16, graine = 2601) {
  g <- park_miller(graine)
  U <- function(n, fan) (2 * g$uniformes(n) - 1) / sqrt(fan)
  P <- list(we = U(d, 1), be = U(d, 1))
  for (k in c("Wq", "Wk", "Wv", "Wo")) P[[k]] <- matrix(U(d * d, d), d, d, byrow = TRUE)
  P$W1 <- matrix(U(d * dff, d), d, dff, byrow = TRUE); P$c1 <- U(dff, d)
  P$W2 <- matrix(U(dff * d, dff), dff, d, byrow = TRUE); P$c2 <- U(d, dff)
  P$ws <- U(d, d); P$bs <- U(1, d)
  P
}

# Normalisation de chaque ligne (jeton) : moyenne 0, variance 1 ; garde l'écart-type pour la dérivée.
ln <- function(x) { m <- rowMeans(x); s <- sqrt(rowMeans((x - m)^2) + 1e-5); list(y = (x - m) / s, s = s) }
ln_arriere <- function(dy, y, s) (dy - rowMeans(dy) - y * rowMeans(dy * y)) / s

# Un bloc Transformer pour une fenêtre x (L valeurs) : renvoie la prévision et tout le passage avant.
bloc <- function(P, x, PE) {
  L <- nrow(PE); d <- ncol(PE)
  e <- outer(x, P$we) + matrix(P$be, L, d, byrow = TRUE) + PE     # jetons : valeur plongée + position
  a <- ln(e)
  Q <- a$y %*% P$Wq; K <- a$y %*% P$Wk; V <- a$y %*% P$Wv
  S <- Q %*% t(K) / sqrt(d); S[upper.tri(S)] <- -Inf               # masque causal
  A <- softmax_lignes(S); U <- A %*% V
  h <- e + U %*% P$Wo                                              # résidu 1
  b <- ln(h)
  z <- b$y %*% P$W1 + matrix(P$c1, L, length(P$c1), byrow = TRUE); r <- pmax(z, 0)
  g <- h + r %*% P$W2 + matrix(P$c2, L, d, byrow = TRUE)           # résidu 2
  list(s = sum(g[L, ] * P$ws) + P$bs, x = x, e = e, a = a, Q = Q, K = K, V = V, A = A, U = U, h = h, b = b, z = z, r = r, g = g)
}

# Rétropropagation du bloc pour une fenêtre, à partir de ds = dL/d(prévision) ; ajoute au gradient G.
bloc_arriere <- function(P, m, ds, G) {
  L <- nrow(m$e); d <- ncol(m$e)
  G$ws <- G$ws + ds * m$g[L, ]; G$bs <- G$bs + ds
  dg <- matrix(0, L, d); dg[L, ] <- ds * P$ws
  G$c2 <- G$c2 + colSums(dg); G$W2 <- G$W2 + t(m$r) %*% dg
  dz <- (dg %*% t(P$W2)) * (m$z > 0)
  G$c1 <- G$c1 + colSums(dz); G$W1 <- G$W1 + t(m$b$y) %*% dz
  dh <- dg + ln_arriere(dz %*% t(P$W1), m$b$y, m$b$s)              # le résidu ajoute dg tel quel
  G$Wo <- G$Wo + t(m$U) %*% dh
  dU <- dh %*% t(P$Wo)
  dA <- dU %*% t(m$V); dV <- t(m$A) %*% dU
  dS <- m$A * (dA - rowSums(dA * m$A)) / sqrt(d)                    # jacobienne du softmax, ligne par ligne
  dQ <- dS %*% m$K; dK <- t(dS) %*% m$Q
  G$Wq <- G$Wq + t(m$a$y) %*% dQ; G$Wk <- G$Wk + t(m$a$y) %*% dK; G$Wv <- G$Wv + t(m$a$y) %*% dV
  da <- dQ %*% t(P$Wq) + dK %*% t(P$Wk) + dV %*% t(P$Wv)
  de <- dh + ln_arriere(da, m$a$y, m$a$s)
  G$we <- G$we + colSums(m$x * de); G$be <- G$be + colSums(de)
  G
}

# Perte quadratique moyenne sur les fenêtres retenues (masque) et son gradient, écrit à la main.
gradient <- function(P, X, Y, PE, masque) {
  G <- lapply(P, function(p) 0 * p); perte <- 0
  for (n in which(masque)) {
    m <- bloc(P, X[n, ], PE)
    ds <- 2 * (m$s - Y[n]) / sum(masque); perte <- perte + (m$s - Y[n])^2 / sum(masque)
    G <- bloc_arriere(P, m, ds, G)
  }
  list(G = G, perte = perte)
}

partie1 <- function() {
  X <- rbind(c(1, 0), c(0, 1), c(1, 1)); R <- auto_attention(X)
  for (i in 1:3) montrer(paste0("scores, ligne ", i), R$S[i, ])
  for (i in 1:3) montrer(paste0("poids, ligne ", i), R$A[i, ])
  for (i in 1:3) montrer(paste0("sortie, date ", i), R$Y[i, ])
  # "bibliothèque" : la date 3 seule, comme une attention à une requête (séance 2.5)
  a <- exp(X %*% X[3, ] / sqrt(2)); montrer("bibliothèque : sortie, date 3", t(a / sum(a)) %*% X)
}

partie2 <- function() {
  X <- rbind(c(1, 0), c(0, 1), c(1, 1)); P <- rbind(c(0, 1, 0), c(1, 0, 0), c(0, 0, 1))
  Y <- auto_attention(X)$Y; Y2 <- auto_attention(P %*% X)$Y
  montrer("dates 1 et 2 échangées : sortie, date 1", Y2[1, ])
  cat("Y(PX) = P Y(X) à 1e-12 près :", if (max(abs(Y2 - P %*% Y)) < 1e-12) "oui" else "non", "\n")
  PE <- encodage_position(3, 2)
  for (i in 1:3) montrer(paste0("encodage de position, date ", i), PE[i, ])
  Yp <- auto_attention(X + PE)$Y; Yp2 <- auto_attention(P %*% X + PE)$Y
  montrer("avec position : sortie, date 1", Yp[1, ])
  montrer("avec position, dates échangées : sortie, date 1", Yp2[1, ])
  montrer("écart maximal entre Y(PX + PE) et P Y(X + PE)", max(abs(Yp2 - P %*% Yp)))
}

partie3 <- function() {
  X <- rbind(c(1, 0), c(0, 1), c(1, 1)); R <- auto_attention(X, masque = TRUE)
  for (i in 1:3) montrer(paste0("poids masqués, ligne ", i), R$A[i, ])
  montrer("sortie masquée, date 2", R$Y[2, ])
  # "bibliothèque" : la date 2 ne voit que les dates 1 et 2
  a <- exp(X[1:2, ] %*% X[2, ] / sqrt(2)); montrer("bibliothèque (is_causal=True) : sortie, date 2", t(a / sum(a)) %*% X[1:2, ])
}

partie4 <- function() {
  montrer("jeton normalisé", ln(matrix(c(1, 2, 3, 6), 1))$y)
  P <- poids_depart()
  n <- c(length(P$we) + length(P$be), sum(sapply(P[c("Wq", "Wk", "Wv", "Wo")], length)),
         sum(sapply(P[c("W1", "c1", "W2", "c2")], length)), length(P$ws) + length(P$bs))
  cat("paramètres : entrée, attention, MLP, sortie, total :", n, sum(n), "\n")
  D <- fenetres(); PE <- encodage_position(24, 8)
  montrer("au départ : prévisions des fenêtres 1 à 3", sapply(1:3, function(n) bloc(P, D$X[n, ], PE)$s))
  montrer("au départ : poids du dernier jeton, retards 1 à 4", bloc(P, D$X[1, ], PE)$A[24, 24:21])
}

partie5 <- function() {
  P <- poids_depart(); D <- fenetres(); PE <- encodage_position(24, 8); est <- D$t <= 200
  R <- gradient(P, D$X, D$Y, PE, est)
  montrer("perte au départ", R$perte, 6)
  # W_q[1,1], W_o[2,3], c_1[4], w_s[8], b_e[1], repérés par leur rang dans le vecteur des coefficients (colonne par colonne)
  cibles <- list(c("Wq", 1), c("Wo", 2 + 2 * 8), c("c1", 4), c("ws", 8), c("be", 1))
  montrer("gradient de W_q[1,1], W_o[2,3], c_1[4], w_s[8], b_e[1]", sapply(cibles, function(c) R$G[[c[1]]][as.integer(c[2])]), 6)
  perte <- function(P) mean((sapply(which(est), function(n) bloc(P, D$X[n, ], PE)$s) - D$Y[est])^2)
  e <- 1e-6; ecart <- 0
  for (c in cibles) {                               # contrôle indépendant : différences finies centrées
    k <- c[1]; i <- as.integer(c[2])
    Pp <- P; Pm <- P; Pp[[k]][i] <- Pp[[k]][i] + e; Pm[[k]][i] <- Pm[[k]][i] - e
    ecart <- max(ecart, abs((perte(Pp) - perte(Pm)) / (2 * e) - R$G[[k]][i]))
  }
  cat("contrôle indépendant : écart maximal inférieur à 1e-6 :", if (ecart < 1e-6) "oui" else "non", "\n")
}

partie6 <- function() {
  P <- poids_depart(); D <- fenetres(); PE <- encodage_position(24, 8)
  est <- D$t <= 200; val <- D$t > 200 & D$t <= 250; te <- D$t > 250
  m1 <- lapply(P, function(p) 0 * p); m2 <- m1; meilleur <- list(val = Inf)
  for (k in 1:500) {                                # Adam (Kingma et Ba, 2015), pas 0,01
    G <- gradient(P, D$X, D$Y, PE, est)$G
    for (nm in NOMS) {
      m1[[nm]] <- 0.9 * m1[[nm]] + 0.1 * G[[nm]]; m2[[nm]] <- 0.999 * m2[[nm]] + 0.001 * G[[nm]]^2
      P[[nm]] <- P[[nm]] - 0.01 / (1 - 0.9^k) * m1[[nm]] / (sqrt(m2[[nm]]) / sqrt(1 - 0.999^k) + 1e-8)
    }
    if (k %% 25 == 0) {
      B <- lapply(seq_along(D$Y), function(n) bloc(P, D$X[n, ], PE)); s <- sapply(B, function(b) b$s)
      r <- sapply(list(est, val, te), function(q) sqrt(mean((s - D$Y)[q]^2)) * D$sd)
      if (k %% 100 == 0) montrer(paste0("pas ", k, " : RMSE estimation, validation, test"), r)
      if (r[2] < meilleur$val) meilleur <- list(val = r[2], pas = k, test = r[3], a = Reduce(`+`, lapply(B[te], function(b) b$A[24, ])) / sum(te))
    }
  }
  cat("meilleure validation au pas ", meilleur$pas, "\n", sep = "")
  montrer("RMSE validation, test à ce pas", c(meilleur$val, meilleur$test))
  o <- order(-meilleur$a)[1:3]
  cat("dernier jeton, retards les plus regardés :", 25 - o, "\n")
  montrer("leurs poids moyens (fenêtres de test)", meilleur$a[o])
}

PARTIES <- list(partie1, partie2, partie3, partie4, partie5, partie6)
choix <- as.integer(commandArgs(trailingOnly = TRUE))
if (length(choix) == 0) choix <- seq_along(PARTIES)
for (k in choix) { cat("--- partie ", k, "\n", sep = ""); PARTIES[[k]]() }
