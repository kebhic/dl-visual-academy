# Module 2, séance 2.4 — LSTM et GRU.
# TP en R (R de base seul) : le LSTM et le GRU sont écrits à la main,
# avec la même disposition des poids que PyTorch ; sorties identiques au programme Python.
#
#     Rscript tp_m2s04.R        exécute les six parties
#     Rscript tp_m2s04.R 3      exécute seulement la partie 3
#
# Données SIMULÉES : la tâche de mémoire de la séance 2.3 (générateur de Park et Miller,
# graines 2301 et 2302), produite par le programme lui-même. Aucune valeur ne décrit une économie réelle.
#
# Disposition des poids. LSTM : portes dans l'ordre i, f, g, o ; GRU : r, z, n.
# Comme dans PyTorch, deux vecteurs de biais (b_ih et b_hh), qui s'additionnent.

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

# Tâche de mémoire de la séance 2.3 : signal (+1 ou -1) à la date 1, bruit N(0 ; 1) à chaque date.
donnees_memoire <- function(L, N, graine) {
  g <- park_miller(graine)
  s <- ifelse(g$uniformes(N) < 0.5, 1, -1)
  list(signal = s, bruit = matrix(g$normales(N * L), N, L, byrow = TRUE))
}

# Entrées de la date t pour toutes les séquences (matrice N x 2).
entree <- function(d, t) cbind(if (t == 1) d$signal else 0 * d$signal, d$bruit[, t])

sig <- function(a) 1 / (1 + exp(-a))

# Un pas de LSTM scalaire, porte par porte ; u, w, b : listes indexées par i, f, g, o.
pas_lstm <- function(x, h, c, u, w, b) {
  a <- sapply(c("i", "f", "g", "o"), function(k) u[[k]] * x + w[[k]] * h + b[[k]])
  i <- sig(a["i"]); fo <- sig(a["f"]); g <- tanh(a["g"]); o <- sig(a["o"])
  c2 <- fo * c + i * g                # garder une part de l'ancienne cellule, ajouter du nouveau
  list(h = unname(o * tanh(c2)), c = unname(c2), portes = unname(c(i, fo, g, o)))
}

# Un pas de GRU scalaire (convention PyTorch) ; u, w, b indexés par r, z, n.
pas_gru <- function(x, h, u, w, b) {
  r <- sig(u$r * x + w$r * h + b$r)
  z <- sig(u$z * x + w$z * h + b$z)
  n <- tanh(u$n * x + b$n + r * (w$n * h))
  list(h = (1 - z) * n + z * h, r = r, z = z, n = n)
}

# Poids du réseau (H = 4) : mêmes tirages que le programme Python, dans l'ordre W_hh, W_ih, v.
poids_depart <- function(H = 4, d = 2, graine = 31, bf = 0) {
  g <- park_miller(graine)
  P <- list(Whh = matrix(g$uniformes(4 * H * H) - 0.5, 4 * H, H, byrow = TRUE),
            Wih = matrix(g$uniformes(4 * H * d) - 0.5, 4 * H, d, byrow = TRUE),
            bih = rep(0, 4 * H), bhh = rep(0, 4 * H))
  P$bih[(H + 1):(2 * H)] <- bf        # biais de départ de la porte d'oubli
  P$v <- g$uniformes(H) - 0.5; P$c <- 0
  P
}

# Passage avant du LSTM sur N séquences ; garde tout ce dont le passage arrière aura besoin.
avant <- function(P, d) {
  N <- length(d$signal); L <- ncol(d$bruit); H <- ncol(P$Whh)
  h <- matrix(0, N, H); c <- matrix(0, N, H); mem <- list()
  B <- matrix(P$bih + P$bhh, N, 4 * H, byrow = TRUE)
  for (t in 1:L) {
    x <- entree(d, t)
    a <- x %*% t(P$Wih) + h %*% t(P$Whh) + B
    i <- sig(a[, 1:H, drop = FALSE]); fo <- sig(a[, (H + 1):(2 * H), drop = FALSE])
    g <- tanh(a[, (2 * H + 1):(3 * H), drop = FALSE]); o <- sig(a[, (3 * H + 1):(4 * H), drop = FALSE])
    c2 <- fo * c + i * g
    mem[[t]] <- list(x = x, h = h, c = c, i = i, f = fo, g = g, o = o, c2 = c2)
    h <- o * tanh(c2); c <- c2
  }
  list(mem = mem, h = h, c = c, sortie = as.vector(h %*% P$v) + P$c)
}

# Rétropropagation dans le temps, écrite à la main ; renvoie aussi |dL/dc_t| pour t = L, ..., 1.
arriere_main <- function(P, d) {
  A <- avant(P, d); N <- length(d$signal); H <- ncol(P$Whh)
  dd <- 2 * (A$sortie - d$signal) / N
  G <- lapply(P, function(p) 0 * p)
  G$v <- as.vector(t(A$h) %*% dd); G$c <- sum(dd)
  dh <- outer(dd, P$v); dc <- matrix(0, N, H); nc <- numeric(0)
  for (m in rev(A$mem)) {
    tc <- tanh(m$c2)
    dc <- dc + dh * m$o * (1 - tc^2)                        # la cellule reçoit aussi le gradient de h
    nc <- c(nc, sqrt(sum(dc^2)))
    da <- cbind(dc * m$g * m$i * (1 - m$i), dc * m$c * m$f * (1 - m$f), dc * m$i * (1 - m$g^2), dh * tc * m$o * (1 - m$o))
    G$Wih <- G$Wih + t(da) %*% m$x
    G$Whh <- G$Whh + t(da) %*% m$h
    G$bih <- G$bih + colSums(da)
    G$bhh <- G$bhh + colSums(da)
    dh <- da %*% P$Whh; dc <- dc * m$f                      # le chemin de la cellule : multiplié par f
  }
  list(G = G, perte = mean((A$sortie - d$signal)^2), nc = nc)
}

# Descente de gradient avec écrêtage de la norme ; affiche perte et précision au test tous les `tous` pas.
entrainer <- function(L, bf, graine = 31, pas = 0.1, etapes = 200, ecretage = 1, tous = 100) {
  d <- donnees_memoire(L, 200, 2301); dt <- donnees_memoire(L, 200, 2302)
  P <- poids_depart(graine = graine, bf = bf)
  for (k in 1:etapes) {
    r <- arriere_main(P, d); G <- r$G
    norme <- sqrt(sum(sapply(G, function(a) sum(a^2))))
    if (norme > ecretage) G <- lapply(G, function(a) a * ecretage / norme)
    for (nm in names(P)) P[[nm]] <- P[[nm]] - pas * G[[nm]]
    if (k %% tous == 0) {
      precision <- mean(sign(avant(P, dt)$sortie) == dt$signal)
      cat("b_f = ", f(bf, 0), ", pas ", k, " : perte ", f(r$perte), ", précision au test ", f(precision, 3), "\n", sep = "")
    }
  }
}

partie1 <- function() {
  u <- list(i = 1, f = 1, g = 1, o = 1); w <- list(i = 0, f = 0, g = 0, o = 0); b <- list(i = -1, f = 1, g = 0, o = 0)
  p <- pas_lstm(1, 0, 0.5, u, w, b); q <- p$portes
  montrer("portes f, i, o et candidat g", q[c(2, 1, 4, 3)])
  montrer("garder f c_0, ajouter i g", c(q[2] * 0.5, q[1] * q[3]))
  montrer("c_1, tanh(c_1), h_1", c(p$c, tanh(p$c), p$h))
  for (bf in c(-3, 5)) { b2 <- b; b2$f <- bf; montrer(paste0("c_1 si b_f = ", f(bf, 0)), pas_lstm(1, 0, 0.5, u, w, b2)$c) }
  # la cellule complète : la même fonction que pour le réseau, avec H = 1
  P <- list(Whh = matrix(0, 4, 1), Wih = matrix(1, 4, 1), bih = c(-1, 1, 0, 0), bhh = rep(0, 4))
  a <- 1 * t(P$Wih) + 0 * t(P$Whh) + P$bih + P$bhh
  c1 <- sig(a[2]) * 0.5 + sig(a[1]) * tanh(a[3])
  montrer("cellule complète : h_1, c_1", c(sig(a[4]) * tanh(c1), c1))
}

partie2 <- function() {
  u <- list(r = 1, z = 1, n = 1); w <- list(r = 0, z = 0, n = 1); b <- list(r = 0, z = -1, n = 0)
  p <- pas_gru(1, 0.5, u, w, b)
  montrer("portes r, z et candidat n", c(p$r, p$z, p$n))
  montrer("h_1 = (1 - z) n + z h_0", p$h)
  # la cellule complète, sous forme de matrices (biais b_ih et b_hh)
  Wih <- matrix(1, 3, 1); Whh <- matrix(c(0, 0, 1), 3, 1); bih <- c(0, -1, 0); bhh <- rep(0, 3)
  ax <- Wih %*% 1 + bih; ah <- Whh %*% 0.5 + bhh
  r <- sig(ax[1] + ah[1]); z <- sig(ax[2] + ah[2]); n <- tanh(ax[3] + r * ah[3])
  montrer("cellule complète : h_1", (1 - z) * n + z * 0.5)
  for (Hd in list(c(4, 2), c(64, 1))) {
    H <- Hd[1]; d <- Hd[2]
    n <- sapply(c(1, 3, 4), function(k) k * (H * H + H * d + 2 * H))
    cat("paramètres RNN, GRU, LSTM (H = ", H, ", d = ", d, ", deux biais) : ", paste(n, collapse = " "), "\n", sep = "")
  }
}

partie3 <- function() {
  P <- poids_depart(bf = 3); d <- donnees_memoire(5, 200, 2301)
  A <- avant(P, d)
  montrer("séquence 1 : h_5", A$h[1, ])
  montrer("séquence 1 : c_5", A$c[1, ])
  montrer("sorties des séquences 1 à 3", A$sortie[1:3])
  montrer("signaux des séquences 1 à 3", d$signal[1:3])
}

partie4 <- function() {
  P <- poids_depart(bf = 3); d <- donnees_memoire(5, 200, 2301)
  r <- arriere_main(P, d)
  montrer("perte", r$perte)
  montrer("dL/dv", r$G$v, 6)
  montrer("dL/db_f (biais de la porte d'oubli)", r$G$bih[5:8], 6)
  # contrôle indépendant : différences finies centrées sur chacun des paramètres
  e <- 1e-6; ecart <- 0
  for (nm in names(P)) for (j in seq_along(P[[nm]])) {
    Pp <- P; Pm <- P; Pp[[nm]][j] <- Pp[[nm]][j] + e; Pm[[nm]][j] <- Pm[[nm]][j] - e
    df <- (mean((avant(Pp, d)$sortie - d$signal)^2) - mean((avant(Pm, d)$sortie - d$signal)^2)) / (2 * e)
    ecart <- max(ecart, abs(df - r$G[[nm]][j]))
  }
  cat("contrôle indépendant : écart maximal inférieur à 1e-6 :", if (ecart < 1e-6) "oui" else "non", "\n")
}

partie5 <- function() {
  for (bf in c(0, 3)) for (L in c(10, 40)) {
    nc <- arriere_main(poids_depart(bf = bf), donnees_memoire(L, 200, 2301))$nc
    cat("b_f = ", f(bf, 0), ", L = ", L, " : |dL/dc_1| / |dL/dc_L| = ", sprintf("%.3e", nc[L] / nc[1]), "\n", sep = "")
  }
  cat("produit de 39 portes d'oubli : sigma(0)^39 = ", sprintf("%.3e", sig(0)^39), ", sigma(3)^39 = ", sprintf("%.3e", sig(3)^39), "\n", sep = "")
}

partie6 <- function() {
  for (bf in c(0, 3)) entrainer(60, bf)
}

PARTIES <- list(partie1, partie2, partie3, partie4, partie5, partie6)
choix <- as.integer(commandArgs(trailingOnly = TRUE))
if (length(choix) == 0) choix <- seq_along(PARTIES)
for (k in choix) { cat("--- partie ", k, "\n", sep = ""); PARTIES[[k]]() }
