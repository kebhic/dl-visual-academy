# Module 2, séance 2.8 — Application : prévoir l'inflation.
# TP en R (R de base seul) : AR, AR saisonnier, LSTM et bloc Transformer écrits à la main (passage avant,
# rétropropagation, Adam, arrêt précoce), origine mobile à 1, 3 et 12 mois, test de Diebold et Mariano ;
# sorties identiques au programme Python (NumPy, SciPy, PyTorch).
#
#     Rscript tp_m2s08.R        exécute les six parties (environ quatre minutes, surtout la partie 6)
#     Rscript tp_m2s08.R 5      exécute seulement la partie 5
#
# Données : si un fichier serie_inflation.csv est présent dans le dossier (deux colonnes : date, variation
# mensuelle de l'indice des prix en %, à partir d'un mois de janvier), le programme l'utilise. Sinon, il produit
# une série SIMULÉE de 288 mois (janvier 2002 à décembre 2025) qui imite une inflation mensuelle : persistance,
# saison, deux chocs. Les nombres du cours et de la vidéo sont ceux de la série simulée ; ils ne décrivent
# aucune économie réelle.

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

PROFIL <- c(0.3, -0.1, 0.0, 0.2, -0.2, -0.3, 0.1, 0.4, 0.2, -0.1, -0.2, -0.3)   # janvier ... décembre

# La série : le fichier serie_inflation.csv s'il existe, sinon la série SIMULÉE
# pi_t = 0,40 + profil(mois) + choc_t + u_t, u_t = 0,5 u_{t-1} + 0,25 e_t ; chocs en 2012 et de 2022 à mi-2023.
charger_serie <- function(fichier = "serie_inflation.csv") {
  if (file.exists(fichier)) return(list(pi = read.csv(fichier)[[2]], origine = paste("fichier", fichier)))
  e <- park_miller(2801)$normales(288); pi <- numeric(288); u <- 0
  for (t in 1:288) {
    an <- 2002 + (t - 1) %/% 12; mois <- (t - 1) %% 12 + 1
    choc <- if (an == 2012) 0.35 else if (an == 2022 || (an == 2023 && mois <= 6)) 0.30 else 0
    u <- 0.5 * u + 0.25 * e[t]
    pi[t] <- 0.40 + PROFIL[mois] + choc + u
  }
  list(pi = pi, origine = "série SIMULÉE (Park et Miller, graine 2801)")
}

# Glissement annuel (%) : 100 * (produit des 12 derniers (1 + pi/100) - 1).
annuelle <- function(pi) sapply(12:length(pi), function(t) 100 * (prod(1 + pi[(t - 11):t] / 100) - 1))

fenetres <- function(v, L) list(X = t(sapply((L + 1):length(v), function(t) v[(t - L):(t - 1)])), Y = v[(L + 1):length(v)])

rmse <- function(e) sqrt(mean(e^2))
mae <- function(e) mean(abs(e))
pop_sd <- function(x) sqrt(mean((x - mean(x))^2))

# AR(p) par MCO (constante + p retards) ; prévision itérée à h pas.
ar_mco <- function(y, p) { F <- fenetres(y, p); qr.solve(cbind(1, matrix(F$X, ncol = p)), F$Y) }
ar_prevoir <- function(b, hist, h) {
  p <- length(b) - 1
  for (i in 1:h) hist <- c(hist, b[1] + sum(b[-1] * rev(tail(hist, p))))
  tail(hist, 1)
}

# AR(p) saisonnier : 12 indicatrices mensuelles (sans constante) + p retards ; y[1] est un mois de janvier.
ars_mco <- function(y, p) {
  t <- (p + 1):length(y)
  X <- diag(12)[(t - 1) %% 12 + 1, ]
  if (p > 0) X <- cbind(X, sapply(1:p, function(k) y[t - k]))
  qr.solve(X, y[t])
}
ars_prevoir <- function(b, hist, h) {
  p <- length(b) - 12
  for (i in 1:h) {
    t <- length(hist) + 1
    hist <- c(hist, b[(t - 1) %% 12 + 1] + (if (p > 0) sum(b[12 + 1:p] * rev(tail(hist, p))) else 0))
  }
  tail(hist, 1)
}

# Petit LSTM (8 cellules), disposition de PyTorch (portes i, f, g, o) ; poids tirés dans l'ordre
# W_ih, W_hh, b_ih, b_hh, v, c, uniformes sur [-1/racine(8) ; 1/racine(8)] ; porte d'oubli ouverte (+1).
sig <- function(a) 1 / (1 + exp(-a))
lstm_depart <- function(graine, H = 8) {
  g <- park_miller(graine); U <- function(n) (2 * g$uniformes(n) - 1) / sqrt(H)
  P <- list(Wih = matrix(U(4 * H), 4 * H, 1), Whh = matrix(U(4 * H * H), 4 * H, H, byrow = TRUE), bih = U(4 * H), bhh = U(4 * H))
  P$bih[(H + 1):(2 * H)] <- P$bih[(H + 1):(2 * H)] + 1
  P$v <- U(H); P$c <- U(1)
  P
}
lstm_avant <- function(P, X) {
  N <- nrow(X); H <- ncol(P$Whh); h <- matrix(0, N, H); c <- matrix(0, N, H); mem <- list()
  B <- matrix(P$bih + P$bhh, N, 4 * H, byrow = TRUE)
  for (t in 1:ncol(X)) {
    x <- X[, t, drop = FALSE]
    a <- x %*% t(P$Wih) + h %*% t(P$Whh) + B
    i <- sig(a[, 1:H, drop = FALSE]); fo <- sig(a[, (H + 1):(2 * H), drop = FALSE])
    g <- tanh(a[, (2 * H + 1):(3 * H), drop = FALSE]); o <- sig(a[, (3 * H + 1):(4 * H), drop = FALSE])
    c2 <- fo * c + i * g
    mem[[t]] <- list(x = x, h = h, c = c, i = i, f = fo, g = g, o = o, c2 = c2)
    h <- o * tanh(c2); c <- c2
  }
  list(mem = mem, h = h, s = as.vector(h %*% P$v) + P$c)
}
# Rétropropagation dans le temps (séance 2.4), pour la perte quadratique moyenne.
lstm_gradient <- function(P, X, y) {
  A <- lstm_avant(P, X); N <- nrow(X); H <- ncol(P$Whh)
  dd <- 2 * (A$s - y) / N
  G <- lapply(P, function(p) 0 * p); G$v <- as.vector(t(A$h) %*% dd); G$c <- sum(dd)
  dh <- outer(dd, P$v); dc <- matrix(0, N, H)
  for (m in rev(A$mem)) {
    tc <- tanh(m$c2); dc <- dc + dh * m$o * (1 - tc^2)
    da <- cbind(dc * m$g * m$i * (1 - m$i), dc * m$c * m$f * (1 - m$f), dc * m$i * (1 - m$g^2), dh * tc * m$o * (1 - m$o))
    G$Wih <- G$Wih + t(da) %*% m$x; G$Whh <- G$Whh + t(da) %*% m$h
    G$bih <- G$bih + colSums(da); G$bhh <- G$bhh + colSums(da)
    dh <- da %*% P$Whh; dc <- dc * m$f
  }
  list(G = G, perte = mean((A$s - y)^2))
}

# Bloc Transformer de la séance 2.6 (d = 8, d_ff = 16, une tête, masque causal, pre-LN), écrit à la main.
NOMS <- c("we", "be", "Wq", "Wk", "Wv", "Wo", "W1", "c1", "W2", "c2", "ws", "bs")
tr_depart <- function(graine, d = 8, dff = 16) {
  g <- park_miller(graine); U <- function(n, fan) (2 * g$uniformes(n) - 1) / sqrt(fan)
  P <- list(we = U(d, 1), be = U(d, 1))
  for (k in c("Wq", "Wk", "Wv", "Wo")) P[[k]] <- matrix(U(d * d, d), d, d, byrow = TRUE)
  P$W1 <- matrix(U(d * dff, d), d, dff, byrow = TRUE); P$c1 <- U(dff, d)
  P$W2 <- matrix(U(dff * d, dff), dff, d, byrow = TRUE); P$c2 <- U(d, dff)
  P$ws <- U(d, d); P$bs <- U(1, d)
  P
}
PE <- local({ PE <- matrix(0, 24, 8); for (i in 0:3) { PE[, 2 * i + 1] <- sin((0:23) / 10000^(2 * i / 8)); PE[, 2 * i + 2] <- cos((0:23) / 10000^(2 * i / 8)) }; PE })
softmax_lignes <- function(S) { E <- exp(S - apply(S, 1, max)); E / rowSums(E) }
ln <- function(x) { m <- rowMeans(x); s <- sqrt(rowMeans((x - m)^2) + 1e-5); list(y = (x - m) / s, s = s) }
ln_arriere <- function(dy, y, s) (dy - rowMeans(dy) - y * rowMeans(dy * y)) / s
bloc <- function(P, x) {
  L <- nrow(PE); d <- ncol(PE)
  e <- outer(x, P$we) + matrix(P$be, L, d, byrow = TRUE) + PE
  a <- ln(e); Q <- a$y %*% P$Wq; K <- a$y %*% P$Wk; V <- a$y %*% P$Wv
  S <- Q %*% t(K) / sqrt(d); S[upper.tri(S)] <- -Inf
  A <- softmax_lignes(S); U <- A %*% V
  h <- e + U %*% P$Wo; b <- ln(h)
  z <- b$y %*% P$W1 + matrix(P$c1, L, length(P$c1), byrow = TRUE); r <- pmax(z, 0)
  g <- h + r %*% P$W2 + matrix(P$c2, L, d, byrow = TRUE)
  list(s = sum(g[L, ] * P$ws) + P$bs, x = x, e = e, a = a, Q = Q, K = K, V = V, A = A, U = U, h = h, b = b, z = z, r = r, g = g)
}
bloc_arriere <- function(P, m, ds, G) {
  L <- nrow(m$e); d <- ncol(m$e)
  G$ws <- G$ws + ds * m$g[L, ]; G$bs <- G$bs + ds
  dg <- matrix(0, L, d); dg[L, ] <- ds * P$ws
  G$c2 <- G$c2 + colSums(dg); G$W2 <- G$W2 + t(m$r) %*% dg
  dz <- (dg %*% t(P$W2)) * (m$z > 0)
  G$c1 <- G$c1 + colSums(dz); G$W1 <- G$W1 + t(m$b$y) %*% dz
  dh <- dg + ln_arriere(dz %*% t(P$W1), m$b$y, m$b$s)
  G$Wo <- G$Wo + t(m$U) %*% dh
  dU <- dh %*% t(P$Wo); dA <- dU %*% t(m$V); dV <- t(m$A) %*% dU
  dS <- m$A * (dA - rowSums(dA * m$A)) / sqrt(d)
  dQ <- dS %*% m$K; dK <- t(dS) %*% m$Q
  G$Wq <- G$Wq + t(m$a$y) %*% dQ; G$Wk <- G$Wk + t(m$a$y) %*% dK; G$Wv <- G$Wv + t(m$a$y) %*% dV
  da <- dQ %*% t(P$Wq) + dK %*% t(P$Wk) + dV %*% t(P$Wv)
  de <- dh + ln_arriere(da, m$a$y, m$a$s)
  G$we <- G$we + colSums(m$x * de); G$be <- G$be + colSums(de)
  G
}
tr_gradient <- function(P, X, y) {
  G <- lapply(P, function(p) 0 * p); perte <- 0; N <- nrow(X)
  for (n in 1:N) { m <- bloc(P, X[n, ]); G <- bloc_arriere(P, m, 2 * (m$s - y[n]) / N, G); perte <- perte + (m$s - y[n])^2 / N }
  list(G = G, perte = perte)
}

predire <- function(typ, P, X) if (typ == "lstm") lstm_avant(P, X)$s else apply(X, 1, function(x) bloc(P, x)$s)

# Les données : estimation 2002-2017 (192 mois), validation 2018-2020, test 2021-2025 ;
# série centrée-réduite par la moyenne et l'écart-type de l'estimation ; fenêtres de 24 mois.
donnees <- function() {
  S <- charger_serie(); pi <- S$pi; mu <- mean(pi[1:192]); sd <- pop_sd(pi[1:192])
  z <- (pi - mu) / sd; F <- fenetres(z, 24); t <- 25:length(pi)
  list(pi = pi, mu = mu, sd = sd, z = z, X = F$X, Y = F$Y, e = t <= 192, v = t > 192 & t <= 228)
}

# Adam (pas 0,01), 500 pas sur toutes les fenêtres d'estimation ; tous les 25 pas, RMSE de validation ;
# on garde les poids du meilleur pas (arrêt précoce).
.reseaux <- new.env()
entrainer <- function(typ, graine, D) {
  cle <- paste(typ, graine)
  if (!is.null(.reseaux[[cle]])) return(.reseaux[[cle]])
  P <- if (typ == "lstm") lstm_depart(graine) else tr_depart(graine)
  Xe <- D$X[D$e, ]; Ye <- D$Y[D$e]; Xv <- D$X[D$v, ]; Yv <- D$Y[D$v]
  m1 <- lapply(P, function(p) 0 * p); m2 <- m1; meilleur <- list(rv = Inf); trace <- NULL
  for (k in 1:500) {
    R <- if (typ == "lstm") lstm_gradient(P, Xe, Ye) else tr_gradient(P, Xe, Ye)
    for (nm in names(P)) {
      m1[[nm]] <- 0.9 * m1[[nm]] + 0.1 * R$G[[nm]]; m2[[nm]] <- 0.999 * m2[[nm]] + 0.001 * R$G[[nm]]^2
      P[[nm]] <- P[[nm]] - 0.01 / (1 - 0.9^k) * m1[[nm]] / (sqrt(m2[[nm]]) / sqrt(1 - 0.999^k) + 1e-8)
    }
    if (k %% 25 == 0) {
      rv <- rmse(predire(typ, P, Xv) - Yv); trace <- rbind(trace, c(k, sqrt(R$perte) * D$sd, rv * D$sd))
      if (rv < meilleur$rv) meilleur <- list(rv = rv, pas = k, P = P)
    }
  }
  .reseaux[[cle]] <- list(typ = typ, P = meilleur$P, pas = meilleur$pas, val = meilleur$rv * D$sd, trace = trace)
  .reseaux[[cle]]
}

# Prévisions itérées d'un réseau, à h pas, depuis les origines 228 ... n - h (fin décembre 2020 ...).
prev_reseau <- function(R, D, h) {
  n <- length(D$pi); W <- t(sapply(228:(n - h), function(o) D$z[(o - 23):o]))
  for (i in 1:h) W <- cbind(W[, -1], predire(R$typ, R$P, W))
  W[, 24] * D$sd + D$mu
}

# Test de Diebold et Mariano (1995), correction de Harvey, Leybourne et Newbold (1997) ;
# poids de Bartlett (Newey et West, 1987) si la variance à poids rectangulaires n'est pas positive.
diebold_mariano <- function(e1, e2, h = 1) {
  d <- e1^2 - e2^2; n <- length(d); db <- mean(d)
  gam <- sapply(0:(h - 1), function(k) sum((d[(k + 1):n] - db) * (d[1:(n - k)] - db)) / n)
  V <- gam[1] + 2 * sum(gam[-1])
  if (V <= 0) V <- gam[1] + 2 * sum((1 - (1:(h - 1)) / h) * gam[-1])
  dm <- db / sqrt(V / n); hln <- dm * sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
  c(hln, 2 * pt(-abs(hln), n - 1))
}

# Choix sur la validation : AR(p), p = 1..13, et AR saisonnier, p = 0..3 (erreur à 1 pas, 2018-2020).
choisir <- function(pi) {
  va <- sapply(1:13, function(p) { b <- ar_mco(pi[1:192], p); rmse(sapply(193:228, function(t) pi[t] - ar_prevoir(b, pi[1:(t - 1)], 1))) })
  vs <- sapply(0:3, function(p) { b <- ars_mco(pi[1:192], p); rmse(sapply(193:228, function(t) pi[t] - ars_prevoir(b, pi[1:(t - 1)], 1))) })
  list(pa = which.min(va), ps = which.min(vs) - 1, va = va, vs = vs)
}

partie1 <- function() {
  S <- charger_serie(); pi <- S$pi
  cat("données :", S$origine, ";", length(pi), "mois\n")
  montrer("janvier à juin 2002 (variation mensuelle, %)", pi[1:6], 3)
  A <- annuelle(pi)
  montrer("glissement annuel en décembre 2011, 2012, 2021, 2022, 2025 (%)", A[12 * (c(2011, 2012, 2021, 2022, 2025) - 2002) + 1], 2)
  montrer("moyenne et écart-type sur 2002-2025", c(mean(pi), pop_sd(pi)), 3)
  montrer("moyenne par mois, janvier à décembre (2002-2017)", sapply(1:12, function(m) mean(pi[1:192][seq(m, 192, 12)])), 3)
  montrer("autocorrélations d'ordre 1 et 12", c(cor(pi[-1], pi[-length(pi)]), cor(pi[-(1:12)], pi[1:(length(pi) - 12)])), 3)
}

partie2 <- function() {
  pi <- charger_serie()$pi; C <- choisir(pi)
  montrer("AR(p), RMSE de validation pour p = 1, 2, 3, 6, 12, 13", C$va[c(1, 2, 3, 6, 12, 13)])
  cat("AR(p) retenu : p =", C$pa, "\n")
  montrer("AR saisonnier, RMSE de validation pour p = 0, 1, 2, 3", C$vs)
  cat("AR saisonnier retenu : p =", C$ps, "\n")
  b <- ars_mco(pi[1:192], C$ps)
  montrer("AR saisonnier : effets des mois, janvier à décembre", b[1:12], 3)
  montrer("AR saisonnier : coefficients des retards", b[-(1:12)], 3)
  cat("paramètres : AR(p)", C$pa + 1, "; AR saisonnier", 12 + C$ps, "\n")
}

reseau <- function(typ, nom) {
  D <- donnees(); R <- entrainer(typ, 2801, D)
  for (i in seq_len(nrow(R$trace))) if (R$trace[i, 1] %% 100 == 0 && R$trace[i, 1] <= 300) montrer(paste0(nom, ", pas ", R$trace[i, 1], " : RMSE estimation, validation"), R$trace[i, 2:3])
  cat("meilleure validation au pas ", R$pas, "\n", sep = "")
  montrer(paste0(nom, " : RMSE de validation retenue, RMSE au test (h = 1)"), c(R$val, rmse(D$pi[229:length(D$pi)] - prev_reseau(R, D, 1))))
  cat(nom, ": paramètres", sum(sapply(R$P, length)), "\n")
}

partie3 <- function() reseau("lstm", "LSTM")

partie4 <- function() reseau("tr", "Transformer")

partie5 <- function() {
  D <- donnees(); pi <- D$pi; n <- length(pi); C <- choisir(pi)
  ba <- ar_mco(pi[1:192], C$pa); bs <- ars_mco(pi[1:192], C$ps)
  q <- mean(abs(pi[13:192] - pi[1:180]))
  montrer("échelle q de la MASE (naïf saisonnier, 2002-2017)", q)
  cat("ordre des modèles : naïf, naïf saisonnier, AR(p), AR saisonnier, LSTM, Transformer\n")
  for (h in c(1, 3, 12)) {
    o <- 228:(n - h); c <- pi[o + h]
    E <- list(c - pi[o], c - pi[o + h - 12], c - sapply(o, function(t) ar_prevoir(ba, pi[1:t], h)),
              c - sapply(o, function(t) ars_prevoir(bs, pi[1:t], h)),
              c - prev_reseau(entrainer("lstm", 2801, D), D, h), c - prev_reseau(entrainer("tr", 2801, D), D, h))
    montrer(paste0("h = ", h, " (", length(o), " prévisions) : RMSE"), sapply(E, rmse))
    montrer(paste0("h = ", h, " : MASE"), sapply(E, mae) / q, 3)
    montrer(paste0("h = ", h, " : DM corrigé et p, LSTM contre AR saisonnier"), diebold_mariano(E[[5]], E[[4]], h))
    montrer(paste0("h = ", h, " : DM corrigé et p, Transformer contre AR saisonnier"), diebold_mariano(E[[6]], E[[4]], h))
  }
}

partie6 <- function() {
  D <- donnees()
  for (x in list(c("lstm", "LSTM"), c("tr", "Transformer"))) {
    L <- t(sapply(2801:2805, function(g) {
      R <- entrainer(x[1], g, D); te <- rmse(D$pi[229:length(D$pi)] - prev_reseau(R, D, 1))
      cat(x[2], ", graine ", g, " : meilleur pas ", R$pas, " ; validation, test (h = 1) : ", f(R$val), " ", f(te), "\n", sep = "")
      c(g, R$pas, R$val, te)
    }))
    montrer(paste(x[2], ": test minimal, médian, maximal"), c(min(L[, 4]), median(L[, 4]), max(L[, 4])))
    g <- L[which.min(L[, 3]), ]
    cat(x[2], " : graine choisie par la validation ", g[1], ", test ", f(g[4]), "\n", sep = "")
  }
}

PARTIES <- list(partie1, partie2, partie3, partie4, partie5, partie6)
choix <- as.integer(commandArgs(trailingOnly = TRUE))
if (length(choix) == 0) choix <- seq_along(PARTIES)
for (k in choix) { cat("--- partie ", k, "\n", sep = ""); PARTIES[[k]]() }
