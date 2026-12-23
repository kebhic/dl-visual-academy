# Module 3, séance 3.3 — Les réseaux face à la référence.
# TP en R de base : MLP, LSTM, bloc Transformer, gradients et Adam écrits à la main ;
# sorties identiques au programme Python (PyTorch).
#
#     Rscript tp_m3s03.R        exécute les sept parties (quelques minutes)
#     Rscript tp_m3s03.R 4      exécute seulement la partie 4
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

# Référence de la séance 3.2, par MCO : 12 indicatrices de mois, 2 retards et, avec Ramadan, r_t et r_{t-1}
# (ordre 2 choisi à la séance 3.2 sur la validation).
# Ici t = 1 désigne janvier de la première année ; r[t + 1] est la part de Ramadan du mois t.
regresseurs <- function(y, r, ram, t) {
  x <- c(diag(12)[(t - 1) %% 12 + 1, ], y[t - 1], y[t - 2])
  if (ram) c(x, r[t + 1], r[t]) else x
}
mco <- function(y, r, ram, fin) {
  d <- 4                                                # avril 2002 : premier mois dont les deux retards sont connus
  X <- t(sapply(d:fin, function(t) regresseurs(y, r, ram, t)))
  solve(crossprod(X), crossprod(X, y[d:fin]))[, 1]
}
prevoir_ar <- function(b, r, ram, hist, h) {
  y <- hist
  for (k in 1:h) { t <- length(y) + 1; y <- c(y, sum(regresseurs(c(y, 0), r, ram, t) * b)) }
  y[length(y)]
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

# Les données : estimation 2002-2017 (191 mois), validation 2018-2020 (36), test 2021-2025 (60) ; fenêtres de L = 12
# mois, premier mois prévu DEB (février 2003, compté à partir de 0). Série centrée-réduite par la moyenne et l'écart-type de l'estimation.
D <- charger_serie(); pi <- D$pi; r <- D$r
NE <- 192; NV <- 228; N <- length(pi); L <- 12; DEB <- L + 1
MU <- mean(pi[2:NE]); SD <- sqrt(mean((pi[2:NE] - MU)^2))
Z <- (pi - MU) / SD

# Calendrier du mois t (ici t = 0 : janvier de la première année) : sin et cos du mois, part de Ramadan.
cal <- function(t) c(sin(2 * base::pi * (t %% 12) / 12), cos(2 * base::pi * (t %% 12) / 12), r[t + 2])

# Entrées d'une cible t. Réseaux récurrents : 12 pas j = t-12 ... t-1, chacun [z_j, calendrier du mois j+1].
# MLP : 12 valeurs passées, sin et cos du mois t, r_t et r_{t-1} (16 entrées).
seq_ <- function(z, t) t(sapply((t - L):(t - 1), function(j) c(z[j + 1], cal(j + 1))))
plat <- function(z, t) c(z[(t - 11):t], cal(t), r[t + 1])
donnees <- function(typ, z, T) {
  if (typ == "mlp") return(list(X = t(sapply(T, function(t) plat(z, t))), Y = z[T + 1]))
  X <- array(0, c(length(T), L, 4))
  for (i in seq_along(T)) X[i, , ] <- seq_(z, T[i])
  list(X = X, Y = z[T + 1])
}

# Les trois réseaux ; poids de départ uniformes sur [-1/racine(n) ; 1/racine(n)], tirés par Park et Miller
# dans l'ordre des paramètres (n : nombre d'entrées de la couche ; 8 pour toutes les matrices du LSTM).
tirage <- function(graine) { g <- pm_nouveau(graine); function(k, fan) (2 * pm_uniformes(g, k) - 1) / sqrt(fan) }
mlp_depart <- function(graine, n = 16, H = 16) {
  U <- tirage(graine)
  list(W1 = matrix(U(H * n, n), H, n, byrow = TRUE), b1 = U(H, n), w2 = U(H, H), b2 = U(1, H))
}
mlp_avant <- function(P, X) { A <- tanh(X %*% t(P$W1) + matrix(P$b1, nrow(X), length(P$b1), byrow = TRUE)); list(A = A, s = as.vector(A %*% P$w2) + P$b2) }
mlp_gradient <- function(P, X, y) {
  M <- mlp_avant(P, X); d <- 2 * (M$s - y) / length(y); dA <- outer(d, P$w2) * (1 - M$A^2)
  list(G = list(W1 = t(dA) %*% X, b1 = colSums(dA), w2 = as.vector(t(M$A) %*% d), b2 = sum(d)), perte = mean((M$s - y)^2))
}

# LSTM : portes, état de cellule, puis rétropropagation dans le temps (séance 2.4).
sig <- function(a) 1 / (1 + exp(-a))
lstm_depart <- function(graine, H = 8, din = 4) {
  U <- tirage(graine)
  P <- list(Wih = matrix(U(4 * H * din, H), 4 * H, din, byrow = TRUE), Whh = matrix(U(4 * H * H, H), 4 * H, H, byrow = TRUE),
            bih = U(4 * H, H), bhh = U(4 * H, H))
  P$bih[(H + 1):(2 * H)] <- P$bih[(H + 1):(2 * H)] + 1
  P$v <- U(H, H); P$c <- U(1, H)
  P
}
lstm_avant <- function(P, X) {
  n <- dim(X)[1]; H <- ncol(P$Whh); h <- matrix(0, n, H); c <- matrix(0, n, H); mem <- list()
  B <- matrix(P$bih + P$bhh, n, 4 * H, byrow = TRUE)
  for (t in 1:dim(X)[2]) {
    x <- matrix(X[, t, ], n)
    a <- x %*% t(P$Wih) + h %*% t(P$Whh) + B
    i <- sig(a[, 1:H, drop = FALSE]); fo <- sig(a[, (H + 1):(2 * H), drop = FALSE])
    g <- tanh(a[, (2 * H + 1):(3 * H), drop = FALSE]); o <- sig(a[, (3 * H + 1):(4 * H), drop = FALSE])
    c2 <- fo * c + i * g
    mem[[t]] <- list(x = x, h = h, c = c, i = i, f = fo, g = g, o = o, c2 = c2)
    h <- o * tanh(c2); c <- c2
  }
  list(mem = mem, h = h, s = as.vector(h %*% P$v) + P$c)
}
lstm_gradient <- function(P, X, y) {
  A <- lstm_avant(P, X); n <- dim(X)[1]; H <- ncol(P$Whh)
  dd <- 2 * (A$s - y) / n
  G <- lapply(P, function(p) 0 * p); G$v <- as.vector(t(A$h) %*% dd); G$c <- sum(dd)
  dh <- outer(dd, P$v); dc <- matrix(0, n, H)
  for (m in rev(A$mem)) {
    tc <- tanh(m$c2); dc <- dc + dh * m$o * (1 - tc^2)
    da <- cbind(dc * m$g * m$i * (1 - m$i), dc * m$c * m$f * (1 - m$f), dc * m$i * (1 - m$g^2), dh * tc * m$o * (1 - m$o))
    G$Wih <- G$Wih + t(da) %*% m$x; G$Whh <- G$Whh + t(da) %*% m$h
    G$bih <- G$bih + colSums(da); G$bhh <- G$bhh + colSums(da)
    dh <- da %*% P$Whh; dc <- dc * m$f
  }
  list(G = G, perte = mean((A$s - y)^2))
}

# Bloc Transformer : une fenêtre à la fois, puis le gradient, du haut vers le bas (séance 2.6).
tr_depart <- function(graine, d = 8, dff = 16, din = 4) {
  U <- tirage(graine)
  P <- list(We = matrix(U(din * d, din), din, d, byrow = TRUE), be = U(d, din))
  for (k in c("Wq", "Wk", "Wv", "Wo")) P[[k]] <- matrix(U(d * d, d), d, d, byrow = TRUE)
  P$W1 <- matrix(U(d * dff, d), d, dff, byrow = TRUE); P$c1 <- U(dff, d)
  P$W2 <- matrix(U(dff * d, dff), dff, d, byrow = TRUE); P$c2 <- U(d, dff)
  P$ws <- U(d, d); P$bs <- U(1, d)
  P
}
PE <- local({ PE <- matrix(0, L, 8); for (i in 0:3) { PE[, 2 * i + 1] <- sin((0:(L - 1)) / 10000^(2 * i / 8)); PE[, 2 * i + 2] <- cos((0:(L - 1)) / 10000^(2 * i / 8)) }; PE })
softmax_lignes <- function(S) { E <- exp(S - apply(S, 1, max)); E / rowSums(E) }
ln <- function(x) { m <- rowMeans(x); s <- sqrt(rowMeans((x - m)^2) + 1e-5); list(y = (x - m) / s, s = s) }
ln_arriere <- function(dy, y, s) (dy - rowMeans(dy) - y * rowMeans(dy * y)) / s
bloc <- function(P, x) {
  e <- x %*% P$We + matrix(P$be, L, 8, byrow = TRUE) + PE
  a <- ln(e); Q <- a$y %*% P$Wq; K <- a$y %*% P$Wk; V <- a$y %*% P$Wv
  S <- Q %*% t(K) / sqrt(8); S[upper.tri(S)] <- -Inf
  A <- softmax_lignes(S); U <- A %*% V
  h <- e + U %*% P$Wo; b <- ln(h)
  z <- b$y %*% P$W1 + matrix(P$c1, L, length(P$c1), byrow = TRUE); rr <- pmax(z, 0)
  g <- h + rr %*% P$W2 + matrix(P$c2, L, 8, byrow = TRUE)
  list(s = sum(g[L, ] * P$ws) + P$bs, x = x, e = e, a = a, Q = Q, K = K, V = V, A = A, U = U, h = h, b = b, z = z, r = rr, g = g)
}
bloc_arriere <- function(P, m, ds, G) {
  dg <- matrix(0, L, 8); dg[L, ] <- ds * P$ws
  G$ws <- G$ws + ds * m$g[L, ]; G$bs <- G$bs + ds
  G$c2 <- G$c2 + colSums(dg); G$W2 <- G$W2 + t(m$r) %*% dg
  dz <- (dg %*% t(P$W2)) * (m$z > 0)
  G$c1 <- G$c1 + colSums(dz); G$W1 <- G$W1 + t(m$b$y) %*% dz
  dh <- dg + ln_arriere(dz %*% t(P$W1), m$b$y, m$b$s)
  G$Wo <- G$Wo + t(m$U) %*% dh
  dU <- dh %*% t(P$Wo); dA <- dU %*% t(m$V); dV <- t(m$A) %*% dU
  dS <- m$A * (dA - rowSums(dA * m$A)) / sqrt(8)
  dQ <- dS %*% m$K; dK <- t(dS) %*% m$Q
  G$Wq <- G$Wq + t(m$a$y) %*% dQ; G$Wk <- G$Wk + t(m$a$y) %*% dK; G$Wv <- G$Wv + t(m$a$y) %*% dV
  da <- dQ %*% t(P$Wq) + dK %*% t(P$Wk) + dV %*% t(P$Wv)
  de <- dh + ln_arriere(da, m$a$y, m$a$s)
  G$We <- G$We + t(m$x) %*% de; G$be <- G$be + colSums(de)
  G
}
tr_gradient <- function(P, X, y) {
  G <- lapply(P, function(p) 0 * p); perte <- 0; n <- dim(X)[1]
  for (i in 1:n) { m <- bloc(P, X[i, , ]); G <- bloc_arriere(P, m, 2 * (m$s - y[i]) / n, G); perte <- perte + (m$s - y[i])^2 / n }
  list(G = G, perte = perte)
}

# Départs, gradients et prédictions des trois réseaux.
DEPART <- list(mlp = mlp_depart, lstm = lstm_depart, tr = tr_depart)
GRAD <- list(mlp = mlp_gradient, lstm = lstm_gradient, tr = tr_gradient)
predire <- function(typ, P, X) switch(typ, mlp = mlp_avant(P, X)$s, lstm = lstm_avant(P, X)$s,
                                      tr = sapply(1:dim(X)[1], function(i) bloc(P, X[i, , ])$s))

# Adam (pas 0,01), 300 pas sur les fenêtres d'estimation (179 ; moins si deb > DEB) ; tous les 10 pas, RMSE de
# validation (36 fenêtres) ; on garde les poids du meilleur pas (arrêt précoce). Les réseaux entraînés sont gardés en mémoire.
.reseaux <- new.env()
entrainer <- function(typ, graine, deb = DEB) {
  cle <- paste(typ, graine, deb)
  if (!is.null(.reseaux[[cle]])) return(.reseaux[[cle]])
  De <- donnees(typ, Z, deb:(NE - 1)); Dv <- donnees(typ, Z, NE:(NV - 1))
  P <- DEPART[[typ]](graine); m1 <- lapply(P, function(p) 0 * p); m2 <- m1; meilleur <- list(rv = Inf); trace <- NULL
  for (k in 1:300) {
    R <- GRAD[[typ]](P, De$X, De$Y)
    for (nm in names(P)) {
      m1[[nm]] <- 0.9 * m1[[nm]] + 0.1 * R$G[[nm]]; m2[[nm]] <- 0.999 * m2[[nm]] + 0.001 * R$G[[nm]]^2
      P[[nm]] <- P[[nm]] - 0.01 / (1 - 0.9^k) * m1[[nm]] / (sqrt(m2[[nm]]) / sqrt(1 - 0.999^k) + 1e-8)
    }
    if (k %% 10 == 0) {
      rv <- rmse(predire(typ, P, Dv$X) - Dv$Y) * SD; trace <- rbind(trace, c(k, sqrt(R$perte) * SD, rv))
      if (rv < meilleur$rv) meilleur <- list(rv = rv, pas = k, P = P)
    }
  }
  .reseaux[[cle]] <- list(typ = typ, P = meilleur$P, pas = meilleur$pas, val = meilleur$rv, trace = trace)
  .reseaux[[cle]]
}

# Prévision itérée à h pas depuis l'origine o (historique : les o premiers mois) ; le calendrier est connu.
prevoir <- function(R, o, h) {
  z <- Z[1:o]
  for (k in 1:h) {
    t <- length(z); za <- c(z, 0)
    x <- if (R$typ == "mlp") matrix(plat(za, t), 1) else array(seq_(za, t), c(1, L, 4))
    z <- c(z, predire(R$typ, R$P, x))
  }
  z[length(z)] * SD + MU
}

GRAINES <- 3301:3305
choisie <- function(typ) GRAINES[which.min(sapply(GRAINES, function(g) entrainer(typ, g)$val))]
NOMS <- c(mlp = "MLP", lstm = "LSTM", tr = "Transformer")

erreurs <- function(nom, h) {
  org <- NV:(N - h)
  if (nom == "naif") return(sapply(org, function(o) pi[o + h] - pi[o]))
  if (nom == "moyenne constante") return(sapply(org, function(o) pi[o + h] - MU))
  if (nom == "naif saisonnier") return(sapply(org, function(o) pi[o + h] - pi[o + h - 12]))
  if (nom %in% c("AR saisonnier", "AR saisonnier + Ramadan")) {
    ram <- nom != "AR saisonnier"; b <- mco(pi, r, ram, NE)
    return(sapply(org, function(o) pi[o + h] - prevoir_ar(b, r, ram, pi[1:o], h)))
  }
  R <- entrainer(nom, choisie(nom))
  sapply(org, function(o) pi[o + h] - prevoir(R, o, h))
}

partie1 <- function() {
  cat("données :", D$source, "|", N, "mois\n")
  cat("moyenne et écart-type de l'estimation : ", f(MU), " ", f(SD), "\n", sep = "")
  cat("fenêtres d'estimation, de validation : ", length(DEB:(NE - 1)), " ", length(NE:(NV - 1)), "\n", sep = "")
  X <- seq_(Z, NE)
  for (j in 10:12) montrer(sprintf("cible janvier 2018, pas %d [z, sin, cos, r du mois suivant]", j), X[j, ])
  montrer("entrée du MLP pour janvier 2018 (12 valeurs, sin, cos, r_t, r_(t-1))", plat(Z, NE))
  for (typ in c("mlp", "lstm", "tr")) cat(sprintf("%s : %d paramètres\n", NOMS[typ], sum(lengths(DEPART[[typ]](3301)))))
}

partie2 <- function() {
  R <- entrainer("mlp", 3301)
  for (i in c(1:5, 10, 15, 20, 25, 30)) cat(sprintf("MLP 3301, pas %3d : RMSE d'estimation %s, de validation %s\n", R$trace[i, 1], f(R$trace[i, 2]), f(R$trace[i, 3])))
  cat(sprintf("pas retenu %d, RMSE de validation %s\n", R$pas, f(R$val)))
  cat(sprintf("mars 2024, prévu depuis février : %s | réalisé %s\n", f(prevoir(R, 266, 1)), f(pi[267])))
}

partie3 <- function() {
  for (typ in c("lstm", "tr")) {
    R <- entrainer(typ, 3301)
    for (i in c(2, 4, 6, 8, 10, 15, 20, 25, 30)) cat(sprintf("%s 3301, pas %3d : RMSE d'estimation %s, de validation %s\n", NOMS[typ], R$trace[i, 1], f(R$trace[i, 2]), f(R$trace[i, 3])))
    cat(sprintf("%s 3301 : pas retenu %d, RMSE de validation %s\n", NOMS[typ], R$pas, f(R$val)))
  }
  b <- mco(pi, r, TRUE, NE)
  cat("AR saisonnier + Ramadan : RMSE d'estimation ", f(rmse(sapply(4:NE, function(t) pi[t] - prevoir_ar(b, r, TRUE, pi[1:(t - 1)], 1)))), " (189 mois)\n", sep = "")
  cat("AR saisonnier + Ramadan : RMSE de validation ", f(rmse(sapply((NE + 1):NV, function(t) pi[t] - prevoir_ar(b, r, TRUE, pi[1:(t - 1)], 1)))), "\n", sep = "")
}

partie4 <- function() {
  for (typ in c("mlp", "lstm", "tr")) {
    for (g in GRAINES) {
      R <- entrainer(typ, g); e <- sapply(NV:(N - 1), function(o) pi[o + 1] - prevoir(R, o, 1))
      cat(sprintf("%-11s graine %d : pas %3d, validation %s, test à 1 mois %s\n", NOMS[typ], g, R$pas, f(R$val), f(rmse(e))))
    }
    cat(sprintf("%s : graine choisie sur la validation %d\n", NOMS[typ], choisie(typ)))
  }
}

partie5 <- function() {
  noms <- c("moyenne constante", "naif", "naif saisonnier", "AR saisonnier", "AR saisonnier + Ramadan", "mlp", "lstm", "tr")
  E <- list(); for (n in noms) for (h in c(1, 3, 12)) E[[paste(n, h)]] <- erreurs(n, h)
  ram <- r[(NV:(N - 1)) + 2] > 0
  for (n in noms) {
    nn <- if (n %in% names(NOMS)) NOMS[[n]] else n
    cat(sprintf("%-24s RMSE à 1, 3, 12 mois : %s | 1 mois, Ramadan %s, autres %s\n", nn,
                paste(sapply(c(1, 3, 12), function(h) f(rmse(E[[paste(n, h)]]))), collapse = " "),
                f(rmse(E[[paste(n, 1)]][ram])), f(rmse(E[[paste(n, 1)]][!ram]))))
  }
  cat("erreur moyenne à 1 mois (réalisé - prévu), référence, MLP, LSTM, Transformer : ", paste(sapply(noms[5:8], function(n) f(mean(E[[paste(n, 1)]]))), collapse = " "), "\n", sep = "")
  et <- function(x) sqrt(mean((x - mean(x))^2)); y <- pi[(NV + 1):N]
  cat("écart-type des 60 prévisions à 1 mois, mêmes modèles, puis des 60 valeurs réalisées : ",
      paste(c(sapply(noms[5:8], function(n) f(et(y - E[[paste(n, 1)]]))), f(et(y))), collapse = " "), "\n", sep = "")
  cmb <- function(h) (E[[paste("mlp", h)]] + E[[paste("lstm", h)]] + E[[paste("tr", h)]]) / 3
  cat(sprintf("%s RMSE à 1, 3, 12 mois : %s\n", "moyenne des 3 réseaux   ", paste(sapply(c(1, 3, 12), function(h) f(rmse(cmb(h)))), collapse = " ")))
}

partie6 <- function() {
  for (n in c("mlp", "lstm", "tr", "moyenne")) {
    ligne <- sapply(c(1, 3, 12), function(h) {
      e <- if (n == "moyenne") (erreurs("mlp", h) + erreurs("lstm", h) + erreurs("tr", h)) / 3 else erreurs(n, h)
      s <- diebold_mariano(e, erreurs("AR saisonnier + Ramadan", h), h); sprintf("%s (p = %s)", f(s[1], 3), f(s[2]))
    })
    nn <- if (n %in% names(NOMS)) NOMS[[n]] else n
    cat(sprintf("%s contre AR saisonnier + Ramadan, h = 1, 3, 12 : %s\n", nn, paste(ligne, collapse = " ; ")))
  }
}

partie7 <- function() {                          # les 60 dernières fenêtres d'estimation (2013-2017), ou toutes ?
  for (typ in c("mlp", "lstm", "tr")) for (deb in c(NE - 60, DEB)) {
    t1 <- sapply(GRAINES, function(g) { R <- entrainer(typ, g, deb); rmse(sapply(NV:(N - 1), function(o) pi[o + 1] - prevoir(R, o, 1))) })
    v1 <- sapply(GRAINES, function(g) entrainer(typ, g, deb)$val)
    cat(sprintf("%-11s %3d fenêtres : validation moyenne %s | test à 1 mois, cinq graines : %s | moyenne %s\n", NOMS[typ], NE - deb, f(mean(v1)),
                paste(f(t1), collapse = " "), f(mean(t1))))
  }
}

PARTIES <- list(partie1, partie2, partie3, partie4, partie5, partie6, partie7)
if (sys.nframe() == 0) {
  args <- commandArgs(trailingOnly = TRUE)
  choix <- if (length(args)) as.integer(args) else seq_along(PARTIES)
  for (k in choix) { cat(sprintf("--- partie %d\n", k)); PARTIES[[k]]() }
}
