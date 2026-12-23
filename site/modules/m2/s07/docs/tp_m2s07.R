# Module 2, séance 2.7 — Évaluer une prévision.
# TP en R (R de base seul) : validation glissante, erreurs, test de Diebold et Mariano, et un petit MLP
# entraîné par Adam, écrit à la main ; sorties identiques au programme Python (NumPy, SciPy, PyTorch).
#
#     Rscript tp_m2s07.R        exécute les six parties (environ une minute)
#     Rscript tp_m2s07.R 4      exécute seulement la partie 4
#
# Données SIMULÉES, produites par le programme lui-même (générateur de Park et Miller) :
# la série ar1 de la séance 2.1, et des séries linéaires ou à seuil. Aucune valeur ne décrit une économie réelle.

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

# Série ar1 de la séance 2.1 : y_1 = e_1, y_t = 0,7 y_{t-1} + e_t, 300 valeurs, graine 2101.
ar1_seance21 <- function() {
  e <- park_miller(2101)$normales(300); y <- numeric(300); p <- 0
  for (t in 1:300) { p <- 0.7 * p + e[t]; y[t] <- p }
  y
}

# "lin" : y_t = 0,7 y_{t-1} + e_t ; "seuil" : y_t = 0,8 y_{t-1} si y_{t-1} <= 0, -0,8 y_{t-1} sinon, + e_t.
# 50 valeurs de chauffe jetées.
simuler <- function(genre, n, graine) {
  e <- park_miller(graine)$normales(n + 50); y <- numeric(n + 50); p <- 0
  for (t in seq_len(n + 50)) {
    p <- (if (genre == "lin") 0.7 * p else if (p <= 0) 0.8 * p else -0.8 * p) + e[t]
    y[t] <- p
  }
  y[-(1:50)]
}

# Fenêtres de p valeurs passées (lignes) et valeur suivante.
fenetres <- function(v, p) list(X = t(sapply((p + 1):length(v), function(t) v[(t - p):(t - 1)])), Y = v[(p + 1):length(v)])
fen <- function(v, p) { F <- fenetres(v, p); if (p == 1) F$X <- matrix(F$X, ncol = 1); F }

# AR(p) par moindres carrés : (constante, coefficients).
mco <- function(X, Y) qr.solve(cbind(1, X), Y)

rmse <- function(e) sqrt(mean(e^2))
mae <- function(e) mean(abs(e))

# Petit MLP p -> 8 (tanh) -> 1, entraîné par Adam, gradient écrit à la main ; données centrées-réduites par Y.
mlp <- function(X, Y, H = 8, etapes = 500, pas = 0.01, graine = 2701) {
  mu <- mean(Y); sd <- sqrt(mean((Y - mu)^2)); p <- ncol(X); n <- length(Y)
  Xs <- (X - mu) / sd; Ys <- (Y - mu) / sd
  g <- park_miller(graine)
  P <- list(W1 = matrix((2 * g$uniformes(p * H) - 1) / sqrt(p), p, H, byrow = TRUE),
            b1 = (2 * g$uniformes(H) - 1) / sqrt(p), w2 = (2 * g$uniformes(H) - 1) / sqrt(H),
            b2 = (2 * g$uniformes(1) - 1) / sqrt(H))
  m1 <- lapply(P, function(q) 0 * q); m2 <- m1
  for (k in 1:etapes) {
    A <- tanh(Xs %*% P$W1 + matrix(P$b1, n, H, byrow = TRUE))
    r <- as.vector(A %*% P$w2) + P$b2 - Ys; gp <- 2 * r / n          # dérivée de la perte moyenne
    gz <- outer(gp, P$w2) * (1 - A^2)                                    # retour à travers tanh
    G <- list(W1 = t(Xs) %*% gz, b1 = colSums(gz), w2 = as.vector(t(A) %*% gp), b2 = sum(gp))
    for (nm in names(P)) {                                               # Adam (Kingma et Ba, 2015)
      m1[[nm]] <- 0.9 * m1[[nm]] + 0.1 * G[[nm]]; m2[[nm]] <- 0.999 * m2[[nm]] + 0.001 * G[[nm]]^2
      P[[nm]] <- P[[nm]] - pas / (1 - 0.9^k) * m1[[nm]] / (sqrt(m2[[nm]]) / sqrt(1 - 0.999^k) + 1e-8)
    }
  }
  function(Z) (as.vector(tanh(((Z - mu) / sd) %*% P$W1 + matrix(P$b1, nrow(Z), H, byrow = TRUE)) %*% P$w2) + P$b2) * sd + mu
}

# Origine mobile, horizon 1 : à l'origine o (y_1..y_o connus), on prévoit y_{o+1} ;
# réestimation tous les 'tous' origines sur toutes les données connues.
glissante <- function(y, n_test, p = 2, tous = 10) {
  n <- length(y); E <- list(naif = NULL, ar = NULL, mlp = NULL)
  for (j in 0:(n_test - 1)) {
    o <- n - n_test + j
    if (j %% tous == 0) { F <- fen(y[1:o], p); b <- mco(F$X, F$Y); fm <- mlp(F$X, F$Y) }
    z <- y[(o - p + 1):o]
    E$naif <- c(E$naif, y[o + 1] - y[o]); E$ar <- c(E$ar, y[o + 1] - (b[1] + sum(z * b[-1])))
    E$mlp <- c(E$mlp, y[o + 1] - fm(matrix(z, 1)))
  }
  E
}

# Test de Diebold et Mariano (1995), correction de Harvey, Leybourne et Newbold (1997).
diebold_mariano <- function(e1, e2, h = 1) {
  d <- e1^2 - e2^2; n <- length(d); db <- mean(d)
  gam <- sapply(0:(h - 1), function(k) sum((d[(k + 1):n] - db) * (d[1:(n - k)] - db)) / n)
  V <- gam[1] + 2 * sum(gam[-1])
  dm <- db / sqrt(V / n); hln <- dm * sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
  list(d = d, dbar = db, gamma = gam, V = V, DM = dm, HLN = hln, p = 2 * pt(-abs(hln), n - 1))
}

# AR(1) réestimé à chaque origine o = 200..300-h, prévision itérée h fois ; naïf ; moyenne du passé.
erreurs_horizon <- function(y, h) {
  ea <- en <- em <- NULL
  for (o in 200:(300 - h)) {
    F <- fen(y[1:o], 1); b <- mco(F$X, F$Y); z <- y[o]
    for (i in 1:h) z <- b[1] + b[2] * z
    ea <- c(ea, y[o + h] - z); en <- c(en, y[o + h] - y[o]); em <- c(em, y[o + h] - mean(y[1:o]))
  }
  list(ar = ea, naif = en, moy = em)
}

# Découpe une permutation en 5 blocs de tailles aussi égales que possible (comme numpy.array_split).
blocs <- function(perm, k = 5) { n <- length(perm); t <- rep(n %/% k, k) + (seq_len(k) <= n %% k); split(perm, rep(1:k, t)) }

partie1 <- function() {
  y <- ar1_seance21()[1:8]
  montrer("valeurs y_1 à y_8", y)
  en <- em <- NULL
  for (o in 4:7) {
    naif <- y[o]; moy <- mean(y[1:o])
    montrer(paste0("origine ", o, " : naïf, moyenne, valeur réalisée y_", o + 1), c(naif, moy, y[o + 1]))
    en <- c(en, y[o + 1] - naif); em <- c(em, y[o + 1] - moy)
  }
  montrer("erreurs du naïf", en); montrer("erreurs de la moyenne", em)
  montrer("RMSE naïf, moyenne", c(rmse(en), rmse(em))); montrer("MAE naïf, moyenne", c(mae(en), mae(em)))
  q <- mean(abs(diff(y[1:4])))
  montrer("échelle q (naïf dans l'échantillon, dates 1 à 4)", q)
  montrer("MASE naïf, moyenne", c(mae(en) / q, mae(em) / q))
}

partie2 <- function() {
  y <- ar1_seance21()
  F <- fen(y[1:200], 1); montrer("AR(1) à l'origine 200 : constante, coefficient", mco(F$X, F$Y))
  F <- fen(y[1:299], 1); montrer("AR(1) à l'origine 299 : constante, coefficient", mco(F$X, F$Y))
  g0 <- 1 / (1 - 0.49)
  for (h in c(1, 3, 12)) {
    E <- erreurs_horizon(y, h)
    montrer(paste0("h = ", h, " (", length(E$ar), " prévisions) : RMSE AR, naïf, moyenne"), c(rmse(E$ar), rmse(E$naif), rmse(E$moy)))
    montrer(paste0("h = ", h, " : valeurs théoriques AR, naïf, moyenne"),
            c(sqrt(sum(0.49^(0:(h - 1)))), sqrt(2 * g0 * (1 - 0.7^h)), sqrt(g0)))
    if (h == 1) {
      q <- mean(abs(diff(y[1:200])))
      montrer("h = 1 : échelle q (dates 1 à 200), MASE AR, MASE naïf", c(q, mae(E$ar) / q, mae(E$naif) / q))
    }
  }
}

partie3 <- function() {
  y <- ar1_seance21(); g0 <- 1 / (1 - 0.49)
  # modèle des "dates voisines" : moyenne des deux dates connues les plus proches dans le temps
  voisins <- function(t, connus) mean(y[connus[order(abs(connus - t), connus)][1:2]])
  perm <- order(park_miller(5)$uniformes(300)); e <- numeric(300); deux <- NULL
  for (te in blocs(perm)) {
    tr <- setdiff(1:300, te)
    for (t in te) {
      e[t] <- y[t] - voisins(t, tr)
      if (t > 1 && t < 300) deux <- c(deux, (t - 1) %in% tr && (t + 1) %in% tr)
    }
  }
  eg <- sapply(201:300, function(t) y[t] - voisins(t, 1:(t - 1)))
  montrer("dates voisines, validation aléatoire en 5 blocs : RMSE", rmse(e))
  montrer("dates voisines, validation glissante (201 à 300) : RMSE", rmse(eg))
  montrer("théorie : deux voisins de part et d'autre, deux voisins passés", c(sqrt(g0 * (1.5 + 0.245 - 1.4)), sqrt(g0 * (1.5 - 0.35 - 0.49))))
  montrer("part des dates dont les deux voisins sont dans l'estimation", mean(deux))
  F <- fen(y, 1); n <- length(F$Y); perm <- order(park_miller(5)$uniformes(n)); e <- numeric(n)
  for (te in blocs(perm)) {
    tr <- setdiff(1:n, te); b <- mco(F$X[tr, , drop = FALSE], F$Y[tr]); e[te] <- F$Y[te] - (b[1] + b[2] * F$X[te, 1])
  }
  montrer("AR(1), validation aléatoire / glissante : RMSE", c(rmse(e), rmse(erreurs_horizon(y, 1)$ar)))
}

partie4 <- function() {
  y <- ar1_seance21()
  E <- erreurs_horizon(y, 1)
  R <- diebold_mariano(E$ar[1:6], E$naif[1:6])
  montrer("exemple, 6 origines : écarts d_t = e_AR^2 - e_naïf^2", R$d)
  montrer("exemple : moyenne, variance, DM, DM corrigé, p", c(R$dbar, R$V, R$DM, R$HLN, R$p))
  R <- diebold_mariano(E$ar, E$naif)
  montrer("AR contre naïf, h = 1 (100 erreurs) : DM corrigé, p", c(R$HLN, R$p))
  E <- erreurs_horizon(y, 3)
  R <- diebold_mariano(E$ar, E$naif, 3)
  montrer("h = 3 : autocovariances d'ordre 0, 1, 2", R$gamma)
  montrer("h = 3 : DM corrigé, p", c(R$HLN, R$p))
  R <- diebold_mariano(E$ar, E$naif, 1)
  montrer("h = 3 en oubliant les autocovariances : DM corrigé, p", c(R$HLN, R$p))
}

partie5 <- function() {
  y <- simuler("seuil", 1000, 2701)
  cat("série à seuil simulée, 1000 valeurs, graine 2701 ; 200 prévisions, réestimation tous les 10 origines\n")
  F <- fen(y[1:800], 2)
  montrer("contrôle : MLP estimé sur 1 à 800, prévision de y_801", mlp(F$X, F$Y)(matrix(y[799:800], 1)))
  E <- glissante(y, 200)
  montrer("RMSE naïf, AR(2), MLP", c(rmse(E$naif), rmse(E$ar), rmse(E$mlp)))
  cat("paramètres AR(2), MLP :", 3, 2 * 8 + 8 + 8 + 1, "\n")
  R <- diebold_mariano(E$mlp, E$ar)
  montrer("MLP contre AR : DM corrigé, p", c(R$HLN, R$p))
}

partie6 <- function() {
  cat("série linéaire simulée, 120 valeurs, 20 répétitions (graines 2701 à 2720), 40 prévisions chacune\n")
  L <- t(sapply(1:20, function(r) {
    E <- glissante(simuler("lin", 120, 2700 + r), 40); R <- diebold_mariano(E$mlp, E$ar)
    c(rmse(E$naif), rmse(E$ar), rmse(E$mlp), R$HLN, R$p)
  }))
  cat("l'AR bat le MLP :", sum(L[, 2] < L[, 3]), "fois sur 20\n")
  montrer("RMSE médianes naïf, AR(2), MLP", apply(L[, 1:3], 2, median))
  cat("DM à 5 % : AR meilleur", sum(L[, 5] < 0.05 & L[, 4] > 0), "fois ; MLP meilleur", sum(L[, 5] < 0.05 & L[, 4] < 0), "fois\n")
}

PARTIES <- list(partie1, partie2, partie3, partie4, partie5, partie6)
choix <- as.integer(commandArgs(trailingOnly = TRUE))
if (length(choix) == 0) choix <- seq_along(PARTIES)
for (k in choix) { cat("--- partie ", k, "\n", sep = ""); PARTIES[[k]]() }
