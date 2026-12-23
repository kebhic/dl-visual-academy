# Module 2, séance 2.5 — L'attention.
# TP en R (R de base seul) ; sorties identiques au programme Python (PyTorch).
#
#     Rscript tp_m2s05.R        exécute les six parties
#     Rscript tp_m2s05.R 5      exécute seulement la partie 5
#
# Données SIMULÉES : la série "saison12" (tendance + profil mensuel fixe + bruit), produite par le
# programme lui-même (générateur de Park et Miller, graine 2501). Aucune valeur ne décrit une économie réelle.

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

# Softmax écrit à la main ; on retire le maximum avant l'exponentielle (même résultat, sans débordement).
softmax <- function(s) { e <- exp(s - max(s)); e / sum(e) }

# Série SIMULÉE : 10 + 0,02 t + profil du mois + 0,6 x bruit N(0 ; 1).
serie_saison12 <- function(graine = 2501, T = 300) {
  g <- park_miller(graine)
  profil <- g$normales(12)
  profil <- 1.5 * (profil - mean(profil))       # profil mensuel fixe, de moyenne nulle
  bruit <- g$normales(T)
  t <- 1:T
  list(y = 10 + 0.02 * t + profil[(t - 1) %% 12 + 1] + 0.6 * bruit, profil = profil)
}

# Cibles y_t pour t = L+1, ..., T et matrice des retards x_(t,k) = y_(t-k), k = 1, ..., L.
retards <- function(y, L = 24) {
  t <- (L + 1):length(y)
  list(X = sapply(1:L, function(k) y[t - k]), Y = y[t], t = t)
}

rmse <- function(p, y) sqrt(mean((p - y)^2))

# Prévision de y_(i+1) par attention sur le contenu : fenêtres de W mois centrées,
# poids softmax(-|q - k_j|^2 / (2 h^2)), valeurs = ce qui a suivi chaque fenêtre passée.
nadaraya_watson <- function(y, i, h, W = 12) {
  q <- y[(i - W + 1):i]; mq <- mean(q)
  js <- (W + 1):i                                    # y_j a suivi la fenêtre y_(j-W), ..., y_(j-1)
  K <- t(sapply(js, function(j) { w <- y[(j - W):(j - 1)]; w - mean(w) }))
  v <- sapply(js, function(j) y[j] - mean(y[(j - W):(j - 1)]))
  a <- softmax(-rowSums((K - matrix(q - mq, length(js), W, byrow = TRUE))^2) / (2 * h * h))
  list(prevision = mq + sum(a * v), poids = a, retards = i + 1 - js)
}

partie1 <- function() {
  s <- c(2, 1, 0); v <- c(10, 20, 30)
  montrer("exp(2), exp(1), exp(0)", exp(s))
  a <- softmax(s)
  montrer("poids alpha", a)
  montrer("alpha x valeurs", a * v)
  montrer("sortie = somme", sum(a * v))
  for (k in c(0, 3)) montrer(paste0("scores x ", f(k, 0), " : poids"), softmax(k * s))
  montrer("scores 12, 11, 10 : poids", softmax(s + 10))
  # "bibliothèque" : la même formule sans retirer le maximum
  montrer("bibliothèque : torch.softmax", exp(s) / sum(exp(s)))
  montrer("deux scores (2, 0) : softmax, sigma(2)", c(softmax(c(2, 0))[1], 1 / (1 + exp(-2))))
}

partie2 <- function() {
  q <- c(1, 0); K <- rbind(c(2, 0), c(1, 1), c(0, -1)); V <- c(10, 20, 30)
  sc <- as.vector(K %*% q)
  montrer("scores q . k_j", sc)
  montrer("scores réduits q . k_j / racine(2)", sc / sqrt(2))
  a <- softmax(sc / sqrt(2))
  montrer("poids réduits", a)
  montrer("sortie réduite", sum(a * V))
  # même calcul, écrit comme une attention en matrices : softmax(q K^T / racine(d)) V
  montrer("bibliothèque : scaled_dot_product_attention", softmax(as.vector(t(q) %*% t(K)) / sqrt(2)) %*% V)
}

partie3 <- function() {
  s <- c(2, 1, 0)
  a <- softmax(s)
  J <- diag(a) - outer(a, a)                       # d alpha_i / d s_j = alpha_i (1{i = j} - alpha_j)
  for (i in 1:3) montrer(paste0("jacobienne, ligne ", i), J[i, ])
  montrer("sommes des colonnes", colSums(J))
  # contrôle indépendant : différences finies centrées
  e <- 1e-6
  Jd <- sapply(1:3, function(j) { d <- rep(0, 3); d[j] <- e; (softmax(s + d) - softmax(s - d)) / (2 * e) })
  cat("contrôle indépendant : écart maximal inférieur à 1e-8 :", if (max(abs(J - Jd)) < 1e-8) "oui" else "non", "\n")
}

partie4 <- function() {
  S <- serie_saison12(); y <- S$y
  montrer("profil mensuel", S$profil, 2)
  montrer("y_1 à y_6", y[1:6])
  R <- retards(y)
  val <- R$t > 200 & R$t <= 250; te <- R$t > 250
  montrer("naïf y_(t-1) : RMSE validation, test", c(rmse(R$X[val, 1], R$Y[val]), rmse(R$X[te, 1], R$Y[te])))
  montrer("naïf saisonnier y_(t-12) : RMSE validation, test", c(rmse(R$X[val, 12], R$Y[val]), rmse(R$X[te, 12], R$Y[te])))
}

partie5 <- function() {
  R <- retards(serie_saison12()$y); X <- R$X; Y <- R$Y
  est <- R$t <= 200; val <- R$t > 200 & R$t <= 250; te <- R$t > 250
  s <- rep(0, 24); c0 <- 0                         # 24 scores, un par retard : poids égaux au départ
  for (k in 1:1000) {
    a <- softmax(s)
    d <- 2 * (c0 + X %*% a - Y) * est / sum(est)    # dérivée de la perte par rapport à chaque prévision
    g <- as.vector(t(X) %*% d)                     # par rapport à chaque poids alpha_k
    s <- s - 0.2 * a * (g - sum(a * g))            # par rapport aux scores : la jacobienne du softmax
    c0 <- c0 - 0.2 * sum(d)
    if (k %in% c(1, 100, 250, 500, 1000)) {
      p <- as.vector(c0 + X %*% softmax(s))
      montrer(paste0("pas ", k, " : RMSE estimation, validation, test"), sapply(list(est, val, te), function(m) rmse(p[m], Y[m])))
    }
  }
  a <- softmax(s); o <- order(-a)[1:4]
  cat("retards les plus pondérés :", o, "\n")
  montrer("leurs poids", a[o])
  montrer("constante c", c0)
}

partie6 <- function() {
  y <- serie_saison12()$y
  meilleur <- NULL
  for (h in c(0.5, 1, 1.5, 2, 3)) {
    p <- sapply(200:299, function(i) nadaraya_watson(y, i, h)$prevision)
    r <- c(rmse(p[1:50], y[201:250]), rmse(p[51:100], y[251:300]))
    montrer(paste0("h = ", f(h, 1), " : RMSE validation, test"), r)
    if (is.null(meilleur) || r[1] < meilleur[2]) meilleur <- c(h, r[1])
  }
  h <- meilleur[1]
  N <- nadaraya_watson(y, 299, h); o <- order(-N$poids)[1:5]
  cat("h retenu par la validation : ", f(h, 1), "\n", sep = "")
  cat("dernière prévision, retards les plus pondérés :", N$retards[o], "\n")
  montrer("leurs poids", N$poids[o])
  montrer("part des poids sur les multiples de 12", sum(N$poids[N$retards %% 12 == 0]))
  montrer("prévision de y_300, valeur simulée", c(N$prevision, y[300]))
}

PARTIES <- list(partie1, partie2, partie3, partie4, partie5, partie6)
choix <- as.integer(commandArgs(trailingOnly = TRUE))
if (length(choix) == 0) choix <- seq_along(PARTIES)
for (k in choix) { cat("--- partie ", k, "\n", sep = ""); PARTIES[[k]]() }
