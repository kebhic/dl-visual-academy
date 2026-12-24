# ============================================================================================
#  Module 6, séance 6.5 — Accorder ou refuser un crédit
#  Prévoir une probabilité, la vérifier, choisir un seuil selon le coût des erreurs ; puis demander : est-ce équitable ?
#  Partie 1 : nombres inventés ; 2 à 5 : données RÉELLES (4 454 crédits, remboursés ou non) ; 6 : données RÉELLES (Boston, 1990) ; 7 : SIMULATION
#  Hicham Kebieche — Université de Béjaïa          R de base
#  Rscript tp_m6s05.R        toutes les parties (environ une minute) ;   Rscript tp_m6s05.R 3    une seule partie
# ============================================================================================
invisible(suppressWarnings(Sys.setlocale("LC_CTYPE", "C.UTF-8")))
f <- function(v, k = 2) sprintf(paste0("%.", k, "f"), ifelse(abs(v) < 0.5 * 10^-k, 0, v))
dire <- function(...) cat(..., "\n", sep = "")

# Générateur de Park et Miller : x <- 16807 x mod (2^31 - 1) ; dix valeurs jetées. Uniformes, puis normales (Box et Muller).
uniformes <- function(graine, n) {
  x <- graine; u <- numeric(n + 10)
  for (i in seq_len(n + 10)) { x <- (16807 * x) %% 2147483647; u[i] <- x / 2147483647 }
  u[-(1:10)]
}
normales <- function(graine, n) { u <- matrix(uniformes(graine, 2 * n), 2); sqrt(-2 * log(u[1, ])) * cos(2 * pi * u[2, ]) }

# Les crédits. Une valeur absente devient la médiane ; pour le revenu, une colonne dit qu'il manquait. Avoirs et dettes : en logarithme.
C <- read.csv("credit.csv", stringsAsFactors = FALSE, na.strings = "NA"); y <- (C$status == "bad") + 0
nombre <- function(k) { v <- C[[k]]; s <- sort(v); ifelse(is.na(v), s[(length(s) - 1) %/% 2 + 1], v) }
oui <- function(k, v) (!is.na(C[[k]]) & C[[k]] == v) + 0
X <- cbind(nombre("seniority"), nombre("time"), nombre("age"), nombre("expenses"), nombre("income"), is.na(C$income) + 0, log(1 + nombre("assets")), log(1 + nombre("debt")),
           nombre("amount"), nombre("amount") / nombre("price"), oui("records", "yes"), oui("job", "fixed"), oui("job", "partime"), oui("home", "owner"), oui("marital", "married"))
HASARD <- order(uniformes(6500, length(y))); AJU <- HASARD[1:2400]; VAL <- HASARD[2401:3200]; APP <- HASARD[1:3200]; TEST <- HASARD[3201:4454]
expit <- function(z) 1 / (1 + exp(-z))
centrer <- function(A, m, s) (A - rep(m, each = nrow(A))) / rep(s, each = nrow(A))
ecart <- function(X) sqrt(colMeans((X - rep(colMeans(X), each = nrow(X)))^2))

# Un arbre : à chaque niveau, chaque groupe cherche la question « variable <= seuil ? » qui réduit le plus la somme des carrés.
# X : entiers ; w : poids ; prof : profondeur ; feuille : effectif minimal.
arbre <- function(X, t, w, prof, feuille) {
  bas <- apply(X, 2, min); Q <- X - rep(bas, each = nrow(X)); taille <- apply(Q, 2, max) + 1
  variable <- seuil <- valeur <- numeric(2^(prof + 1)); noeud <- rep(1, length(t)); wt <- w * t; som <- cbind(w, wt)
  for (d in 0:prof) {
    a <- 2^d; i <- which(noeud >= a); k <- noeud[i] - a + 1; N <- S <- numeric(a); r <- rowsum(som[i, , drop = FALSE], k); g <- as.integer(rownames(r)); N[g] <- r[, 1]; S[g] <- r[, 2]
    valeur[a:(2 * a - 1)] <- ifelse(N > 0, S / pmax(N, 1), 0); if (d == prof) break
    meilleur <- rep(1e-9, a); v <- c <- numeric(a)
    for (j in seq_len(ncol(X))) {
      if (taille[j] < 2) next
      cle <- (Q[i, j]) * a + k; r <- rowsum(som[i, , drop = FALSE], cle); g <- as.integer(rownames(r)); nl <- sl <- matrix(0, a, taille[j]); nl[g] <- r[, 1]; sl[g] <- r[, 2]
      for (b in seq_len(taille[j])[-1]) { nl[, b] <- nl[, b] + nl[, b - 1]; sl[, b] <- sl[, b] + sl[, b - 1] }
      nl <- nl[, -taille[j], drop = FALSE]; sl <- sl[, -taille[j], drop = FALSE]; nr <- N - nl; sr <- S - sl
      gain <- ifelse(nl >= feuille & nr >= feuille, sl^2 / pmax(nl, 1) + sr^2 / pmax(nr, 1) - S^2 / pmax(N, 1), -1)
      e <- gain[cbind(1:a, max.col(gain, "first"))]; q <- e > meilleur + 1e-9; pos <- max.col(gain >= e - 1e-9, "first")
      meilleur[q] <- e[q]; v[q] <- j; c[q] <- pos[q] - 1 + bas[j]
    }
    variable[a:(2 * a - 1)] <- v; seuil[a:(2 * a - 1)] <- c; coupe <- v[k] > 0; z <- i[coupe]; n <- noeud[z]
    noeud[i[!coupe]] <- 0; noeud[z] <- 2 * n + (X[cbind(z, variable[n])] > seuil[n])
  }
  list(variable = variable, seuil = seuil, valeur = valeur, prof = prof)
}
suivre <- function(A, X) {
  n <- rep(1, nrow(X))
  for (d in seq_len(A$prof)) { z <- which(A$variable[n] > 0 & n < 2^A$prof); n[z] <- 2 * n[z] + (X[cbind(z, A$variable[n[z]])] > A$seuil[n[z]]) }
  A$valeur[n]
}

# Le logit, par la méthode de Newton. Il rend les probabilités pour P ; coef = TRUE : les coefficients et leurs erreurs types.
logit <- function(X, y, P = NULL, coef = FALSE) {
  m <- colMeans(X); s <- ecart(X); Z <- cbind(1, centrer(X, m, s)); b <- rep(0, ncol(Z))
  for (k in 1:25) { p <- expit(as.vector(Z %*% b)); A <- crossprod(Z, Z * (p * (1 - p))); b <- b + as.vector(solve(A, crossprod(Z, y - p))) }
  if (coef) return(list(b = b[-1] / s, e = sqrt(diag(solve(A)))[-1] / s))
  expit(as.vector(cbind(1, centrer(P, m, s)) %*% b))
}

# Le boosting d'une probabilité : 100 arbres de profondeur 2. Chaque variable est d'abord coupée en 32 classes au plus.
# Les restes sont y - p ; les poids p (1 - p) donnent, dans chaque feuille, un pas de Newton.
boosting <- function(X, y, P, B = 100, prof = 2, pas = 0.1, feuille = 5) {
  n <- length(y); c <- lapply(seq_len(ncol(X)), function(j) unique(sort(X[, j])[(n * (1:31)) %/% 32 + 1]))
  classes <- function(A) sapply(seq_len(ncol(A)), function(j) findInterval(A[, j], c[[j]], left.open = TRUE)); X <- classes(X); P <- classes(P)
  F <- rep(log(mean(y) / (1 - mean(y))), n); G <- rep(F[1], nrow(P))
  for (k in seq_len(B)) { p <- expit(F); w <- p * (1 - p); A <- arbre(X, (y - p) / w, w, prof, feuille); F <- F + pas * suivre(A, X); G <- G + pas * suivre(A, P) }
  expit(G)
}

# Le réseau : quatre neurones tanh, une sortie logistique, pénalité, Adam ; moyenne de trois départs.
reseau <- function(X, y, P, h = 4, lambda = 10, graine = 6501, tours = 300, pas = 0.02) {
  n <- nrow(X); d <- ncol(X); m <- colMeans(X); s <- ecart(X); R <- centrer(X, m, s); z <- 0.3 * normales(graine, (d + 1) * h)
  p <- list(W = matrix(z[1:(d * h)], d), a = matrix(0, 1, h), v = matrix(z[d * h + 1:h], h), b = 0); u <- r <- lapply(p, function(w) 0 * w)
  for (k in seq_len(tours)) {
    H <- tanh(R %*% p$W + rep(p$a, each = n)); q <- (expit(H %*% p$v + p$b) - y) / n; g <- (1 - H^2) * (q %*% t(p$v))
    G <- list(W = crossprod(R, g), a = matrix(colSums(g), 1), v = crossprod(H, q), b = sum(q))
    for (w in names(p)) { c <- G[[w]] + lambda / n * p[[w]]; u[[w]] <- 0.9 * u[[w]] + 0.1 * c; r[[w]] <- 0.999 * r[[w]] + 0.001 * c^2; p[[w]] <- p[[w]] - pas * (u[[w]] / (1 - 0.9^k)) / (sqrt(r[[w]] / (1 - 0.999^k)) + 1e-8) }
  }
  expit(as.vector(tanh(centrer(P, m, s) %*% p$W + rep(p$a, each = nrow(P))) %*% p$v + p$b))
}
modeles <- function(i, j) list("logit" = logit(X[i, ], y[i], X[j, ]), "boosting" = boosting(X[i, ], y[i], X[j, ]), "réseau" = Reduce(`+`, lapply(6501:6503, function(g) reseau(X[i, ], y[i], X[j, ], graine = g))) / 3)

# Trois mesures : la perte logarithmique, l'AUC (part des couples bien rangés) et le coût moyen (5 par mauvais payeur accepté, 1 par bon refusé).
perte <- function(y, p) -mean(y * log(p) + (1 - y) * log(1 - p))
auc <- function(y, p) { b <- p[y == 0]; mean(sapply(p[y == 1], function(m) mean((b < m) + (b == m) / 2))) }
cout <- function(y, p, seuil, c = 5) mean(c * (p <= seuil & y == 1) + (p > seuil & y == 0))

# Boston : demandes de prêt immobilier. d = 1 : la banque a REFUSÉ. Mensualité / revenu : borné à 1.
M <- read.csv("boston.csv", stringsAsFactors = FALSE); b_ <- function(k) (M[[k]] == "yes") + 0
refus <- b_("deny"); noir <- b_("afam"); part <- M$lvrat
DOSSIER <- cbind(pmin(M$pirat, 1), pmin(M$hirat, 1), (part >= 0.8 & part <= 0.95) + 0, (part > 0.95) + 0, M$chist, M$mhist, b_("phist"), b_("insurance"), b_("selfemp"), b_("single"), b_("hschool"), M$unemp, b_("condomin"))
les_plus_risques <- function(p, k) p >= sort(p, decreasing = TRUE)[k]

partie1 <- function() {
  p <- c(0.05, 0.1, 0.2, 0.4, 0.6, 0.8); t <- c(0, 0, 0, 1, 0, 1)
  dire("seuil 5 contre 1 : 1 / (1 + 5) = ", f(1 / 6, 3))
  dire("six clients : coût total au seuil 0.5 : ", f(6 * cout(t, p, 0.5), 0), " ; au seuil 1/6 : ", f(6 * cout(t, p, 1 / 6), 0), " ; AUC ", f(auc(t, p), 3))
  for (g in c("A", "B")) {
    n <- list(A = c(80, 20), B = c(40, 60))[[g]]; d <- c(0.2, 0.6) * n
    dire("groupe ", g, " : ", f(sum(d), 0), " défauts sur 100 ; bons payeurs refusés : ", f(n[2] - d[2], 0), " sur ", f(100 - sum(d), 0), ", soit ", f(100 * (n[2] - d[2]) / (100 - sum(d)), 1), " %")
  }
}

partie2 <- function() {
  dire(length(y), " crédits, ", f(100 * mean(y), 1), " % non remboursés ; ajustement ", length(AJU), ", validation ", length(VAL), ", test ", length(TEST))
  for (e in list(list("dossier d'impayé connu", X[, 11] == 1), list("emploi fixe", X[, 12] == 1), list("moins de 2 ans dans l'emploi", X[, 1] < 2))) dire(e[[1]], " : ", f(100 * mean(y[e[[2]]]), 1), " % de défauts, contre ", f(100 * mean(y[!e[[2]]]), 1), " %")
  P <- modeles(AJU, VAL); for (n in names(P)) dire("validation, ", n, " : perte ", f(perte(y[VAL], P[[n]]), 4), " ; AUC ", f(auc(y[VAL], P[[n]]), 3))
  dire("validation, même probabilité pour tous : perte ", f(perte(y[VAL], rep(mean(y[AJU]), length(VAL))), 4), " ; AUC 0.500")
}

partie3 <- function() {
  p <- modeles(AJU, VAL)$logit; t <- y[VAL]; s <- c(0.05, 0.1, 1 / 6, 0.25, 0.35, 0.5, 0.7)
  dire("validation, logit, coût moyen par client selon le seuil : ", paste(f(s), f(sapply(s, function(a) cout(t, p, a)), 3), collapse = " ; "))
  s <- (1:99) / 100; c <- sapply(s, function(a) cout(t, p, a)); dire("meilleur seuil observé : ", f(s[which.min(c)]), ", coût ", f(min(c), 3))
}

partie4 <- function() {
  P <- modeles(APP, TEST); t <- y[TEST]; dire("test : tout accepter ", f(5 * mean(t), 3), " ; tout refuser ", f(1 - mean(t), 3))
  for (n in names(P)) {
    p <- P[[n]]; r <- p > 1 / 6
    dire(n, " : perte ", f(perte(t, p), 4), " ; AUC ", f(auc(t, p), 3), " ; coût au seuil 0.5 ", f(cout(t, p, 0.5), 3), " ; au seuil 1/6 ", f(cout(t, p, 1 / 6), 3), " ; refusés ", f(100 * mean(r), 1), " % ; mauvais payeurs arrêtés ", f(100 * mean(r[t == 1]), 1), " % ; bons payeurs refusés ", f(100 * mean(r[t == 0]), 1), " %")
  }
  p <- P$logit; c <- pmin(floor(5 * p), 4)
  dire("calibration du logit (annoncé -> observé, %) : ", paste(sapply(0:4, function(k) paste0(f(100 * mean(p[c == k]), 1), " -> ", f(100 * mean(t[c == k]), 1), " (", sum(c == k), ")")), collapse = " ; "))
}

partie5 <- function() {
  P <- modeles(APP, TEST); t <- y[TEST]; a <- X[TEST, 3]
  for (n in c("logit", "boosting")) for (nom in c("moins de 30 ans", "30 ans et plus")) {
    c <- (a < 30) == (nom == "moins de 30 ans"); p <- P[[n]][c]; u <- t[c]; r <- p > 1 / 6
    dire(n, ", ", nom, " (", length(u), ") : défauts ", f(100 * mean(u), 1), " %, annoncés ", f(100 * mean(p), 1), " % ; bons payeurs refusés ", f(100 * mean(r[u == 0]), 1), " % ; mauvais payeurs arrêtés ", f(100 * mean(r[u == 1]), 1), " %")
  }
}

partie6 <- function() {
  dire("Boston : ", length(refus), " demandes, ", f(sum(refus), 0), " refus ; noirs ", f(100 * mean(refus[noir == 1]), 1), " %, blancs ", f(100 * mean(refus[noir == 0]), 1), " %")
  A <- cbind(DOSSIER, noir); L <- list("noir seul" = cbind(noir), "noir et dossier" = A)
  for (nom in names(L)) {
    Z <- L[[nom]]; k <- ncol(Z); q <- logit(Z, refus, coef = TRUE); U <- V <- Z; U[, k] <- 1; V[, k] <- 0
    dire(nom, " : coefficient ", f(q$b[k]), " (z = ", f(q$b[k] / q$e[k]), "), cote multipliée par ", f(exp(q$b[k])), " ; à dossier égal ", f(100 * mean(logit(Z, refus, U)), 1), " % contre ", f(100 * mean(logit(Z, refus, V)), 1), " %")
  }
  L <- list("avec la variable" = A, "sans la variable" = DOSSIER)
  for (nom in names(L)) {
    r <- les_plus_risques(logit(L[[nom]], refus, L[[nom]]), 285)
    dire("285 refus décidés par le modèle, ", nom, " : noirs ", f(100 * mean(r[noir == 1]), 1), " %, blancs ", f(100 * mean(r[noir == 0]), 1), " % ; accord avec la banque ", f(100 * mean(r == refus), 1), " %")
  }
}

# Un monde simulé : le risque est le même dans les deux groupes, mais la banque a refusé plus souvent le groupe B. Le quartier annonce le groupe à 85 %.
partie7 <- function() {
  n <- 20000; u <- matrix(uniformes(6570, 4 * n), n); r <- normales(6571, n)  # un seul long tirage, coupé en quatre
  B <- (u[, 1] < 0.3) + 0; quartier <- ifelse(u[, 2] < 0.85, B, 1 - B)
  defaut <- (u[, 3] < expit(r - 2)) + 0; banque <- (u[, 4] < expit(2 * r - 2 + 1.5 * B)) + 0; p <- function(v, g) f(100 * mean(v[g]), 1)
  dire("défauts : B ", p(defaut, B == 1), " %, A ", p(defaut, B == 0), " % ; refus de la banque : B ", p(banque, B == 1), " %, A ", p(banque, B == 0), " %")
  a <- 1:10000; t <- 10001:20000
  L <- list("décisions passées, avec le groupe" = list(cbind(r, quartier, B), banque), "décisions passées, sans le groupe" = list(cbind(r, quartier), banque), "décisions passées, ni groupe ni quartier" = list(cbind(r), banque), "remboursements, sans le groupe" = list(cbind(r, quartier), defaut))
  for (nom in names(L)) { Z <- L[[nom]][[1]]; x <- les_plus_risques(logit(Z[a, , drop = FALSE], L[[nom]][[2]][a], Z[t, , drop = FALSE]), 2000); dire("appris sur : ", nom, " : refus B ", p(x, B[t] == 1), " %, A ", p(x, B[t] == 0), " %") }
}

PARTIES <- list(partie1, partie2, partie3, partie4, partie5, partie6, partie7)
if (sys.nframe() == 0) {
  args <- commandArgs(trailingOnly = TRUE); choix <- if (length(args)) as.integer(args) else 1:7
  for (k in choix) { cat(sprintf("--- partie %d\n", k)); PARTIES[[k]]() }
}
