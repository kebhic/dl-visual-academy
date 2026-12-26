# ============================================================================================
#  Module 6, séance 6.1 — Qui a un compte en banque ?
#  Une réponse par oui ou non : la cote, le logit, un neurone ; puis les vrais taux de l'Algérie et de 136 pays
#  Parties 1, 3 : nombres inventés ; 2, 4, 5, 6 : taux RÉELS (Banque mondiale, Global Findex) ; 7 : personnes FABRIQUÉES
#  Hicham Kebieche — Université de Béjaïa          R de base
#  Rscript tp_m6s01.R        toutes les parties (quelques secondes) ;   Rscript tp_m6s01.R 4    une seule partie
# ============================================================================================
invisible(suppressWarnings(Sys.setlocale("LC_CTYPE", "C.UTF-8")))
f <- function(v, k = 2) sprintf(paste0("%.", k, "f"), ifelse(abs(v) < 0.5 * 10^-k, 0, v))
dire <- function(...) cat(..., "\n", sep = "")
ligne <- function(v, k = 2) paste(f(v, k), collapse = " ")

# Générateur de Park et Miller, puis nombres « normaux » par Box et Muller (deux nombres par paire).
uniformes <- function(graine, n) {
  x <- graine; u <- numeric(n + 10)
  for (i in seq_len(n + 10)) { x <- (16807 * x) %% 2147483647; u[i] <- x / 2147483647 }
  u[-(1:10)]
}
normales <- function(u) { p <- matrix(u, 2); r <- sqrt(-2 * log(p[1, ])); a <- 2 * pi * p[2, ]; as.vector(rbind(r * cos(a), r * sin(a))) }

# De la part à la cote, de la cote au logit, et retour.
cote <- function(p) p / (1 - p)
logit <- function(p) log(p / (1 - p))
s <- function(z) 1 / (1 + exp(-z))

# Un neurone (le logit), estimé par la méthode de Newton. y vaut 0 ou 1, ou bien une part entre 0 et 1.
neurone <- function(X, y, pas = 25, dire_pas = FALSE) {
  b <- numeric(ncol(X))
  for (i in seq_len(pas)) {
    p <- s(as.vector(X %*% b)); H <- crossprod(X, X * (p * (1 - p)))
    if (dire_pas && i <= 6) dire("pas ", i - 1, " : coefficients ", ligne(b, 4), " ; perte ", f(-mean(y * log(p) + (1 - y) * log(1 - p)), 4))
    b <- b + as.vector(solve(H, crossprod(X, y - p)))
  }
  list(b = b, e = sqrt(diag(solve(H))))
}

# Les vrais taux : l'Algérie par groupe et par année ; les pays en 2024, avec le PIB par habitant.
A <- read.csv("comptes_algerie.csv"); TAUX <- as.matrix(A[, -1]) / 100; rownames(TAUX) <- A$groupe; ANS <- c(2011, 2014, 2017, 2021, 2024)
P <- read.csv("comptes_pays.csv"); LX <- log(P$pib); Y <- P$compte / 100; ALG <- which(P$code == "DZA")

# Un petit réseau : une entrée, trois neurones tanh, une sortie en logit ; descente de gradient sur la même perte que le neurone.
reseau <- function(x, y, graine, pas = 4000, taux = 0.5) {
  m <- mean(x); e <- sqrt(mean((x - m)^2)); z <- (x - m) / e; w <- 0.5 * normales(uniformes(graine, 10)); a <- w[1:3]; b <- w[4:6]; v <- w[7:9]; d <- w[10]; n <- length(y)
  for (i in seq_len(pas)) {
    H <- tanh(outer(z, a) + rep(b, each = n)); g <- (s(as.vector(H %*% v) + d) - y) / n; D <- (1 - H^2) * (g %o% v)
    a <- a - taux * colSums(D * z); b <- b - taux * colSums(D); v <- v - taux * as.vector(crossprod(H, g)); d <- d - taux * sum(g)
  }
  function(x) { z <- (x - m) / e; s(as.vector(tanh(outer(z, a) + rep(b, each = length(z))) %*% v) + d) }
}

# À la main : dix hommes, cinq comptes ; dix femmes, deux comptes. Puis les vrais taux de l'Algérie en 2024.
partie1 <- function() {
  for (q in list(c("exemple", 0.5, 0.2), c("Algérie 2024", TAUX["hommes", "a2024"], TAUX["femmes", "a2024"]))) {
    h <- as.numeric(q[2]); w <- as.numeric(q[3])
    dire(q[1], " : part ", f(h, 4), " et ", f(w, 4), " ; cote ", f(cote(h), 3), " et ", f(cote(w), 3), " ; logit ", f(logit(h), 3), " et ", f(logit(w), 3), " ; rapport des cotes ", f(cote(h) / cote(w), 2), " ; écart des logits ", f(logit(h) - logit(w), 3))
  }
}

# L'Algérie depuis 2011 : deux façons de mesurer l'écart ; et la baisse de 2024 dépasse-t-elle le hasard de l'enquête ?
partie2 <- function() {
  for (g in rownames(TAUX)) dire(g, " : ", ligne(100 * TAUX[g, ], 1))
  h <- TAUX["hommes", ]; w <- TAUX["femmes", ]
  dire("écart en points : ", ligne(100 * (h - w), 1)); dire("rapport des cotes : ", ligne(cote(h) / cote(w), 2))
  p <- TAUX["ensemble", c("a2021", "a2024")]; e <- sqrt(p * (1 - p) / 1000); d <- p[1] - p[2]; z <- d / sqrt(sum(e^2))
  dire("2021 puis 2024 : ", ligne(100 * p, 1), " ; erreurs types ", ligne(100 * e, 2), " (1 000 personnes) ; baisse ", f(100 * d, 1), " points, soit ", f(z, 1), " erreurs types")
  dire("la baisse resterait établie tant que le sondage ne multiplie pas la variance par plus de ", f((z / 1.96)^2, 1))
}

# Le neurone apprend l'exemple de la partie 1 : vingt personnes, une seule entrée (1 : homme).
partie3 <- function() {
  X <- cbind(1, rep(c(1, 0), each = 10)); y <- c(rep(1, 5), rep(0, 5), rep(1, 2), rep(0, 8)); m <- neurone(X, y, 25, TRUE)
  dire("à la fin : ", ligne(m$b, 4), " ; erreurs types ", ligne(m$e, 3), " ; à la main ", ligne(c(logit(0.2), logit(0.5) - logit(0.2)), 4))
}

# Les pays : un neurone et une droite, avec le PIB par habitant pour seule entrée.
partie4 <- function() {
  X <- cbind(1, LX); b <- neurone(X, Y)$b; p <- s(as.vector(X %*% b)); d <- lm.fit(X, Y)$coefficients; q <- as.vector(X %*% d); r <- Y - p
  dire(nrow(P), " pays ; neurone : ", ligne(b, 3), " ; droite : ", ligne(d, 3)); dire("prévisions de la droite au-dessus de 100 % : ", sum(q > 1), " ; du neurone : ", sum(p > 1))
  dire("un PIB deux fois plus grand multiplie la cote par ", f(2^b[2], 2)); dire("erreur moyenne, en points : neurone ", f(100 * mean(abs(r)), 1), " ; droite ", f(100 * mean(abs(Y - q)), 1), " ; sans PIB ", f(100 * mean(abs(Y - mean(Y))), 1))
  dire("Algérie : attendu ", f(100 * p[ALG], 1), " %, observé ", f(100 * Y[ALG], 1), " % ; écart ", f(100 * r[ALG], 1), " points, rang ", rank(r)[ALG], " sur ", nrow(P))
  o <- order(r); dire("les plus en dessous : ", paste0(P$code[o[1:8]], " ", f(100 * r[o[1:8]], 0), collapse = ", ")); o <- rev(o); dire("les plus au-dessus : ", paste0(P$code[o[1:8]], " ", f(100 * r[o[1:8]], 0), collapse = ", "))
}

# Une couche cachée aide-t-elle ? Dix groupes de pays ; chaque groupe est prévu par un modèle qui ne l'a jamais vu.
partie5 <- function() {
  n <- nrow(P); g <- integer(n); g[order(uniformes(615, n))] <- (seq_len(n) - 1) %% 10; R <- matrix(0, n, 4)
  for (k in 0:9) {
    a <- g != k; m <- mean(LX[a]); x <- LX - m; R[!a, 1] <- mean(Y[a]); R[!a, 2] <- s(as.vector(cbind(1, x[!a]) %*% neurone(cbind(1, x[a]), Y[a])$b))
    R[!a, 3] <- s(as.vector(cbind(1, x[!a], x[!a]^2) %*% neurone(cbind(1, x[a], x[a]^2), Y[a])$b)); R[!a, 4] <- rowMeans(sapply(c(61, 62, 63), function(h) reseau(LX[a], Y[a], h)(LX[!a])))
  }
  E <- 100 * abs(Y - R); colnames(E) <- c("sans PIB", "neurone", "neurone et carré", "réseau (3 départs)")
  for (j in 1:4) dire(colnames(E)[j], " : erreur moyenne ", f(mean(E[, j]), 2), " points", if (j != 2) { d <- E[, j] - E[, 2]; paste0(" ; écart au neurone ", f(mean(d), 2), ", erreur type ", f(sd(d) / sqrt(n), 2)) })
  dire("Algérie, prévue sans l'avoir vue : ", ligne(100 * R[ALG, ], 1))
}

# L'écart entre les hommes et les femmes, dans chaque pays.
partie6 <- function() {
  h <- P$hommes; w <- P$femmes; d <- h - w; o <- order(-d)
  dire("écart en points, les dix plus grands : ", paste(P$code[o[1:10]], f(d[o[1:10]], 1), collapse = ", ")); dire("écart médian : ", f(median(d), 1), " points ; pays où les femmes sont devant : ", sum(d < 0), " sur ", nrow(P))
  dire("lien entre l'écart et le log du PIB : ", f(cor(d, LX))); v <- c("DZA", "TUN", "MAR", "EGY", "LBY", "MRT", "FRA"); dire("nos voisins : ", paste(v, f(d[match(v, P$code)], 1), collapse = ", "))
  k <- h < 100 & w < 100; q <- cote(h / 100) / cote(w / 100); o <- order(-ifelse(k, q, 0)); dire("rapport des cotes, les six plus grands : ", paste(P$code[o[1:6]], f(q[o[1:6]], 1), collapse = ", "), " ; médian ", f(median(q[k])))
}

# Deux mondes fabriqués donnent les vrais taux de 2024. Monde A : seul le sexe compte. Monde B : seul le travail compte.
partie7 <- function() {
  h <- TAUX["hommes", "a2024"]; w <- TAUX["femmes", "a2024"]; e <- (h - w) / (0.65 - 0.15); nt <- w - 0.15 * e
  dire("monde A : homme ", f(h, 3), ", femme ", f(w, 3), ", avec ou sans travail"); dire("monde B : avec un travail ", f(nt + e, 3), ", sans travail ", f(nt, 3), ", homme ou femme ; 65 % des hommes et 15 % des femmes travaillent (inventé)")
  dire("si 40 % des femmes travaillaient : monde A ", f(100 * w, 1), " % de femmes avec un compte ; monde B ", f(100 * (nt + 0.40 * e), 1), " %")
  n <- 1007; for (m in c("A", "B")) {
    u <- matrix(uniformes(if (m == "A") 617 else 618, 3 * n), n, byrow = TRUE); H <- as.numeric(u[, 1] < 0.5); W <- as.numeric(u[, 2] < ifelse(H == 1, 0.65, 0.15)); y <- as.numeric(u[, 3] < if (m == "A") ifelse(H == 1, h, w) else nt + e * W)
    a <- neurone(cbind(1, H), y); b <- neurone(cbind(1, H, W), y)
    dire("monde ", m, ", 1 007 personnes : hommes ", f(100 * mean(y[H == 1]), 1), " %, femmes ", f(100 * mean(y[H == 0]), 1), " % ; sexe seul ", f(a$b[2]), " (", f(a$e[2]), ") ; avec le travail : sexe ", f(b$b[2]), " (", f(b$e[2]), "), travail ", f(b$b[3]), " (", f(b$e[3]), ")")
  }
}

PARTIES <- list(partie1, partie2, partie3, partie4, partie5, partie6, partie7)
if (sys.nframe() == 0) {
  args <- commandArgs(trailingOnly = TRUE); choix <- if (length(args)) as.integer(args) else 1:7
  for (k in choix) { cat(sprintf("--- partie %d\n", k)); PARTIES[[k]]() }
}
