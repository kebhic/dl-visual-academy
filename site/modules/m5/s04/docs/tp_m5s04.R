# ============================================================================================
#  Module 5, séance 5.4 — Lire le ton d'une phrase
#  L'inflation monte-t-elle ou baisse-t-elle, selon le texte ? Un dictionnaire, puis un logit, sur des phrases étiquetées
#  Partie 1 : nombres inventés ; 2 à 7 : 1 616 phrases RÉELLES (rapports de la Banque d'Algérie) ; 300 étiquettes posées par une IA, sans contrôle humain
#  Hicham Kebieche — Université de Béjaïa          R de base
#  Rscript tp_m5s04.R        toutes les parties ;   Rscript tp_m5s04.R 3    une seule partie
# ============================================================================================
invisible(suppressWarnings(Sys.setlocale("LC_CTYPE", "C.UTF-8")))
f <- function(v, k = 2) sprintf(paste0("%.", k, "f"), ifelse(abs(v) < 0.5 * 10^-k, 0, v))
dire <- function(...) cat(..., "\n", sep = "")

# Générateur de Park et Miller : x <- 16807 x mod (2^31 - 1) ; dix valeurs jetées. Uniformes.
uniformes <- function(graine, n) {
  x <- graine; u <- numeric(n + 10)
  for (i in seq_len(n + 10)) { x <- (16807 * x) %% 2147483647; u[i] <- x / 2147483647 }
  u[-(1:10)]
}

# Les phrases : P (une ligne par phrase), MOTS (la liste de ses mots). Test : numéros 1 à 100 ; apprentissage : 101 à 300 ; 0 : sans étiquette.
CL <- c("hausse", "baisse", "autre")
P <- read.csv("phrases.csv", stringsAsFactors = FALSE)
L <- read.csv("mots_phrases.csv", encoding = "UTF-8", stringsAsFactors = FALSE)
MOTS <- split(L$mot, factor(L$id, levels = P$id))
TEST <- match(1:100, P$numero); APP <- match(101:300, P$numero); Y <- P$etiquette

# Le dictionnaire : trois listes de mots écrites à la main, avant tout calcul sur le test.
liste <- function(...) strsplit(paste(...), " ")[[1]]
MONTE <- liste("hausse hausses haussière augmentation augmenté accélération accélérée accéléré reprise repris regain",
               "progression progressé progresse accrue accrues accru envolée flambée poussée résurgence remontée rebond doublé")
BAISSE <- liste("baisse baissé baissière diminution diminué recul reculé ralentissement ralenti ralentie ralentit décélération",
                "décéléré désinflation déflation atténué atténuées moindres modération repli chute réduction régressé régresse contraction")
NEUTRE <- liste("objectif objectifs ciblage cible politique contribution contribue contribuent contribuant différentiel écart",
                "contenir maîtrise contrôle anticipations risque déterminants")

# Six traits par phrase : 1, nombre de mots de hausse, de baisse, mots neutres, chiffres en hausse, chiffres en baisse.
traits <- function(i) {
  m <- MOTS[[i]]
  c(1, sum(m %in% MONTE), sum(m %in% BAISSE), sum(m %in% NEUTRE), P$chiffres[i] == 1, P$chiffres[i] == -1)
}
TRAITS <- t(sapply(seq_along(MOTS), traits))
dictionnaire <- function(i) CL[ifelse(TRAITS[i, 2] > TRAITS[i, 3], 1, ifelse(TRAITS[i, 2] < TRAITS[i, 3], 2, 3))]

# Présence (1) ou absence (0) des mots de V. Vocabulaire : mots présents dans au moins trois phrases d'apprentissage.
vocabulaire <- function(i) { n <- table(unlist(MOTS[i])); sort(names(n)[n >= 3], method = "radix") }
presence <- function(i, V) {
  A <- matrix(0, length(i), length(V))
  for (k in seq_along(i)) A[k, match(intersect(MOTS[[i[k]]], V), V)] <- 1
  A
}
matrice <- function(i, sorte, V) {
  if (sorte == "traits") return(TRAITS[i, ])
  if (sorte == "mots") cbind(1, presence(i, V)) else cbind(TRAITS[i, ], presence(i, V))
}

# Logit pénalisé (ridge), méthode de Newton : on maximise ln L - lambda/2 * somme des b^2 (constante non pénalisée).
sigmoide <- function(x) 1 / (1 + exp(-x))
logit <- function(A, y, lambda) {
  b <- numeric(ncol(A)); D <- diag(c(1e-8, rep(lambda, ncol(A) - 1)))
  for (k in 1:25) {
    p <- sigmoide(as.vector(A %*% b))
    h <- solve(crossprod(A * sqrt(p * (1 - p))) + D, crossprod(A, y - p) - D %*% b)
    b <- b + as.vector(h); if (max(abs(h)) < 1e-9) break
  }
  b
}

# Trois logits, un par classe contre les deux autres ; on garde la classe la plus probable.
apprendre <- function(i, y, sorte, lambda) {
  V <- if (sorte == "traits") character(0) else vocabulaire(i)
  A <- matrice(i, sorte, V)
  list(V = V, sorte = sorte, B = sapply(CL, function(c) logit(A, as.numeric(y == c), lambda)))
}
predire <- function(m, i) CL[max.col(matrice(i, m$sorte, m$V) %*% m$B, ties.method = "first")]

# Validation croisée en dix parts, sur l'apprentissage seulement : part de bonnes réponses.
GRILLE <- c(0.1, 0.3, 1, 3, 10); SORTES <- c("mots", "traits", "ensemble"); MEMO <- new.env()
validation <- function(sorte, lambda) {
  k <- (0:199) %% 10
  mean(unlist(lapply(0:9, function(j) predire(apprendre(APP[k != j], Y[APP[k != j]], sorte, lambda), APP[k == j]) == Y[APP[k == j]])))
}
choix_lambda <- function(sorte) {
  n <- paste0("cv_", sorte)
  if (is.null(MEMO[[n]])) MEMO[[n]] <- sapply(GRILLE, function(l) validation(sorte, l))
  max(GRILLE[MEMO[[n]] >= max(MEMO[[n]]) - 1e-9])
}
modele <- function(sorte) {
  if (is.null(MEMO[[sorte]])) MEMO[[sorte]] <- apprendre(APP, Y[APP], sorte, choix_lambda(sorte))
  MEMO[[sorte]]
}

# Accord au-delà du hasard : kappa de Cohen. Intervalle de Wilson à 95 % pour une proportion.
kappa_ <- function(T) { T <- T / sum(T); o <- sum(diag(T)); e <- sum(rowSums(T) * colSums(T)); (o - e) / (1 - e) }
wilson <- function(k, n, z = 1.959964) {
  p <- k / n
  (p + z^2 / (2 * n) + c(-1, 1) * z * sqrt(p * (1 - p) / n + z^2 / (4 * n^2))) / (1 + z^2 / n)
}
croiser <- function(y, d) table(factor(y, CL), factor(d, CL))
compter <- function(v) paste(CL, v, collapse = ", ")

partie1 <- function() {
  T <- rbind(c(20, 2, 3), c(1, 22, 2), c(4, 6, 40))
  dire("accord ", f(sum(diag(T)) / sum(T)), " ; attendu au hasard ", f(sum(rowSums(T) * colSums(T)) / sum(T)^2, 3), " ; kappa ", f(kappa_(T), 3))
  s <- -1 + 1.5 * 2 - 1.2 * 1; dire("logit : score ", f(s, 1), " ; probabilité ", f(sigmoide(s), 3))
  dire("pénalité avec lambda = 1 : un coefficient de 1.5 coûte ", f(1.5^2 / 2, 3), " ; deux coefficients de 0.75 coûtent ", f(2 * 0.75^2 / 2, 3))
}

partie2 <- function() {
  dire(nrow(P), " phrases, ", length(unique(L$mot)), " mots différents ; ", sum(P$numero > 0), " phrases étiquetées")
  dire("apprentissage : ", compter(table(factor(Y[APP], CL)))); dire("test : ", compter(table(factor(Y[TEST], CL))))
  for (v in c(1, -1, 0)) {
    i <- APP[P$chiffres[APP] == v]
    dire("chiffres ", c("en baisse", "absents", "en hausse")[v + 2], " : ", length(i), " phrases d'apprentissage ; ", compter(table(factor(Y[i], CL))))
  }
  dire("vocabulaire : ", length(vocabulaire(APP)), " mots présents dans au moins trois phrases d'apprentissage")
}

partie3 <- function() {
  d <- dictionnaire(APP); T <- croiser(Y[APP], d)
  dire("dictionnaire, apprentissage : ", f(100 * mean(d == Y[APP]), 1), " % ; toujours « autre » : ", f(100 * mean(Y[APP] == "autre"), 1), " %")
  for (i in 1:3) dire("étiquette ", CL[i], " -> prédit ", compter(T[i, ]))
}

partie4 <- function() {
  for (s in SORTES) {
    l <- choix_lambda(s)
    dire(sprintf("%-8s", s), " : ", paste0("lambda ", GRILLE, " : ", f(100 * MEMO[[paste0("cv_", s)]], 1), " %", collapse = " ; "), " ; choisi : ", l)
  }
  m <- modele("mots")
  for (c in CL) {
    b <- round(m$B[-1, c], 9); o <- order(-b, m$V, method = "radix")[1:8]
    dire("mots qui annoncent ", c, " : ", paste0(m$V[o], " (", f(b[o]), ")", collapse = ", "))
  }
  B <- modele("traits")$B; noms <- c("constante", "mots de hausse", "mots de baisse", "mots neutres", "chiffres en hausse", "chiffres en baisse")
  for (c in CL) dire("traits, logit ", c, " : ", paste(noms, f(B[, c]), collapse = ", "))
}

# Le test : 100 phrases jamais utilisées par les modèles, regardées une seule fois.
partie5 <- function() {
  y <- Y[TEST]; e <- predire(modele("ensemble"), TEST)
  R <- list("toujours autre" = rep("autre", 100), "dictionnaire" = dictionnaire(TEST), "logit, mots" = predire(modele("mots"), TEST),
            "logit, traits" = predire(modele("traits"), TEST), "logit, ensemble" = e)
  for (n in names(R)) {
    k <- sum(R[[n]] == y); w <- 100 * wilson(k, 100); T <- croiser(y, R[[n]])
    dire(sprintf("%-15s", n), " : ", k, " sur 100 [", f(w[1], 0), " ; ", f(w[2], 0), "] ; kappa ", f(kappa_(T)), " ; retrouvées : ", paste(CL, diag(T), "sur", rowSums(T), collapse = ", "))
  }
  T <- croiser(y, e); for (i in 1:3) dire("ensemble, étiquette ", CL[i], " -> prédit ", compter(T[i, ]))
  for (n in c("dictionnaire", "logit, mots")) {
    a <- sum(e == y & R[[n]] != y); b <- sum(e != y & R[[n]] == y)
    dire("ensemble contre ", n, " : seul bon ", a, " fois contre ", b, " ; p = ", f(binom.test(a, a + b)$p.value, 3))
  }
}

# Le ton d'un rapport : part des phrases de hausse moins part des phrases de baisse, comparé à la variation de l'inflation d'Alger.
partie6 <- function() {
  q <- predire(modele("ensemble"), seq_len(nrow(P))); i <- P$numero > 0; q[i] <- Y[i]
  ton <- 100 * as.vector(tapply((q == "hausse") - (q == "baisse"), P$annee, mean))
  m <- colMeans(matrix(read.csv("ipc_alger_2002_2026.csv")$indice[1:276], 12)); x <- 100 * (m[-1] / m[-23] - 1); d <- diff(x)
  dire("2002 : ton ", f(ton[1], 0)); dire("2003 : ton ", f(ton[2], 0), ", inflation ", f(x[1], 1))
  for (t in 3:23) dire(2001 + t, " : ton ", f(ton[t], 0), ", inflation ", f(x[t - 1], 1), ", variation ", f(d[t - 2], 1))
  u <- ton[3:23]; g <- !(2004:2024 %in% c(2012, 2013))
  dire("corrélation du ton avec la variation de l'inflation : ", f(cor(u, d)), " ; avec son niveau : ", f(cor(u, x[-1])))
  dire("sans 2012 et 2013 : ", f(cor(u[g], d[g])), " ; avec la variation de l'année suivante : ", f(cor(u[-21], d[-1])))
  dire("ton au-dessus de sa médiane quand l'inflation monte, au-dessous ou égal quand elle baisse : ", sum((u > median(u)) == (d > 0)), " années sur 21")
}

# Et si des étiquettes d'apprentissage étaient fausses ? On en remplace une part, au hasard, par une autre classe ; vingt essais.
partie7 <- function(R = 20) {
  l <- choix_lambda("ensemble"); u <- array(uniformes(5402, 400 * R), c(200, 2, R)); c0 <- match(Y[APP], CL)
  for (p in c(0, 0.1, 0.2, 0.4)) {
    r <- sapply(1:R, function(k) {
      faux <- (c0 + (u[, 2, k] > 0.5)) %% 3 + 1
      y <- CL[ifelse(u[, 1, k] < p, faux, c0)]
      mean(predire(apprendre(APP, y, "ensemble", l), TEST) == Y[TEST])
    })
    dire(f(100 * p, 0), " % d'étiquettes fausses : ", f(100 * mean(r) + 1e-9, 1), " % de bonnes réponses au test (de ", f(100 * min(r), 0), " à ", f(100 * max(r), 0), ")")
  }
}

PARTIES <- list(partie1, partie2, partie3, partie4, partie5, partie6, partie7)
if (sys.nframe() == 0) {
  args <- commandArgs(trailingOnly = TRUE); choix <- if (length(args)) as.integer(args) else 1:7
  for (k in choix) { cat(sprintf("--- partie %d\n", k)); PARTIES[[k]]() }
}
