# ============================================================================================
#  Module 10, séance 10.5 — Le modèle vieillit
#  Une alarme qui additionne les surprises (Page, 1954) : son délai, ses fausses alertes, puis les prix d'Alger de 2011 à 2026
#  Partie 1 : nombres inventés ; 2 : tirages au hasard ; 3, 4, 6, 7 : prix d'Alger RÉELS ; 5 : surprises réelles, tirées au sort
#  Hicham Kebieche — Université de Béjaïa          R de base
#  Rscript tp_m10s05.R        toutes les parties (quelques secondes) ;   Rscript tp_m10s05.R 4    une seule partie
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
en_lignes <- function(v, n, p) matrix(v, n, p, byrow = TRUE)

# L'alarme : on additionne les surprises z, moins une marge ; jamais sous zéro ; elle sonne au-dessus du seuil, puis repart de zéro.
alarme <- function(z, seuil = 4, marge = 0.5) {
  S <- 0; debut <- 1; somme <- numeric(length(z)); d <- b <- integer(0)
  for (t in seq_along(z)) {
    S <- max(0, S + z[t] - marge); somme[t] <- S; if (S == 0) debut <- t + 1
    if (S > seuil) { d <- c(d, debut); b <- c(b, t); S <- 0; debut <- t + 1 }
  }
  list(somme = somme, debut = d, sonne = b)
}

# Les hausses des prix d'un mois à l'autre, en %, à Alger.
L <- read.csv("ipc_alger_2002_2026.csv"); PRIX <- L$indice; DATES <- L$date[-1]
H <- 100 * (PRIX[-1] / PRIX[-length(PRIX)] - 1); MOIS <- (seq_along(H) - 1) %% 12 + 1

# Le modèle gelé : la hausse moyenne de chaque mois de l'année, apprise jusqu'à « fin » ; puis les surprises de tous les mois.
geler <- function(fin = "2010-12") {
  n <- match(fin, DATES); m <- sapply(1:12, function(k) mean(H[1:n][MOIS[1:n] == k])); e <- H - m[MOIS]
  list(n = n, e = e, s = sqrt(sum(e[1:n]^2) / (n - 12)))
}

# Une moyenne et son erreur type, quand les périodes se chevauchent (Newey et West, m retards ; séance 10.4).
erreur_type <- function(d, m) {
  n <- length(d); x <- d - mean(d); v <- sum(x^2)
  for (k in 1:m) v <- v + 2 * (1 - k / (m + 1)) * sum(x[-(1:k)] * x[1:(n - k)])
  sqrt(v) / n
}

# Le niveau à ajouter au modèle gelé, au mois t, selon la façon de réapprendre.
niveau <- function(facon, e, A, n, t) {
  if (facon == "gelé") return(0)
  if (facon == "tout le passé") return(mean(e[1:t]))
  if (facon == "depuis l'alarme") { a <- A$debut[n + A$sonne <= t]; return(if (length(a)) mean(e[(n + max(a)):t]) else 0) }
  k <- as.integer(sub(" .*", "", facon)); mean(e[(t - k + 1):t])
}

# À la main : sept surprises, en écarts types. Marge 0.5, seuil 4.
partie1 <- function() {
  z <- c(0.2, 1.1, -0.4, 1.5, 1.9, 0.8, 2.2); A <- alarme(z)
  dire("surprises : ", ligne(z, 1)); dire("sommes    : ", ligne(A$somme, 1))
  dire("l'alarme sonne au mois ", A$sonne[1], " ; le changement aurait commencé au mois ", A$debut[1])
}

# 200 000 mois tirés au hasard : combien de temps entre deux fausses alertes ? Et quel délai quand tout monte d'un écart type ?
partie2 <- function() {
  z <- normales(uniformes(1050, 200000)); Z <- en_lignes(z[1:190000], 1000, 190)
  for (s in 2:6) dire("seuil ", s, " : une fausse alerte tous les ", f(200000 / length(alarme(z, s)$sonne), 0), " mois ; délai ", f(200000 / length(alarme(z + 1, s)$sonne), 1), " mois ; au moins une fausse alerte en 190 mois : ", f(100 * mean(apply(Z, 1, function(x) length(alarme(x, s)$sonne) > 0)), 0), " %")
  for (s in c(2, 2.75)) dire("un seul mois au-dessus de ", f(s), " : une fausse alerte tous les ", f(1 / mean(z > s), 0), " mois ; délai ", f(1 / mean(z + 1 > s), 1), " mois")
}

partie3 <- function() {
  G <- geler(); n <- G$n; e <- G$e; r <- e[1:n]
  dire("appris : ", DATES[1], " à ", DATES[n], ", ", n, " mois ; surveillé : ", DATES[n + 1], " à ", DATES[length(H)], ", ", length(H) - n, " mois")
  dire("surprises apprises : écart type ", f(G$s), " ; lien d'un mois à l'autre ", f(cor(r[-1], r[-n])), " ; la plus forte ", f(max(r) / G$s, 1), " écarts types")
  dire("surprise moyenne par année : ", paste(sapply(2011:2026, function(a) paste(a, f(mean(e[substr(DATES, 1, 4) == a])))), collapse = ", "))
}

# L'alarme sur les vrais prix ; à côté, la hausse des prix sur douze mois, le jour où elle sonne.
partie4 <- function() {
  G <- geler(); n <- G$n; e <- G$e; z <- e[-(1:n)] / G$s; A <- alarme(z)
  for (i in seq_along(A$sonne)) { a <- n + A$debut[i]; t <- n + A$sonne[i]; dire("alarme en ", DATES[t], " ; début estimé ", DATES[a], " (", t - a + 1, " mois) ; surprise moyenne ", f(mean(e[a:t])), " point par mois ; hausse des prix sur douze mois ", f(100 * (PRIX[t + 1] / PRIX[t - 11] - 1), 1), " %") }
  dire("mois au-dessus de 2 écarts types : ", paste(DATES[n + which(z > 2)], collapse = ", "))
}

# Un monde où rien ne change : 1 000 histoires de 190 mois, faites de surprises apprises, tirées au sort avec remise.
partie5 <- function() {
  G <- geler(); z <- G$e[floor(uniformes(1055, 190000) * G$n) + 1] / G$s; k <- apply(en_lignes(z, 1000, 190), 1, function(x) length(alarme(x)$sonne))
  dire("nombre d'alarmes en 190 mois sans changement : ", paste(sapply(0:3, function(j) paste0(j, " : ", f(100 * mean(k == j), 1), " %")), collapse = " ; "), " ; 4 ou plus : ", f(100 * mean(k >= 4), 1), " %")
}

# Que faire après l'alarme ? Prévoir la somme des h hausses qui viennent, avec cinq façons de réapprendre le niveau.
partie6 <- function() {
  G <- geler(); n <- G$n; e <- G$e; A <- alarme(e[-(1:n)] / G$s)
  for (h in c(3, 12)) {
    T <- n:(length(H) - h); vrai <- sapply(T, function(t) sum(e[(t + 1):(t + h)]))
    for (facon in c("gelé", "tout le passé", "60 derniers mois", "12 derniers mois", "depuis l'alarme")) {
      x <- vrai - h * sapply(T, function(t) niveau(facon, e, A, n, t)); if (facon == "gelé") g <- x; d <- x^2 - g^2
      dire(h, " mois, ", facon, " : ", length(x), " essais ; erreur moyenne ", f(mean(x)), " ; racine de l'erreur carrée ", f(sqrt(mean(x^2))), if (facon != "gelé") paste0(" ; écart au gelé / erreur type ", f(mean(d) / erreur_type(d, 2 * h), 1)))
    }
  }
}

# Nos deux choix, la date du gel et le seuil : changent-ils les alarmes ?
partie7 <- function() {
  F <- c("2010-12", "2010-12", "2010-12", "2006-12", "2008-12", "2011-12"); S <- c(3, 5, 6, 4, 4, 4)
  for (i in 1:6) { G <- geler(F[i]); dire("gelé en ", F[i], ", seuil ", S[i], " : ", paste(DATES[G$n + alarme(G$e[-(1:G$n)] / G$s, S[i])$sonne], collapse = ", ")) }
}

PARTIES <- list(partie1, partie2, partie3, partie4, partie5, partie6, partie7)
if (sys.nframe() == 0) {
  args <- commandArgs(trailingOnly = TRUE); choix <- if (length(args)) as.integer(args) else 1:7
  for (k in choix) { cat(sprintf("--- partie %d\n", k)); PARTIES[[k]]() }
}
