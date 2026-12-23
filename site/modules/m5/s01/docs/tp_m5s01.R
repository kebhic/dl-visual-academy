# ============================================================================================
#  Module 5, séance 5.1 — Du rapport au tableau
#  Comment un texte devient-il des nombres ? Nettoyer, découper, compter ; la loi de Zipf ; des rapports qui se ressemblent
#  Parties 1 et 2 : textes inventés ; 3 à 7 : comptages RÉELS dans les 23 rapports annuels de la Banque d'Algérie (2002 à 2024)
#  Hicham Kebieche — Université de Béjaïa          R de base
#  Rscript tp_m5s01.R        toutes les parties ;   Rscript tp_m5s01.R 5    une seule partie
# ============================================================================================
invisible(suppressWarnings(Sys.setlocale("LC_CTYPE", "C.UTF-8")))
f <- function(v, k = 2) sprintf(paste0("%.", k, "f"), ifelse(abs(v) < 0.5 * 10^-k, 0, v))
dire <- function(...) cat(..., "\n", sep = "")

# Du texte aux mots : quatre règles, dans l'ordre. Un mot est une suite d'au moins deux lettres. \ufb01 et \ufb02 : les ligatures « fi » et « fl », un seul caractère.
LETTRES <- "a-zà-öø-ÿœ"
ligatures <- function(t) gsub("\ufb02", "fl", gsub("\ufb01", "fi", t))
cesures <- function(t) gsub(paste0("([", LETTRES, "])-\\s*\n\\s*([", LETTRES, "])"), "\\1\\2", t, perl = TRUE)
mots <- function(t) regmatches(t, gregexpr(paste0("[", LETTRES, "]{2,}"), t, perl = TRUE))[[1]]

# La matrice documents-termes : une ligne par document, une colonne par mot, le nombre d'occurrences dans chaque case.
matrice <- function(D) { v <- sort(unique(unlist(D)), method = "radix"); X <- t(sapply(D, function(d) sapply(v, function(w) sum(d == w)))); colnames(X) <- v; X }

# Similarité de deux lignes : le cosinus de leur angle ; 1 = mêmes proportions, 0 = aucun mot commun.
cosinus <- function(X) { S <- X %*% t(X); d <- sqrt(diag(S)); S / outer(d, d) }

# Moindres carrés sur les logarithmes : pente et constante de ln y = c + b ln x.
loglog <- function(x, y) { x <- log(x); y <- log(y); b <- sum((x - mean(x)) * (y - mean(y))) / sum((x - mean(x))^2); c(b, mean(y) - b * mean(x)) }

# La matrice réelle, rangée par cases non nulles ; tot : fréquence de chaque mot dans tout le corpus ; W : mots par rapport.
M <- read.csv("matrice_rapports.csv", encoding = "UTF-8", stringsAsFactors = FALSE); AN <- 2002:2024
VOC <- unique(M$mot); X <- matrix(0, 23, length(VOC)); X[cbind(M$annee - 2001, match(M$mot, VOC))] <- M$n; tot <- colSums(X); W <- rowSums(X)
RANG <- order(-tot, VOC, method = "radix")

partie1 <- function() {
  t <- paste0(paste(readLines("texte_brut.txt", encoding = "UTF-8"), collapse = "\n"), "\n"); montre <- function(nom, t) { m <- mots(t); dire(nom, " : ", length(m), " mots ; « inflation » : ", sum(m == "inflation"), " ; « alimentaires » : ", sum(m == "alimentaires")) }
  montre("texte brut           ", t); t <- ligatures(t); montre("+ ligatures séparées ", t); t <- cesures(t); montre("+ césures recollées  ", t); t <- tolower(t); montre("+ minuscules         ", t); dire(paste(mots(t), collapse = " | "))
}

partie2 <- function() {
  D <- list(c("inflation", "monte", "inflation", "prix"), c("pétrole", "prix", "baisse", "prix"), c("crédit", "prix", "inflation", "monte")); A <- matrice(D); dire("mots    : ", paste(colnames(A), collapse = " "))
  for (i in 1:3) dire("texte ", i, " : ", paste(A[i, ], collapse = " ")); S <- cosinus(A); dire("cosinus : textes 1 et 2 ", f(S[1, 2], 3), " ; 1 et 3 ", f(S[1, 3], 3), " ; 2 et 3 ", f(S[2, 3], 3))
  dire("Zipf, fréquences 100, 50, 25 aux rangs 1, 2, 4 : pente ", f(loglog(c(1, 2, 4), c(100, 50, 25))[1])); dire("Heaps, 50 puis 65 mots différents quand le texte double : exposant ", f(log(65 / 50) / log(2)))
}

# La matrice réelle : sa taille, ses zéros, et ce que l'on perd en écartant les mots rares.
partie3 <- function() {
  dire("23 rapports, ", length(VOC), " mots différents, ", sum(W), " mots lus ; cases nulles : ", f(100 * mean(X == 0), 1), " %")
  dire("mots vus une seule fois : ", sum(tot == 1), " (", f(100 * mean(tot == 1), 1), " % du vocabulaire, ", f(100 * sum(tot == 1) / sum(tot)), " % du texte)")
  for (s in c(2, 5, 20, 100)) dire("mots vus au moins ", s, " fois : ", sum(tot >= s), " mots, ", f(100 * sum(tot[tot >= s]) / sum(tot), 1), " % du texte"); dire("mots présents dans les 23 rapports : ", sum(colSums(X > 0) == 23))
}

# La loi de Zipf : la fréquence est à peu près inversement proportionnelle au rang.
partie4 <- function() {
  y <- tot[RANG]; for (k in c(1, 10, 100, 1000, 5000)) dire("rang ", k, " : « ", VOC[RANG[k]], " », ", y[k], " fois ; rang x fréquence = ", k * y[k])
  for (p in list(c(1, 100), c(100, 1000), c(1000, 5000), c(1, length(y)))) { r <- p[1]:p[2]; dire("rangs ", p[1], " à ", p[2], " : pente ", f(loglog(r, y[r])[1])) }
  for (k in c(10, 100, 1000)) dire("les ", k, " premiers mots : ", f(100 * sum(y[1:k]) / sum(y), 1), " % du texte")
}

# L'effet de chaque règle, mesuré sur les PDF ; puis les accents : que se passe-t-il si on les enlève tous ?
partie5 <- function() {
  E <- read.csv("effets_regles.csv", encoding = "UTF-8", stringsAsFactors = FALSE); for (i in 1:nrow(E)) dire(E$regle[i], " : ", E$mots[i], " mots, ", E$vocabulaire[i], " différents, « inflation » ", E$inflation[i])
  s <- chartr("àâäáãåçéèêëíìîïñóòôöõúùûüýÿ", "aaaaaaceeeeiiiinooooouuuuyy", gsub("æ", "ae", gsub("œ", "oe", VOC))); n <- table(s); dire("sans accents : ", length(n), " mots différents ; ", sum(n > 1), " formes réunissent plusieurs mots")
  g <- function(w) if (w %in% VOC) tot[match(w, VOC)] else 0; for (p in list(c("etat", "état"), c("evolution", "évolution"), c("systeme", "système"), c("ou", "où"), c("des", "dès"), c("marche", "marché"))) dire(p[1], " ", g(p[1]), " ; ", p[2], " ", g(p[2]))
}

# La loi de Heaps : le vocabulaire continue de grandir, de plus en plus lentement.
partie6 <- function() {
  G <- read.csv("croissance.csv"); b <- loglog(G$mots_lus, G$vocabulaire); for (n in as.integer(c(10000, 100000, 400000, 770000))) dire(n, " mots lus : ", G$vocabulaire[G$mots_lus == n], " mots différents ; loi de Heaps : ", f(exp(b[2]) * n^b[1], 0))
  dire("exposant ", f(b[1]), " : doubler le texte multiplie le vocabulaire par ", f(2^b[1])); m <- G$mots_lus > 389643; d <- loglog(G$mots_lus[m], G$vocabulaire[m]); dire("seconde moitié seule : exposant ", f(d[1]))
}

# Des rapports qui se ressemblent : cosinus sur les comptages bruts, puis sur les tf-idf (séance 5.2).
partie7 <- function() {
  A <- cosinus(X); B <- cosinus(X / W * rep(log(23 / colSums(X > 0)), each = 23)); v <- sapply(1:22, function(i) B[i, i + 1]); h <- row(A) < col(A)
  dire("comptages bruts : de ", f(min(A[h])), " à ", f(max(A[h])), " ; tf-idf : de ", f(min(B[h])), " à ", f(max(B[h]))); dire("tf-idf, année et année suivante : ", paste0(AN[1:22], "-", substr(AN[2:23], 3, 4), " ", f(v), collapse = ", "))
  g <- list(1:13, 14:17, 18:23); n <- c("2002-2014", "2015-2018", "2019-2024"); for (i in 1:3) for (j in i:3) { S <- B[g[[i]], g[[j]]]; dire(n[i], " et ", n[j], " : similarité moyenne ", f(if (i == j) (sum(S) - nrow(S)) / (nrow(S)^2 - nrow(S)) else mean(S))) }
}

PARTIES <- list(partie1, partie2, partie3, partie4, partie5, partie6, partie7)
if (sys.nframe() == 0) {
  args <- commandArgs(trailingOnly = TRUE); choix <- if (length(args)) as.integer(args) else 1:7
  for (k in choix) { cat(sprintf("--- partie %d\n", k)); PARTIES[[k]]() }
}
