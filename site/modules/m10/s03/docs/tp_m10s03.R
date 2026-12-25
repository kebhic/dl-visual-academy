# ============================================================================================
#  Module 10, séance 10.3 — Pour qui se trompe-t-il ?
#  Un score de crédit bon en moyenne : ses erreurs selon la situation familiale et l'âge, trois idées de l'équité, et leur contradiction
#  Partie 1 : nombres inventés ; 2 à 5 et 7 : crédits RÉELS (pays et date non documentés) ; 6 : crédits réels, réponses en partie FAUSSÉES par nous
#  Hicham Kebieche — Université de Béjaïa          R de base
#  Rscript tp_m10s03.R        toutes les parties (quelques secondes) ;   Rscript tp_m10s03.R 3    une seule partie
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

# Les crédits de la séance 6.5, dans un ordre tiré au sort : quinze variables, le défaut de paiement, la situation familiale.
credits <- function(graine = 6500) {
  C <- read.csv("credit.csv"); nombre <- function(k) { v <- C[[k]]; s <- sort(v); ifelse(is.na(v), s[(length(s) - 1) %/% 2 + 1], v) }; oui <- function(k, w) as.numeric(C[[k]] == w)
  X <- cbind(nombre("seniority"), nombre("time"), nombre("age"), nombre("expenses"), nombre("income"), as.numeric(is.na(C$income)), log(1 + nombre("assets")), log(1 + nombre("debt")),
             nombre("amount"), nombre("amount") / nombre("price"), oui("records", "yes"), oui("job", "fixed"), oui("job", "partime"), oui("home", "owner"), oui("marital", "married")); X[is.na(X)] <- 0
  o <- order(uniformes(graine, nrow(C))); famille <- ifelse(C$marital %in% "single", "célibataire", ifelse(C$marital %in% "married", "marié", "autre"))
  list(X = X[o, ], y = (C$status == "bad")[o], g = famille[o])
}

# Réduire : moyenne 0 et écart type 1, mesurés sur A.
reduire <- function(A, B) { m <- colMeans(A); s <- sqrt(colMeans(sweep(A, 2, m)^2)); sweep(sweep(B, 2, m), 2, s, "/") }

# Le logit ; « prudence » : une pénalité qui empêche les coefficients de grandir (séance 2.4). Presque nulle par défaut.
logit <- function(X, y, prudence = 0.01) {
  G <- cbind(1, X); w <- numeric(ncol(G)); K <- diag(c(1e-6, rep(prudence, ncol(X))))
  for (i in 1:40) { p <- as.vector(1 / (1 + exp(-G %*% w))); w <- w + as.vector(solve(crossprod(G * (p * (1 - p)), G) + K, crossprod(G, y - p) - K %*% w)) }
  w
}
chance <- function(w, X) as.vector(1 / (1 + exp(-(w[1] + X %*% w[-1]))))

# L'aire (séance 9.2) : un mauvais payeur a-t-il un score plus haut qu'un bon ?
aire <- function(s, y) { b <- sort(s[!y]); mean(findInterval(s[y], b, left.open = TRUE) + findInterval(s[y], b)) / (2 * length(b)) }

D <- credits(); X <- D$X; MAUVAIS <- D$y; FAMILLE <- D$g
APP <- 1:3200; EXA <- 3201:nrow(X)  # 3 200 dossiers pour apprendre, 1 254 pour l'examen
SEUIL <- 0.3  # on refuse au-dessus : un bon client perdu coûte 3, un crédit impayé coûte 7 ; 3 / (3 + 7) = 0.3

# Apprendre un score avec certaines variables, puis donner la chance de défaut de chaque dossier.
score <- function(X, y, colonnes = 1:15, appris = APP) { Z <- X[, colonnes]; Z <- reduire(Z[appris, ], Z); chance(logit(Z[appris, ], y[appris] * 1), Z) }

# Le bilan d'un groupe : p, chances annoncées ; y, vrais mauvais payeurs ; r, dossiers refusés. Tout est en %.
bilan <- function(p, y, r) 100 * c(mauvais = mean(y), annonce = mean(p), refus = mean(r), bons = mean(r[!y]), reperes = mean(r[y]), sens = mean(y[r]))
montrer <- function(nom, p, y, r) { b <- f(bilan(p, y, r), 1); dire(nom, " : ", length(y), " dossiers, ", b[1], " % de mauvais payeurs ; refusés ", b[3], " % ; bons payeurs refusés ", b[4], " % ; mauvais repérés ", b[5], " %") }

# L'écart entre deux groupes, pour les bons payeurs refusés, et son erreur type.
ecart <- function(r, y, g, h) { a <- r[g & !y]; b <- r[h & !y]; v <- function(u) mean(u) * (1 - mean(u)) / length(u); 100 * c(mean(a) - mean(b), sqrt(v(a) + v(b))) }
cout <- function(r, y) 100 * (3 * sum(r & !y) + 7 * sum(!r & y)) / length(y)

# Le plus petit seuil qui refuse au plus la part voulue (en %) des scores p.
seuil_pour <- function(p, part) sort(p, decreasing = TRUE)[floor(length(p) * part / 100) + 1]

partie1 <- function() for (m in c(20, 40)) {
  reperes <- 0.75 * m; refuses <- reperes / 0.6
  dire("groupe ", if (m == 20) "A" else "B", ", ", m, " mauvais payeurs sur 100 : repérés ", f(reperes, 0), ", refusés ", f(refuses, 0), ", bons payeurs refusés ", f(refuses - reperes, 0), " sur ", 100 - m, " = ", f(100 * (refuses - reperes) / (100 - m), 1), " %")
}

# Le même score, le même seuil : qui est refusé ?
partie2 <- function() {
  p <- score(X, MAUVAIS)[EXA]; y <- MAUVAIS[EXA]; g <- FAMILLE[EXA]; r <- p > SEUIL; dire("aire ", f(aire(p, y), 3), " ; ", f(100 * mean(r), 1), " % de refus")
  for (n in c("célibataire", "marié", "autre")) montrer(n, p[g == n], y[g == n], r[g == n])
  for (n in c("célibataire", "autre")) { e <- f(ecart(r, y, g == n, g == "marié"), 1); dire("bons payeurs refusés, écart ", n, " - marié : ", e[1], " points, erreur type ", e[2]) }
}

partie3 <- function() {
  p <- score(X, MAUVAIS)[EXA]; y <- MAUVAIS[EXA]; a <- X[EXA, 3]; r <- p > SEUIL; G <- list("30 ans ou moins" = a <= 30, "31 à 45 ans" = a > 30 & a <= 45, "plus de 45 ans" = a > 45)
  for (nom in names(G)) montrer(nom, p[G[[nom]]], y[G[[nom]]], r[G[[nom]]])
  e <- f(ecart(r, y, a <= 30, a > 45), 1); dire("bons payeurs refusés, écart entre les plus jeunes et les plus âgés : ", e[1], " points, erreur type ", e[2])
}

# Le score veut-il dire la même chose dans les deux groupes ? Et si l'on cache l'âge et la situation familiale ?
partie4 <- function() {
  y <- MAUVAIS[EXA]; g <- FAMILLE[EXA]; sans <- setdiff(1:15, c(3, 15)); p <- score(X, MAUVAIS)[EXA]; q <- score(X, MAUVAIS, sans)[EXA]; b <- c(0, 0.15, 0.3, 0.5, 1)
  for (i in 1:4) {
    t <- lapply(c("célibataire", "marié"), function(n) y[g == n & p > b[i] & p <= b[i + 1]])
    dire("chance annoncée de ", f(100 * b[i], 0), " à ", f(100 * b[i + 1], 0), " % ; vrais mauvais payeurs : célibataires ", f(100 * mean(t[[1]]), 0), " % (", length(t[[1]]), "), mariés ", f(100 * mean(t[[2]]), 0), " % (", length(t[[2]]), ")")
  }
  dire("sans l'âge ni la situation familiale : aire ", f(aire(q, y), 3), " au lieu de ", f(aire(p, y), 3))
  for (n in c("célibataire", "marié")) montrer(paste0("   ", n), q[g == n], y[g == n], q[g == n] > SEUIL)
  dire("deviner qui est célibataire avec les autres variables : aire ", f(aire(score(X, FAMILLE == "célibataire", sans)[EXA], g == "célibataire")))
}

# Changer le seuil des célibataires, choisi sur les dossiers appris, pour obtenir deux sortes d'égalité.
partie5 <- function() {
  P <- score(X, MAUVAIS); pa <- P[APP]; ya <- MAUVAIS[APP]; p <- P[EXA]; y <- MAUVAIS[EXA]; g <- FAMILLE[EXA]; c <- FAMILLE[APP] == "célibataire"; m <- FAMILLE[APP] == "marié"
  S <- list("même seuil" = SEUIL, "autant de refus" = seuil_pour(pa[c], 100 * mean(pa[m] > SEUIL)), "autant de bons payeurs refusés" = seuil_pour(pa[c & !ya], 100 * mean(pa[m & !ya] > SEUIL)))
  for (nom in names(S)) {
    r <- p > ifelse(g == "célibataire", S[[nom]], SEUIL); b <- sapply(c("célibataire", "marié"), function(n) f(bilan(p[g == n], y[g == n], r[g == n]), 0)); rownames(b) <- c("mauvais", "annonce", "refus", "bons", "reperes", "sens")
    et <- function(k) paste(b[k, 1], "et", b[k, 2]); dire(nom, " (seuil ", f(S[[nom]]), ") : refus ", et("refus"), " % ; bons refusés ", et("bons"), " % ; mauvais parmi les refusés ", et("sens"), " % ; coût ", f(cout(r, y), 1))
  }
}

# Un passé injuste : nous notons « mauvais » 20 % des bons payeurs célibataires, puis nous laissons le modèle apprendre et s'examiner.
partie6 <- function() {
  c <- FAMILLE == "célibataire"; note <- MAUVAIS | (c & !MAUVAIS & uniformes(985001, nrow(X)) < 0.2); p <- score(X, MAUVAIS)[EXA]; q <- score(X, note)[EXA]; y <- MAUVAIS[EXA]; z <- note[EXA]; c <- c[EXA]; k <- function(v) f(100 * mean(v), 1)
  dire("célibataires : ", k(y[c]), " % de vrais mauvais payeurs, ", k(z[c]), " % notés mauvais ; chance moyenne annoncée ", k(q[c]), " %"); h <- function(v) f(100 * mean(v > SEUIL), 0)
  dire("examen avec les notes faussées : aire ", f(aire(q, z), 3), " ; bons payeurs « notés » refusés ", h(q[c & !z]), " %")
  dire("vrais bons payeurs célibataires refusés : ", h(p[c & !y]), " % avec un passé juste, ", h(q[c & !y]), " % avec un passé injuste")
}

# Vingt partages différents : l'écart est-il une chance ?
partie7 <- function() {
  v <- sapply(0:19, function(i) { D <- credits(986000 + 31 * i); p <- score(D$X, D$y)[EXA]; y <- D$y[EXA]; g <- D$g[EXA]; k <- function(n) aire(p[g == n], y[g == n]); c(ecart(p > SEUIL, y, g == "célibataire", g == "marié")[1], k("célibataire"), k("marié")) })
  dire("écart célibataire - marié, bons payeurs refusés : moyenne ", f(mean(v[1, ]), 1), " points ; de ", f(min(v[1, ]), 1), " à ", f(max(v[1, ]), 1))
  dire("aire moyenne : célibataires ", f(mean(v[2, ]), 3), ", mariés ", f(mean(v[3, ]), 3), " ; mieux classés chez les mariés ", sum(v[3, ] > v[2, ]), " fois sur 20")
}

PARTIES <- list(partie1, partie2, partie3, partie4, partie5, partie6, partie7)
if (sys.nframe() == 0) {
  args <- commandArgs(trailingOnly = TRUE); choix <- if (length(args)) as.integer(args) else 1:7
  for (k in choix) { cat(sprintf("--- partie %d\n", k)); PARTIES[[k]]() }
}
