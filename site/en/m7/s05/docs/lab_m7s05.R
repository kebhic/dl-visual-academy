# ============================================================================================
#  Module 7, session 7.5 — Algeria at night
#  A beautiful picture is not a measurement; then the light of 69 wilayas (provinces), every year from 2012 to 2025, seen by a satellite
#  Part 1: made-up numbers; 2: REAL NASA picture; 3 to 7: REAL measurements (NASA Black Marble, computed per wilaya by data-dz)
#  Hicham Kebieche — University of Béjaïa          Base R
#  Rscript lab_m7s05.R        all parts (a few seconds);   Rscript lab_m7s05.R 4    one part only
# ============================================================================================
invisible(suppressWarnings(Sys.setlocale("LC_CTYPE", "C.UTF-8")))
f <- function(v, k = 2) sprintf(paste0("%.", k, "f"), ifelse(abs(v) < 0.5 * 10^-k, 0, v))
say <- function(...) cat(..., "\n", sep = "")
row <- function(v, k = 2) paste(f(v, k), collapse = " ")

# The contrast of a point: its value, minus the mean of its neighbours (at most r points away). At the edge, the last line is repeated.
contrast <- function(X, r = 2) {
  n <- nrow(X); p <- ncol(X); S <- matrix(0, n, p); clip <- function(i, m) pmin(pmax(i, 1), m)
  for (a in -r:r) for (b in -r:r) S <- S + X[clip(seq_len(n) + a, n), clip(seq_len(p) + b, p)]
  X - (S - X) / ((2 * r + 1)^2 - 1)
}

# The NASA picture, in three colours: one point every 10 km or so. "algeria" is 1 inside the country.
read_picture <- function() {
  L <- read.csv("night_algeria.csv"); n <- length(unique(L$latitude)); tab <- function(v) matrix(v, n, byrow = TRUE)
  list(red = tab(L$red), bright = tab(0.299 * L$red + 0.587 * L$green + 0.114 * L$blue), dz = tab(L$algeria) == 1, north = tab(L$latitude) > 34)
}

# The measurements: one row per wilaya, one column per year. POP: populated areas; EMPTY: areas without people (gas flares, isolated sites).
D <- read.csv("lights_wilayas.csv"); YEARS <- 2012:2025; NAME <- D$wilaya[D$year == 2012]
POP <- matrix(D$populated, 69); EMPTY <- matrix(D$empty, 69); rownames(POP) <- rownames(EMPTY) <- NAME; colnames(POP) <- colnames(EMPTY) <- YEARS

# A line and the standard error of its slope (robust: each wilaya has its own variance).
slope <- function(x, y) { b <- cov(x, y) / var(x); a <- mean(y) - b * mean(x); d <- x - mean(x); c(a, b, sqrt(sum(d^2 * (y - a - b * x)^2) * length(x) / (length(x) - 2)) / sum(d^2)) }

# By hand: a town on dark sand, then bright sand; and the total light of three cells.
part1 <- function() {
  V <- matrix(40, 3, 3); V[2, 2] <- 90; S <- matrix(90, 3, 3)
  say("town: point ", V[2, 2], ", neighbours ", V[1, 1], ", contrast ", f(contrast(V, 1)[2, 2], 0), "; bright sand: point ", S[2, 2], ", neighbours ", S[1, 1], ", contrast ", f(contrast(S, 1)[2, 2], 0))
  r <- c(25, 4, 0.5); say("light of three cells of 0.2 km2: ", row(r * 0.2, 1), "; total ", f(sum(r * 0.2), 1), "; lit area ", f(0.2 * sum(r >= 1), 1), " km2")
}

# The picture: where is the brightness? And where are the lights, if we look for points redder than their neighbours?
part2 <- function() {
  I <- read_picture(); N <- I$dz & I$north; S <- I$dz & !I$north; say(nrow(I$red), " x ", ncol(I$red), " points, ", sum(I$dz), " of them in Algeria; north (above 34 degrees): ", f(100 * sum(N) / sum(I$dz), 1), "% of the area")
  say("mean brightness: north ", f(mean(I$bright[N]), 1), ", south ", f(mean(I$bright[S]), 1), "; share of total brightness in the south: ", f(100 * sum(I$bright[S]) / sum(I$bright[I$dz]), 1), "%")
  K <- contrast(I$red); for (t in c(10, 20, 30)) say("red contrast above ", t, ": ", sum(I$dz & K > t), " points, ", f(100 * sum(N & K > t) / sum(I$dz & K > t), 0), "% of them in the north")
}

# The whole country, year by year.
part3 <- function() {
  h <- colSums(POP); v <- colSums(EMPTY); g <- 100 * (h[-1] / h[-14] - 1)
  say("populated areas, thousands: ", row(h / 1000, 1)); say("areas without people, thousands: ", row(v / 1000, 1)); say("yearly growth of populated areas, %: ", row(g, 1))
  say("2012 to 2025: populated areas ", f(100 * (h[14] / h[1] - 1), 1), "%, that is ", f(100 * ((h[14] / h[1])^(1 / 13) - 1), 1), "% a year; areas without people ", f(100 * (v[14] / v[1] - 1), 1), "%")
}

# The wilayas in 2025: the ranking, the concentration, and Béjaïa.
part4 <- function() {
  x <- POP[, 14]; o <- order(-x); say("populated areas, the top ten: ", paste(NAME[o[1:10]], f(100 * x[o[1:10]] / sum(x), 1), collapse = ", ")); say("share of the top ten: ", f(100 * sum(x[o[1:10]]) / sum(x), 1), "%, against ", f(100 * sum(sort(POP[, 1], decreasing = TRUE)[1:10]) / sum(POP[, 1]), 1), "% in 2012")
  b <- "Béjaïa"; say(b, ": rank ", rank(-x)[[b]], " in 2025, ", rank(-POP[, 1])[[b]], " in 2012; growth ", f(100 * (POP[b, 14] / POP[b, 1] - 1), 0), "%")
  y <- x + EMPTY[, 14]; o <- order(-y); say("with the areas without people, the top five: ", paste(NAME[o[1:5]], f(100 * y[o[1:5]] / sum(y), 1), collapse = ", "))
}

# The light without people: where is it?
part5 <- function() {
  v <- EMPTY[, 14]; o <- order(-v); say("share of the country's light: ", f(100 * sum(EMPTY[, 1]) / sum(POP[, 1] + EMPTY[, 1]), 1), "% in 2012, ", f(100 * sum(v) / sum(POP[, 14] + v), 1), "% in 2025"); say("the top five wilayas: ", paste(NAME[o[1:5]], f(100 * v[o[1:5]] / sum(v), 1), collapse = ", "))
  w <- c("Ouargla", "Illizi"); say("Ouargla and Illizi: ", f(100 * sum(v[w]) / sum(v), 1), "% in 2025, ", f(100 * sum(EMPTY[w, 1]) / sum(EMPTY[, 1]), 1), "% in 2012"); for (n in w) say(n, ", areas without people, thousands: ", row(EMPTY[n, ] / 1000, 1))
}

# Do the dark wilayas catch up? Mean yearly growth against starting light, in logarithms.
part6 <- function() {
  x <- log(POP[, 1]); y <- 100 * (log(POP[, 14]) - x) / 13; q <- POP[, 14] / POP[, 1]; o <- order(-q)
  say("light multiplied by: ", paste(NAME[o[1:4]], f(q[o[1:4]], 1), collapse = ", "), " ... ", paste(NAME[o[66:69]], f(q[o[66:69]], 1), collapse = ", "))
  b <- slope(x, y); say("growth on the log of 2012 light: constant ", f(b[1]), ", slope ", f(b[2]), "; standard error ", f(b[3]), "; R2 ", f(cor(x, y)^2)); say("twice the light at the start: ", f(b[2] * log(2)), " point of growth a year")
  z <- 100 * (log(POP[, 14]) - log(POP[, 2])) / 12; b <- slope(x, z); say("start 2012, growth measured from 2013 to 2025: slope ", f(b[2]), ", standard error ", f(b[3])); k <- !(NAME %in% c("Ouargla", "Illizi")); b <- slope(x[k], y[k]); say("without Ouargla and Illizi: slope ", f(b[2]), ", standard error ", f(b[3]))
  say("standard deviation of log light: ", f(sd(x)), " in 2012, ", f(sd(log(POP[, 14]))), " in 2025")
}

# Forecast the light of a wilaya one year ahead, from 2018 to 2025. Error in % (difference of logarithms).
part7 <- function() {
  L <- log(POP); E <- NULL
  for (t in 7:14) { g <- L[, 2:(t - 1)] - L[, 1:(t - 2)]; s <- rowMeans(g); m <- mean(g); E <- rbind(E, cbind(t, 100 * abs(L[, t] - (L[, t - 1] + cbind(0, s, m, (s + m) / 2))))) }
  methods <- c("same as last year", "its own past growth", "the past growth of all", "mean of the two"); A <- sapply(2:5, function(j) tapply(E[, j], E[, 1], mean))
  for (j in 1:4) { d <- A[, j] - A[, 1]; say(methods[j], ": mean error ", f(mean(A[, j])), "%", if (j > 1) paste0("; gap ", f(mean(d)), ", standard error by year ", f(sd(d) / sqrt(8)))) }
  say("error by year, same as last year: ", row(A[, 1], 1))
}

PARTS <- list(part1, part2, part3, part4, part5, part6, part7)
if (sys.nframe() == 0) {
  args <- commandArgs(trailingOnly = TRUE); chosen <- if (length(args)) as.integer(args) else 1:7
  for (k in chosen) { cat(sprintf("--- part %d\n", k)); PARTS[[k]]() }
}
