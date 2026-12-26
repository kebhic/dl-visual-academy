# ============================================================================================
#  Module 7, session 7.6 — Does light measure activity?
#  Night light, compared with GDP, electricity, burnt gas and people
#  Part 1: made-up numbers; 2 to 7: REAL data (NASA and data-dz, World Bank, Ember, Global Carbon Budget, WorldPop, 2008 census)
#  Hicham Kebieche — University of Béjaïa          Base R, no library
#  Rscript lab_m7s06.R        all parts (one second);   Rscript lab_m7s06.R 5    one part only
# ============================================================================================
invisible(suppressWarnings(Sys.setlocale("LC_CTYPE", "C.UTF-8")))
f <- function(v, k = 2) sprintf(paste0("%.", k, "f"), ifelse(abs(v) < 0.5 * 10^-k, 0, v))
say <- function(...) cat(..., "\n", sep = "")
row <- function(v, k = 2) paste(f(v, k), collapse = " ")

# The data: LIT and EMPTY (light of the 69 wilayas, populated areas and areas without people), P (the country, by year), W (the people).
D <- read.csv("lights_wilayas.csv"); P <- read.csv("country.csv"); W <- read.csv("people.csv"); NAME <- W$wilaya
LIT <- matrix(D$populated, 69); EMPTY <- matrix(D$empty, 69); LIGHT <- colSums(LIT) / 1000

# Yearly growth, in % (difference of logarithms); and the 95% interval of a correlation (Fisher's formula).
growth <- function(x) 100 * diff(log(x))
interval <- function(r, n) tanh(atanh(r) + c(-1.96, 1.96) / sqrt(n - 3))
corr <- function(name, x, y) { r <- cor(x, y); say(name, ": correlation ", f(r), "; interval ", paste(f(interval(r, length(x))), collapse = " to "), " (", length(x), " points)") }

# A line: constant, slope, robust standard error of the slope, R2.
line <- function(x, y) {
  d <- x - mean(x); b <- sum(d * y) / sum(d^2); a <- mean(y) - b * mean(x); n <- length(x)
  c(a, b, sqrt(sum(d^2 * (y - a - b * x)^2) * n / (n - 2)) / sum(d^2), cor(x, y)^2)
}

# By hand: a correlation of three points; then two noisy measurements of the same growth, and their best mean.
part1 <- function() {
  g <- c(1, 2, 3); l <- c(2, 3, 7); say("GDP 1 2 3, light 2 3 7: sum of products ", f(sum((g - 2) * (l - 4)), 0), ", correlation ", f(cor(g, l), 3), ", slope ", f(line(g, l)[2], 1))
  v <- c(1, 4); w <- (1 / v) / sum(1 / v); say("two measurements, 3 and 5, with variances 1 and 4: weights ", row(w, 1), "; mean ", f(sum(w * c(3, 5)), 1), "; variance ", f(sum(w^2 * v), 1))
}

# Levels: everything that rises looks alike.
part2 <- function() {
  l <- log(LIGHT); g <- log(P$gdp); e <- log(P$electricity); k <- !is.na(e)
  say("light and GDP: ", f(cor(l, g), 3), "; light and electricity: ", f(cor(l[k], e[k]), 3), "; light and the number of the year: ", f(cor(l, P$year), 3))
  say("2012 to 2025: light ", f(100 * (LIGHT[14] / LIGHT[1] - 1), 1), "%, GDP ", f(100 * (P$gdp[14] / P$gdp[1] - 1), 1), "%; ratio of the growths ", f((l[14] - l[1]) / (g[14] - g[1])))
}

# Growth: are the good years of one the good years of the other?
part3 <- function() {
  l <- growth(LIGHT); g <- growth(P$gdp); e <- growth(P$electricity); k <- !is.na(e); s <- P$year[-1] != 2020
  say("light: ", row(l, 1)); say("GDP: ", row(g, 1)); say("electricity, up to 2024: ", row(e[k], 1))
  corr("light and GDP", l, g); corr("light and GDP, without 2020", l[s], g[s]); corr("light and electricity", l[k], e[k]); corr("electricity and GDP", e[k], g[k])
  b <- line(g, l); say("one more point of GDP: ", f(b[2]), " point of light (standard error ", f(b[3]), "); R2 ", f(b[4]))
}

# Burnt gas: does the light without people follow the emissions of the flares?
part4 <- function() {
  v <- colSums(EMPTY) / 1000; t <- P$flaring
  say("light without people: ", row(v, 1)); say("CO2 from flares, million tonnes: ", row(t, 1))
  corr("levels", log(v), log(t)); corr("growth", growth(v), growth(t))
}

# The wilayas: does light follow people? In 2025 with WorldPop; in 2012 with the 2008 census, on the 48 former wilayas.
part5 <- function() {
  y <- log(LIT[, 14]); x <- log(W$population_2025); b <- line(x, y); q <- exp(y - b[1] - b[2] * x); o <- order(-q)
  say("69 wilayas, 2025: ten times more people, light multiplied by ", f(10^b[2], 1), "; slope ", f(b[2]), " (standard error ", f(b[3]), "); R2 ", f(b[4]))
  s <- !NAME %in% c("Ouargla", "Illizi"); b <- line(x[s], y[s]); say("without Ouargla and Illizi: slope ", f(b[2]), " (standard error ", f(b[3]), "); R2 ", f(b[4]))
  say("observed light / expected light: ", paste(NAME[o[1:4]], f(q[o[1:4]], 1), collapse = ", "), " ... ", paste(NAME[o[66:69]], f(q[o[66:69]], 1), collapse = ", "))
  z <- 1000 * LIT[, 14] / W$population_2025; say("light per 1000 people: median ", f(median(z), 1), "; Béjaïa ", f(z[NAME == "Béjaïa"], 1), ", Alger ", f(z[NAME == "Alger"], 1), ", Ouargla ", f(z[NAME == "Ouargla"], 1), ", Illizi ", f(z[NAME == "Illizi"], 1))
  h <- log(as.vector(tapply(LIT[, 1], W$mother_48, sum))); r <- log(W$census_2008[1:48]); b <- line(r, h); s <- !NAME[1:48] %in% c("Ouargla", "Illizi"); c <- line(r[s], h[s])
  say("48 wilayas, 2012 light and 2008 census: slope ", f(b[2]), " (", f(b[3]), "), R2 ", f(b[4]), "; without Ouargla and Illizi: slope ", f(c[2]), " (", f(c[3]), "), R2 ", f(c[4]))
}

# Are two measurements better than one? The weight of official GDP in the best mean, depending on how much we trust it.
part6 <- function() {
  g <- growth(P$gdp); l <- growth(LIGHT); r2 <- cor(g, l)^2; b <- line(l, g); a <- b[1] + b[2] * l
  say("GDP growth read from light: ", row(a, 1), "; R2 ", f(r2))
  for (phi in c(1, 0.9, 0.7, 0.5)) { w <- (phi - r2) / (1 - r2); say("trust ", f(phi, 1), ": weight of official GDP ", f(w), ", of light ", f(1 - w), "; growth in 2025: ", f(w * g[13] + (1 - w) * a[13], 1), "%") }
}

# Does the light of the year help to guess GDP growth? From 2018 to 2025, each line uses past years only.
part7 <- function() {
  g <- growth(P$gdp); l <- growth(LIGHT); E <- NULL
  for (t in 6:13) { b <- line(l[1:(t - 1)], g[1:(t - 1)]); E <- rbind(E, abs(g[t] - c(mean(g[1:(t - 1)]), g[t - 1], b[1] + b[2] * l[t]))) }
  methods <- c("the mean of the past", "same as last year", "with the light of the year"); s <- (2018:2025) != 2020
  for (j in 1:3) { d <- E[, j] - E[, 1]; say(methods[j], ": error ", f(mean(E[, j])), " point", if (j > 1) paste0("; gap ", f(mean(d)), ", standard error ", f(sd(d) / sqrt(8))), "; without 2020: ", f(mean(E[s, j]))) }
  say("error by year, with light: ", row(E[, 3], 1)); say("error by year, the mean: ", row(E[, 1], 1))
}

PARTS <- list(part1, part2, part3, part4, part5, part6, part7)
if (sys.nframe() == 0) {
  args <- commandArgs(trailingOnly = TRUE); chosen <- if (length(args)) as.integer(args) else 1:7
  for (k in chosen) { cat(sprintf("--- part %d\n", k)); PARTS[[k]]() }
}
