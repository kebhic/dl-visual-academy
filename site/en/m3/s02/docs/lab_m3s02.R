# Module 3, session 3.2 — An honest benchmark: the season and Ramadan.
# Computer lab in base R; same output as the Python program (NumPy, SciPy).
#
#     Rscript lab_m3s02.R        runs the seven parts (a few seconds)
#     Rscript lab_m3s02.R 4      runs part 4 only
#
# REAL data: consumer price index of the city of Algiers (ONS, the national statistics office; 2001 = 100), January 2002
# to December 2025, from the workbooks of the Bank of Algeria (file cpi_algiers_2002_2025.csv of session 3.1), and
# currency in circulation (monthly_2002_2025.csv). pi_t = 100 (I_t / I_{t-1} - 1), from February 2002 on.
f <- function(v, k = 4) sprintf(paste0("%.", k, "f"), v)
show <- function(name, v, k = 4) {
  v[abs(v) < 0.5 * 10^-k] <- 0                          # avoids printing -0.0000
  cat(name, ": ", paste(f(v, k), collapse = " "), "\n", sep = "")
}

wide <- function(s, n) paste0(s, strrep(" ", n - length(utf8ToInt(s))))   # pads with spaces

# Arithmetical (tabular) Islamic calendar: 354 or 355 days, 11 long years out of 30.
# Julian day of year Islamic date; 1948439.5 = 1 Muharram of year 1.
jd_islamic <- function(year, month, day)
  day + ceiling(29.5 * (month - 1)) + (year - 1) * 354 + floor((3 + 11 * year) / 30) + 1948439.5 - 1

date_jd <- function(jd) as.Date(jd - 2440587.5, origin = "1970-01-01")   # Julian day -> Gregorian date

# Gregorian periods of year Islamic event (month m, days j0 to j1), years 1421 to 1450: first day, day after the last one.
periods <- function(m, j0, j1)
  data.frame(start = date_jd(jd_islamic(1421:1450, m, j0)), end = date_jd(jd_islamic(1421:1450, m, j1) + 1))

# Share of the days of the month (year, month) that fall in one of the periods P.
share <- function(year, month, P) {
  d0 <- as.Date(sprintf("%d-%02d-01", year, month))
  d1 <- as.Date(sprintf("%d-%02d-01", year + month %/% 12, month %% 12 + 1))
  sum(pmax(0, as.numeric(pmin(d1, P$end) - pmax(d0, P$start)))) / as.numeric(d1 - d0)
}

RAMADAN <- periods(9, 1, 29); RAMADAN$end <- date_jd(jd_islamic(1421:1450, 10, 1))
ADHA <- periods(12, 1, 10)                              # the first ten days of the month of the pilgrimage; Eid al-Adha is the 10th

# The real series. t = 1: January 2002; pi[1] is not defined (NA) and is never used.
I <- read.csv("cpi_algiers_2002_2025.csv")$index; N <- length(I)
pi <- c(NA, 100 * (I[-1] / I[-N] - 1))
shares <- function(P) sapply(-1:(N - 1), function(t) share(2002 + t %/% 12, t %% 12 + 1, P))   # from December 2001 to the end
r <- shares(RAMADAN); a <- shares(ADHA)                    # r[t + 1]: Ramadan share of month t; the same for a
B <- read.csv("monthly_2002_2025.csv")$currency_bn_dzd                                 # B[1]: December 2001
v <- 100 * (B[-1] / B[-(N + 1)] - 1)                     # change of currency in circulation, month t

lagged <- function(x, k) c(rep(NA, k), x[1:(length(x) - k)])

# The variables added to the twelve month effects and to the p lags of pi: one row per month.
NONE <- matrix(0, N, 0)
RAM <- cbind(r[-1], r[-(N + 1)])                         # r_t, r_{t-1}
EXTRA <- list("without Ramadan" = NONE, "with Ramadan" = RAM, "+ Eid al-Adha" = cbind(RAM, a[-1], a[-(N + 1)]),
              "+ currency 1-3" = cbind(RAM, lagged(v, 1), lagged(v, 2), lagged(v, 3)),
              "+ currency 13-15" = cbind(RAM, lagged(v, 13), lagged(v, 14), lagged(v, 15)))

rmse <- function(e) sqrt(mean(e^2))

# Regressors of month t: 12 month dummies, p lags of y, then row t of the added variables X.
regressors <- function(y, X, p, t) c(diag(12)[(t - 1) %% 12 + 1, ], if (p > 0) y[t - (1:p)], X[t, ])

# OLS on the estimation period (months start ... NE, complete rows only).
ols <- function(X, p, start = 2, end = 192) {
  T <- max(start, p + 1):end; L <- t(sapply(T, function(t) regressors(pi, X, p, t))); Y <- pi[T]
  k <- !is.na(rowSums(L)); L <- L[k, ]; Y <- Y[k]
  b <- solve(crossprod(L), crossprod(L, Y))[, 1]; e <- Y - L %*% b; df <- length(Y) - ncol(L)
  se <- sqrt(diag(sum(e^2) / df * solve(crossprod(L))))
  list(b = b, se = se, rss = sum(e^2), df = df, n = length(Y))
}

# F test: are the variables that the free model l adds to the restricted model c all zero? (same observations)
test_F <- function(c, l) {
  q <- c$df - l$df; F <- ((c$rss - l$rss) / q) / (l$rss / l$df)
  c(F, q, l$df, pf(F, q, l$df, lower.tail = FALSE))
}

# Iterated forecast at h steps from the origin o (months 1 ... o known); the calendar of the forecast months is known.
forecast <- function(b, X, p, o, h) {
  y <- pi[1:o]
  for (t in (o + 1):(o + h)) y <- c(y, sum(regressors(y, X, p, t) * b))
  y[o + h]
}

# Diebold and Mariano test (1995), correction of Harvey, Leybourne and Newbold (1997);
# Bartlett weights (Newey and West, 1987) if the variance with rectangular weights is not positive.
diebold_mariano <- function(e1, e2, h) {
  d <- e1^2 - e2^2; n <- length(d); db <- mean(d)
  g <- sapply(0:(h - 1), function(k) sum((d[(k + 1):n] - db) * (d[1:(n - k)] - db)) / n)
  V <- g[1] + 2 * sum(g[-1])
  if (V <= 0) V <- g[1] + 2 * sum((1 - (1:(h - 1)) / h) * g[-1])
  s <- db / sqrt(V / n) * sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
  c(s, 2 * pt(abs(s), n - 1, lower.tail = FALSE))
}

# The split of session 3.1: estimation 2002-2017, validation 2018-2020 (36 months), test 2021-2025 (60 months); the
# parameters stay fixed on the estimation period. Errors actual - forecast at horizon h, for the forecast months start + 1 to end.
NE <- 192; NV <- 228

errors <- function(X, p, h, start = NV, end = N) {
  b <- ols(X, p)$b
  sapply(start:(end - h), function(o) pi[o + h] - forecast(b, X, p, o, h))
}

naive_errors <- function(k, h)                           # k = 1: last known month; k = 12: same month, one year before
  sapply(NV:(N - h), function(o) pi[o + h] - pi[if (k == 1) o else o + h - 12])

choose <- function(X) {                                 # order p = 0 ... 3 chosen on the validation period, at one month
  w <- sapply(0:3, function(p) rmse(errors(X, p, 1, NE, NV))); list(p = which.min(w) - 1, w = w)
}

P <- choose(RAM)$p                                      # order of the benchmark

part1 <- function() {
  for (k in c(3, 16, 25))
    cat(sprintf("Ramadan: from %s to %s | Eid al-Adha: %s\n", RAMADAN$start[k], RAMADAN$end[k] - 1, ADHA$end[k] - 1))
  cat("yearly shift (days): ", f(365.2425 - 354.3667, 2), "\n", sep = "")
  show("Ramadan share, January to December 2024", r[266:277])
  cat("months touched by Ramadan, 2002-2025:", sum(r[-1] > 0), "of", N); cat("\n")
  s <- list("estimation" = 2:NE, "validation" = (NE + 1):NV, "test" = (NV + 1):N)
  for (name in names(s)) { t <- s[[name]]
    cat(sprintf("months of Ramadan by calendar month, %s: ", name), paste(sapply(0:11, function(m) sum(r[t + 1] > 0 & (t - 1) %% 12 == m)), collapse = " "), "\n", sep = "") }
}

part2 <- function() {
  ch <- choose(NONE)
  show("seasonal AR, validation RMSE, p = 0 ... 3", ch$w); cat("order chosen: p =", ch$p); cat("\n")
  m <- ols(NONE, ch$p); cat("observations:", m$n, "| degrees of freedom:", m$df); cat("\n")
  show("12 month effects", m$b[1:12], 3); show("lags", m$b[-(1:12)], 3); show("standard errors", m$se[-(1:12)], 3)
}

part3 <- function() {
  ch <- choose(RAM)
  show("seasonal AR + Ramadan, validation RMSE, p = 0 ... 3", ch$w); cat("order chosen: p =", ch$p); cat("\n")
  c0 <- ols(NONE, ch$p); m <- ols(RAM, ch$p); j <- 13:length(m$b)
  show("12 month effects", m$b[1:12], 3); show("lags 1, 2; r_t, r_{t-1}", m$b[j], 3)
  show("standard errors", m$se[j], 3); show("t statistics", m$b[j] / m$se[j], 2)
  F <- test_F(c0, m)
  cat(sprintf("RSS without and with Ramadan: %s %s | F(%d, %d) = %s, p = %s\n", f(c0$rss, 3), f(m$rss, 3), F[2], F[3], f(F[1], 2), f(F[4])))
}

part4 <- function() {
  d <- 17                                                # same sample for all: from May 2003
  base <- ols(RAM, P, d); ad <- ols(EXTRA[["+ Eid al-Adha"]], P, d); j <- length(ad$b) - 1:0
  show("a_t, a_{t-1}: coefficients", ad$b[j], 3); show("standard errors", ad$se[j], 3)
  F <- test_F(base, ad); cat(sprintf("Eid al-Adha: F(%d, %d) = %s, p = %s\n", F[2], F[3], f(F[1], 2), f(F[4])))
  for (name in c("+ currency 1-3", "+ currency 13-15")) {
    X <- EXTRA[[name]]; Y <- cbind(EXTRA[["+ Eid al-Adha"]], X[, 3:5])
    F1 <- test_F(base, ols(X, P, d)); F2 <- test_F(ad, ols(Y, P, d))
    cat(sprintf("%s: without Eid F = %s, p = %s | with Eid F = %s, p = %s\n", name, f(F1[1], 2), f(F1[4]), f(F2[1], 2), f(F2[4])))
  }
  for (name in names(EXTRA))
    cat("validation, p = ", P, ", ", wide(name, 16), ": ", paste(sapply(c(1, 3, 12), function(h) f(rmse(errors(EXTRA[[name]], P, h, NE, NV)))), collapse = " "), "\n", sep = "")
}

part5 <- function() {
  b0 <- ols(NONE, P)$b; b1 <- ols(RAM, P)$b; o <- 266    # March 2024 (t = 267), forecast from February
  show("January, February, March 2024", pi[(o - 1):(o + 1)]); show("r February, r March", r[o + 1:2])
  show("March 2024 forecast, without then with Ramadan", c(forecast(b0, NONE, P, o, 1), forecast(b1, RAM, P, o, 1)))
  L <- list("naive" = function(h) naive_errors(1, h), "seasonal naive" = function(h) naive_errors(12, h),
            "seasonal AR" = function(h) errors(NONE, P, h), "seasonal AR + Ramadan" = function(h) errors(RAM, P, h))
  for (name in names(L))
    cat(wide(name, 24), " RMSE at 1, 3, 12 months: ", paste(sapply(c(1, 3, 12), function(h) f(rmse(L[[name]](h)))), collapse = " "),
        " | mean error at 1 month: ", f(mean(L[[name]](1))), "\n", sep = "")
  cat("mean actual value, test:", f(mean(pi[(NV + 1):N])), "| estimation:", f(mean(pi[2:NE]))); cat("\n")
}

part6 <- function() {
  for (h in c(1, 3, 12)) {
    e0 <- errors(NONE, P, h); e1 <- errors(RAM, P, h); ram <- r[NV:(N - h) + h + 1] > 0
    cat(sprintf("h = %d: %d forecasts, of which %d months of Ramadan\n", h, length(e0), sum(ram)))
    show("  RMSE without Ramadan: months of Ramadan, others", c(rmse(e0[ram]), rmse(e0[!ram])))
    show("  RMSE with Ramadan: months of Ramadan, others", c(rmse(e1[ram]), rmse(e1[!ram])))
    L <- list("seasonal AR" = e0, "naive" = naive_errors(1, h), "seasonal naive" = naive_errors(12, h))
    for (name in names(L)) { s <- diebold_mariano(e1, L[[name]], h); cat(sprintf("  Diebold-Mariano against %s: %s, p = %s\n", name, f(s[1], 3), f(s[2]))) }
  }
}

part7 <- function() {
  e <- errors(RAM, P, 1)
  for (k in 0:4) show(sprintf("%d: RMSE at 1 month, mean error", 2021 + k), c(rmse(e[12 * k + 1:12]), mean(e[12 * k + 1:12])), 3)
  for (name in c("+ Eid al-Adha", "+ currency 1-3", "+ currency 13-15"))         # turned down on the validation period: wrongly?
    cat("test, ", wide(name, 16), ": ", paste(sapply(c(1, 3, 12), function(h) f(rmse(errors(EXTRA[[name]], P, h)))), collapse = " "), "\n", sep = "")
}

PARTS <- list(part1, part2, part3, part4, part5, part6, part7)
if (sys.nframe() == 0) {
  args <- commandArgs(trailingOnly = TRUE)
  chosen <- if (length(args)) as.integer(args) else seq_along(PARTS)
  for (k in chosen) { cat(sprintf("--- part %d\n", k)); PARTS[[k]]() }
}
