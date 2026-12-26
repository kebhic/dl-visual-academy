# Module 3, session 3.1 — The question and the data: monthly inflation in Algiers, 2002-2025.
# Computer lab in base R; same output as the Python program (NumPy, SciPy).
#
#     Rscript lab_m3s01.R        runs the seven parts
#     Rscript lab_m3s01.R 4      runs part 4 only
#
# REAL data: consumer price index of the city of Algiers (ONS, the national statistics office; 2001 = 100), January 2002
# to December 2025, from the workbooks of the Bank of Algeria (overall index, eight groups of products, annual average
# inflation). Second file: the 120 index values of the ONS yearly note 2015-2024, copied separately, to compare two
# sources.
# Third file (part 7): monthly_2002_2025.csv, dinar, currency, M2 and interbank rate (Bank of Algeria).

f <- function(v, k = 4) sprintf(paste0("%.", k, "f"), v)
show <- function(name, v, k = 4) {
  v[abs(v) < 0.5 * 10^-k] <- 0                          # avoids printing -0.0000
  cat(name, ": ", paste(f(v, k), collapse = " "), "\n", sep = "")
}
MONTHS <- c("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")

# Arithmetical (tabular) Islamic calendar: 354 or 355 days, 11 long years out of 30.
# Julian day of year Islamic date; 1948439.5 = 1 Muharram of year 1.
jd_islamic <- function(year, month, day)
  day + ceiling(29.5 * (month - 1)) + (year - 1) * 354 + floor((3 + 11 * year) / 30) + 1948439.5 - 1

date_jd <- function(jd) as.Date(jd - 2440587.5, origin = "1970-01-01")   # Julian day -> Gregorian date

# First day of Ramadan (month 9) and first day of Shawwal (month 10), Islamic years 1422 to 1450.
ramadans <- function(a0 = 1422, a1 = 1450)
  data.frame(start = date_jd(jd_islamic(a0:a1, 9, 1)), end = date_jd(jd_islamic(a0:a1, 10, 1)))

# Share of the days of the month (year, month) that fall in Ramadan.
ramadan_share <- function(year, month, P) {
  d0 <- as.Date(sprintf("%d-%02d-01", year, month))
  d1 <- as.Date(sprintf("%d-%02d-01", year + month %/% 12, month %% 12 + 1))
  sum(pmax(0, as.numeric(pmin(d1, P$end) - pmax(d0, P$start)))) / as.numeric(d1 - d0)
}

# The data. pi_t = 100 (I_t / I_{t-1} - 1), from February 2002 on: December 2001 exists only in the old base
# (1989 = 100), with another basket. t = 1 stands for January 2002; pi[1] is never used.
D <- read.csv("cpi_algiers_2002_2025.csv"); I <- D$index; G <- as.matrix(D[, 3:10]); OFF <- D$published_annual_inflation_pct
WEIGHTS <- c(430.9, 74.5, 92.9, 49.6, 62, 158.5, 45.2, 86.4) / 1000
N <- length(I); A0 <- as.integer(substr(D$date[1], 1, 4)); pi <- c(NA, 100 * (I[-1] / I[-N] - 1))
P <- ramadans()
r <- sapply(0:(N + 11), function(k) ramadan_share(A0 + k %/% 12, k %% 12 + 1, P))      # r[t]: month t
rp <- c(ramadan_share(A0 - 1, 12, P), r)                                                # rp[t]: r_{t-1}

# Regression of pi_t on twelve month dummies, r_t and r_{t-1}, for the months in k.
regression <- function(k) {
  X0 <- diag(12)[(k - 1) %% 12 + 1, ]; X <- cbind(X0, r[k], rp[k]); y <- pi[k]; n <- length(k)
  b <- solve(crossprod(X), crossprod(X, y))[, 1]; e <- as.vector(y - X %*% b); s2 <- sum(e^2) / (n - 14); se <- sqrt(diag(s2 * solve(crossprod(X))))
  e0 <- y - X0 %*% solve(crossprod(X0), crossprod(X0, y)); tss <- sum((y - mean(y))^2); F <- ((sum(e0^2) - sum(e^2)) / 2) / s2
  list(b = b, se = se, e = e, R0 = 1 - sum(e0^2) / tss, R2 = 1 - sum(e^2) / tss, F = F, p = pf(F, 2, n - 14, lower.tail = FALSE), n = n)
}

T1 <- 2:N                                               # all the months where pi is known (287)

# The other data of the Bank of Algeria, as changes: v[t] is the change of month t (in %, in points for the rate).
others <- function() {
  B <- as.matrix(read.csv("monthly_2002_2025.csv")[, -1]); n <- nrow(B)          # row 1: December 2001
  V <- 100 * (B[-1, ] / B[-n, ] - 1); V[, 5] <- B[-1, 5] - B[-n, 5]; V
}

# Do the three lags v[t-1], v[t-2], v[t-3] add something to the season, to Ramadan and to pi[t-1]? F test, 2002-2017.
added_value <- function(v) {
  t <- 5:192; W <- cbind(v[t - 1], v[t - 2], v[t - 3]); k <- !is.na(rowSums(W)); t <- t[k]; W <- W[k, ]
  X <- cbind(diag(12)[(t - 1) %% 12 + 1, ], r[t], rp[t], pi[t - 1]); Z <- cbind(X, W)
  rss <- function(M) sum((pi[t] - M %*% solve(crossprod(M), crossprod(M, pi[t])))^2); s0 <- rss(X); s1 <- rss(Z); d <- length(t) - 18
  F <- ((s0 - s1) / 3) / (s1 / d); c(F, d, pf(F, 3, d, lower.tail = FALSE))
}

part1 <- function() {
  cat(sprintf("%d months, from %s to %s; missing values: %d\n", N, D$date[1], D$date[N], sum(is.na(I)) + sum(is.na(G))))
  cat(sprintf("index: from %s (%s) to %s (%s); last %s\n", f(min(I), 2), D$date[which.min(I)], f(max(I), 2), D$date[which.max(I)], f(I[N], 2)))
  cat(sprintf("weighted mean of the eight groups minus overall index: largest gap %s\n", f(max(abs(G %*% WEIGHTS - I)), 4)))
}

part2 <- function() {
  a <- c(rep(NA, 23), sapply(24:N, function(t) 100 * (mean(I[t - 11:0]) / mean(I[t - 23:12]) - 1))); k <- which(!is.na(OFF)); e <- abs(a[k] - OFF[k])
  cat(sprintf("recomputed minus published annual inflation, %d months (from %s to %s): largest gap %s, mean gap %s\n", length(k), D$date[k[1]], D$date[N], f(max(e), 4), f(mean(e), 4)))
  J <- read.csv("cpi_algiers_2015_2024.csv")$index_2001_100; u <- abs(I[157:276] - J)
  cat(sprintf("Bank of Algeria minus ONS, %d months (2015-2024): largest gap %s; in 2024 (two decimals): %s\n", length(J), f(max(u), 3), f(max(tail(u, 12)), 3)))
}

part3 <- function() {
  m <- sapply(0:(N / 12 - 1), function(k) mean(I[12 * k + 1:12])); d <- I[seq(12, N, 12)]; n <- length(m)
  v <- list("annual average" = 100 * (m[-1] / m[-n] - 1), "December on December" = 100 * (d[-1] / d[-n] - 1))
  for (name in names(v)) { show(sprintf("inflation, %s, 2003 to 2013 (%%)", name), v[[name]][1:11], 2); show(sprintf("inflation, %s, 2014 to 2025 (%%)", name), v[[name]][12:23], 2) }
}

part4 <- function() {
  x <- pi[T1]; n <- length(x); k0 <- T1[which.min(x)]; k1 <- T1[which.max(x)]
  cat(sprintf("monthly inflation (%d months): mean %s, standard deviation %s; minimum %s (%s), maximum %s (%s); negative months: %s\n", n,
              f(mean(x), 3), f(sd(x), 3), f(min(x), 3), D$date[k0], f(max(x), 3), D$date[k1], f(mean(x < 0), 3)))
  show("mean by calendar month, January ... December", sapply(1:12, function(m) mean(x[(T1 - 1) %% 12 + 1 == m])), 2)
  show("autocorrelations at lags 1, 2, 3 and 12", sapply(c(1, 2, 3, 12), function(k) cor(x[(k + 1):n], x[1:(n - k)])), 3)
  C <- 100 * sweep(G[-1, ] - G[-N, ], 2, WEIGHTS, "*") / I[-N]                            # contributions: their sum is pi_t
  show("share of each group in the variance of pi (%)", 100 * cov(C, x)[, 1] / var(x), 1)
}

part5 <- function() {
  strong <- r[T1] >= 0.5; after <- rp[T1] >= 0.5; others <- !strong & !after; x <- pi[T1]
  cat(sprintf("mean of pi: months at least half in Ramadan (%d) %s; following months (%d) %s; others (%d) %s\n",
              sum(strong), f(mean(x[strong]), 3), sum(after), f(mean(x[after]), 3), sum(others), f(mean(x[others]), 3)))
  k <- list("2002-2025" = T1, "2002-2017" = T1[T1 <= 192], "2018-2025" = T1[T1 > 192])
  for (label in names(k)) { R <- regression(k[[label]])
    cat(sprintf("%s (%d months): r_t %s (%s), r_{t-1} %s (%s); R2 %s (months alone %s); F = %s, p = %s\n", label, R$n, f(R$b[13], 3), f(R$se[13], 3),
                f(R$b[14], 3), f(R$se[14], 3), f(R$R2, 3), f(R$R0, 3), f(R$F, 2), format(signif(R$p, 2), digits = 2, scientific = R$p < 1e-4))) }
}

part6 <- function() {
  s <- list("estimation" = 2:192, "validation" = 193:228, "test" = 229:288)
  for (name in names(s)) { k <- s[[name]]
    cat(sprintf("%-10s %s to %s: %3d months, mean %s, standard deviation %s, months touched by Ramadan %d\n", name, D$date[k[1]], D$date[k[length(k)]],
                length(k), f(mean(pi[k]), 3), f(sd(pi[k]), 3), sum(r[k] > 0))) }
}

part7 <- function() {
  V <- others(); labels <- c("euro", "dollar", "currency", "M2", "interbank rate")
  for (j in 1:5) { k <- which(!is.na(V[, j])); a <- added_value(V[, j])
    cat(sprintf("%-15s: %d changes, last %s, standard deviation %s | three lags, 2002-2017: F(3, %d) = %s, p = %s\n", labels[j], length(k), D$date[k[length(k)]],
                f(sd(V[k, j]), 3), a[2], f(a[1], 2), f(a[3], 4))) }
}

PARTS <- list(part1, part2, part3, part4, part5, part6, part7)
if (sys.nframe() == 0) {
  args <- commandArgs(trailingOnly = TRUE)
  chosen <- if (length(args)) as.integer(args) else seq_along(PARTS)
  for (k in chosen) { cat(sprintf("--- part %d\n", k)); PARTS[[k]]() }
}
