# Module 3, session 3.4 — Evaluating and testing: does the benchmark hold?
# Computer lab in base R: MLP, LSTM, Transformer block, gradients and Adam written by hand;
# same output as the Python program (PyTorch).
#
#     Rscript lab_m3s04.R        runs the eight parts (about three minutes)
#     Rscript lab_m3s04.R 4      runs part 4 only
#
# REAL data: consumer price index of the city of Algiers (ONS, the national statistics office; 2001 = 100), January 2002
# to December 2025, from the workbooks of the Bank of Algeria (file cpi_algiers_2002_2025.csv of session 3.1).
# pi_t = 100 (I_t / I_{t-1} - 1), from February 2002 on.
M <- 2147483647
f <- function(v, k = 4) sprintf(paste0("%.", k, "f"), v)
show <- function(name, v, k = 4) {
  v[abs(v) < 0.5 * 10^-k] <- 0                          # avoids printing -0.0000
  cat(name, ": ", paste(f(v, k), collapse = " "), "\n", sep = "")
}

# Park and Miller generator: s <- 16807 s mod (2^31 - 1); ten values thrown away; normal = sum of 12 uniforms - 6.
pm_new <- function(seed) { g <- new.env(); g$s <- seed; pm_uniforms(g, 10); g }
pm_uniforms <- function(g, n) {
  u <- numeric(n)
  for (i in seq_len(n)) { g$s <- (16807 * g$s) %% M; u[i] <- g$s / M }
  u
}
pm_normals <- function(g, n) sapply(seq_len(n), function(i) sum(pm_uniforms(g, 12)) - 6)

# Arithmetical (tabular) Islamic calendar: 354 or 355 days, 11 long years out of 30.
# Julian day of year Islamic date; 1948439.5 = 1 Muharram of year 1.
jd_islamic <- function(year, month, day)
  day + ceiling(29.5 * (month - 1)) + (year - 1) * 354 + floor((3 + 11 * year) / 30) + 1948439.5 - 1

date_jd <- function(jd) as.Date(jd - 2440587.5, origin = "1970-01-01")   # Julian day -> Gregorian date

# First day of Ramadan (month 9) and first day of Shawwal (month 10), Islamic years 1420 to 1450.
ramadans <- function(a0 = 1420, a1 = 1450)
  data.frame(start = date_jd(jd_islamic(a0:a1, 9, 1)), end = date_jd(jd_islamic(a0:a1, 10, 1)))

# Share of the days of the month (year, month) that fall in Ramadan.
ramadan_share <- function(year, month, P) {
  d0 <- as.Date(sprintf("%d-%02d-01", year, month))
  d1 <- as.Date(sprintf("%d-%02d-01", year + month %/% 12, month %% 12 + 1))
  sum(pmax(0, as.numeric(pmin(d1, P$end) - pmax(d0, P$start)))) / as.numeric(d1 - d0)
}

# The real series and the Ramadan share. r[k]: Ramadan share of month k, counted from the December that comes before
# the series (r[1] = December 2001), and 12 months beyond.
load_series <- function(file = "cpi_algiers_2002_2025.csv") {
  x <- read.csv(file); I <- x$index; a0 <- as.integer(substr(x$date[1], 1, 4)); n <- length(I)
  pi <- c(NA, 100 * (I[-1] / I[-n] - 1)); P <- ramadans()
  r <- sapply(0:(n + 12), function(k) ramadan_share(a0 + (k - 1) %/% 12, (k - 1) %% 12 + 1, P))
  list(pi = pi, r = r, a0 = a0, source = "consumer prices in Algiers (ONS), real data")
}

rmse <- function(e) sqrt(mean(e^2))

# Benchmark of session 3.2, by OLS: 12 month dummies, 2 lags and, with Ramadan, r_t and r_{t-1}
# (order 2, chosen in session 3.2 on the validation period). Estimation on the months start + 1 ... end.
# Here t = 1 is January of the first year; r[t + 1] is the Ramadan share of month t.
regressors <- function(y, r, ram, t) {
  x <- c(diag(12)[(t - 1) %% 12 + 1, ], y[t - 1], y[t - 2])
  if (ram) c(x, r[t + 1], r[t]) else x
}
ols <- function(y, r, ram, end, start = 0) {
  d <- max(start + 1, 4)                                               # April 2002: first month whose two lags are known
  X <- t(sapply(d:end, function(t) regressors(y, r, ram, t)))
  solve(crossprod(X), crossprod(X, y[d:end]))[, 1]
}
forecast_ar <- function(b, r, ram, hist, h) {
  y <- hist
  for (k in 1:h) { t <- length(y) + 1; y <- c(y, sum(regressors(c(y, 0), r, ram, t) * b)) }
  y[length(y)]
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

# The data: estimation 2002-2017 (191 months), validation 2018-2020 (36), test 2021-2025 (60); windows of L = 12
# months, first forecast month FIRST (February 2003, counted from 0). Series standardised with the mean and standard deviation of the estimation period.
D <- load_series(); pi <- D$pi; r <- D$r
NE <- 192; NV <- 228; N <- length(pi); L <- 12; FIRST <- L + 1
MU <- mean(pi[2:NE]); SD <- sqrt(mean((pi[2:NE] - MU)^2))
Z <- (pi - MU) / SD

# Calendar of month t (here t = 0: January of the first year): sin and cos of the month, Ramadan share.
cal <- function(t) c(sin(2 * base::pi * (t %% 12) / 12), cos(2 * base::pi * (t %% 12) / 12), r[t + 2])

# Inputs of a target t. Recurrent networks: 12 steps j = t-12 ... t-1, each one [z_j, calendar of month j+1].
# MLP: 12 past values, sin and cos of month t, r_t and r_{t-1} (16 inputs).
seq_ <- function(z, t) t(sapply((t - L):(t - 1), function(j) c(z[j + 1], cal(j + 1))))
flat <- function(z, t) c(z[(t - 11):t], cal(t), r[t + 1])
# MLP with 12 boxes: the same MLP, the month encoded with 12 dummies instead of the sine and the cosine (26 inputs, session 3.3).
boxes <- function(z, t) c(z[(t - 11):t], as.numeric(0:11 == t %% 12), r[t + 2], r[t + 1])
INPUT <- list(mlp = flat, boxes = boxes, lstm = seq_, tr = seq_)
make_data <- function(kind, z, T) {
  if (kind %in% c("mlp", "boxes")) return(list(X = t(sapply(T, function(t) INPUT[[kind]](z, t))), Y = z[T + 1]))
  X <- array(0, c(length(T), L, 4))
  for (i in seq_along(T)) X[i, , ] <- seq_(z, T[i])
  list(X = X, Y = z[T + 1])
}

# The three networks; starting weights uniform on [-1/root(n), 1/root(n)], drawn with Park and Miller
# in the order of the parameters (n: number of inputs of the layer; 8 for all the matrices of the LSTM).
drawer <- function(seed) { g <- pm_new(seed); function(k, fan) (2 * pm_uniforms(g, k) - 1) / sqrt(fan) }
mlp_start <- function(seed, n = 16, H = 16) {
  U <- drawer(seed)
  list(W1 = matrix(U(H * n, n), H, n, byrow = TRUE), b1 = U(H, n), w2 = U(H, H), b2 = U(1, H))
}
mlp_forward <- function(P, X) { A <- tanh(X %*% t(P$W1) + matrix(P$b1, nrow(X), length(P$b1), byrow = TRUE)); list(A = A, s = as.vector(A %*% P$w2) + P$b2) }
mlp_gradient <- function(P, X, y) {
  M <- mlp_forward(P, X); d <- 2 * (M$s - y) / length(y); dA <- outer(d, P$w2) * (1 - M$A^2)
  list(G = list(W1 = t(dA) %*% X, b1 = colSums(dA), w2 = as.vector(t(M$A) %*% d), b2 = sum(d)), loss = mean((M$s - y)^2))
}

# LSTM: gates, cell state, then backpropagation through time (session 2.4).
sig <- function(a) 1 / (1 + exp(-a))
lstm_start <- function(seed, H = 8, din = 4) {
  U <- drawer(seed)
  P <- list(Wih = matrix(U(4 * H * din, H), 4 * H, din, byrow = TRUE), Whh = matrix(U(4 * H * H, H), 4 * H, H, byrow = TRUE),
            bih = U(4 * H, H), bhh = U(4 * H, H))
  P$bih[(H + 1):(2 * H)] <- P$bih[(H + 1):(2 * H)] + 1
  P$v <- U(H, H); P$c <- U(1, H)
  P
}
lstm_forward <- function(P, X) {
  n <- dim(X)[1]; H <- ncol(P$Whh); h <- matrix(0, n, H); c <- matrix(0, n, H); mem <- list()
  B <- matrix(P$bih + P$bhh, n, 4 * H, byrow = TRUE)
  for (t in 1:dim(X)[2]) {
    x <- matrix(X[, t, ], n)
    a <- x %*% t(P$Wih) + h %*% t(P$Whh) + B
    i <- sig(a[, 1:H, drop = FALSE]); fo <- sig(a[, (H + 1):(2 * H), drop = FALSE])
    g <- tanh(a[, (2 * H + 1):(3 * H), drop = FALSE]); o <- sig(a[, (3 * H + 1):(4 * H), drop = FALSE])
    c2 <- fo * c + i * g
    mem[[t]] <- list(x = x, h = h, c = c, i = i, f = fo, g = g, o = o, c2 = c2)
    h <- o * tanh(c2); c <- c2
  }
  list(mem = mem, h = h, s = as.vector(h %*% P$v) + P$c)
}
lstm_gradient <- function(P, X, y) {
  A <- lstm_forward(P, X); n <- dim(X)[1]; H <- ncol(P$Whh)
  dd <- 2 * (A$s - y) / n
  G <- lapply(P, function(p) 0 * p); G$v <- as.vector(t(A$h) %*% dd); G$c <- sum(dd)
  dh <- outer(dd, P$v); dc <- matrix(0, n, H)
  for (m in rev(A$mem)) {
    tc <- tanh(m$c2); dc <- dc + dh * m$o * (1 - tc^2)
    da <- cbind(dc * m$g * m$i * (1 - m$i), dc * m$c * m$f * (1 - m$f), dc * m$i * (1 - m$g^2), dh * tc * m$o * (1 - m$o))
    G$Wih <- G$Wih + t(da) %*% m$x; G$Whh <- G$Whh + t(da) %*% m$h
    G$bih <- G$bih + colSums(da); G$bhh <- G$bhh + colSums(da)
    dh <- da %*% P$Whh; dc <- dc * m$f
  }
  list(G = G, loss = mean((A$s - y)^2))
}

# Transformer block: one window at a time, then the gradient, from top to bottom (session 2.6).
tr_start <- function(seed, d = 8, dff = 16, din = 4) {
  U <- drawer(seed)
  P <- list(We = matrix(U(din * d, din), din, d, byrow = TRUE), be = U(d, din))
  for (k in c("Wq", "Wk", "Wv", "Wo")) P[[k]] <- matrix(U(d * d, d), d, d, byrow = TRUE)
  P$W1 <- matrix(U(d * dff, d), d, dff, byrow = TRUE); P$c1 <- U(dff, d)
  P$W2 <- matrix(U(dff * d, dff), dff, d, byrow = TRUE); P$c2 <- U(d, dff)
  P$ws <- U(d, d); P$bs <- U(1, d)
  P
}
PE <- local({ PE <- matrix(0, L, 8); for (i in 0:3) { PE[, 2 * i + 1] <- sin((0:(L - 1)) / 10000^(2 * i / 8)); PE[, 2 * i + 2] <- cos((0:(L - 1)) / 10000^(2 * i / 8)) }; PE })
softmax_rows <- function(S) { E <- exp(S - apply(S, 1, max)); E / rowSums(E) }
ln <- function(x) { m <- rowMeans(x); s <- sqrt(rowMeans((x - m)^2) + 1e-5); list(y = (x - m) / s, s = s) }
ln_backward <- function(dy, y, s) (dy - rowMeans(dy) - y * rowMeans(dy * y)) / s
block <- function(P, x) {
  e <- x %*% P$We + matrix(P$be, L, 8, byrow = TRUE) + PE
  a <- ln(e); Q <- a$y %*% P$Wq; K <- a$y %*% P$Wk; V <- a$y %*% P$Wv
  S <- Q %*% t(K) / sqrt(8); S[upper.tri(S)] <- -Inf
  A <- softmax_rows(S); U <- A %*% V
  h <- e + U %*% P$Wo; b <- ln(h)
  z <- b$y %*% P$W1 + matrix(P$c1, L, length(P$c1), byrow = TRUE); rr <- pmax(z, 0)
  g <- h + rr %*% P$W2 + matrix(P$c2, L, 8, byrow = TRUE)
  list(s = sum(g[L, ] * P$ws) + P$bs, x = x, e = e, a = a, Q = Q, K = K, V = V, A = A, U = U, h = h, b = b, z = z, r = rr, g = g)
}
block_backward <- function(P, m, ds, G) {
  dg <- matrix(0, L, 8); dg[L, ] <- ds * P$ws
  G$ws <- G$ws + ds * m$g[L, ]; G$bs <- G$bs + ds
  G$c2 <- G$c2 + colSums(dg); G$W2 <- G$W2 + t(m$r) %*% dg
  dz <- (dg %*% t(P$W2)) * (m$z > 0)
  G$c1 <- G$c1 + colSums(dz); G$W1 <- G$W1 + t(m$b$y) %*% dz
  dh <- dg + ln_backward(dz %*% t(P$W1), m$b$y, m$b$s)
  G$Wo <- G$Wo + t(m$U) %*% dh
  dU <- dh %*% t(P$Wo); dA <- dU %*% t(m$V); dV <- t(m$A) %*% dU
  dS <- m$A * (dA - rowSums(dA * m$A)) / sqrt(8)
  dQ <- dS %*% m$K; dK <- t(dS) %*% m$Q
  G$Wq <- G$Wq + t(m$a$y) %*% dQ; G$Wk <- G$Wk + t(m$a$y) %*% dK; G$Wv <- G$Wv + t(m$a$y) %*% dV
  da <- dQ %*% t(P$Wq) + dK %*% t(P$Wk) + dV %*% t(P$Wv)
  de <- dh + ln_backward(da, m$a$y, m$a$s)
  G$We <- G$We + t(m$x) %*% de; G$be <- G$be + colSums(de)
  G
}
tr_gradient <- function(P, X, y) {
  G <- lapply(P, function(p) 0 * p); loss <- 0; n <- dim(X)[1]
  for (i in 1:n) { m <- block(P, X[i, , ]); G <- block_backward(P, m, 2 * (m$s - y[i]) / n, G); loss <- loss + (m$s - y[i])^2 / n }
  list(G = G, loss = loss)
}

# Starting weights, gradients and outputs of the three networks.
START <- list(mlp = mlp_start, boxes = function(g) mlp_start(g, 26), lstm = lstm_start, tr = tr_start)
GRAD <- list(mlp = mlp_gradient, boxes = mlp_gradient, lstm = lstm_gradient, tr = tr_gradient)
net_output <- function(kind, P, X) switch(kind, mlp = , boxes = mlp_forward(P, X)$s, lstm = lstm_forward(P, X)$s,
                                      tr = sapply(1:dim(X)[1], function(i) block(P, X[i, , ])$s))

# Adam (step 0.01): estimation on the first est_end months, validation on the next 36. Every 10 steps, RMSE on the
# validation period; we keep the weights of the best step. 100 steps are enough: with the 300 of session 3.3, the choices are
# the same (checked). Trained networks stay in memory.
.nets <- new.env()
train <- function(kind, seed, est_end = NE) {
  key <- paste(kind, seed, est_end)
  if (!is.null(.nets[[key]])) return(.nets[[key]])
  De <- make_data(kind, Z, FIRST:(est_end - 1)); Dv <- make_data(kind, Z, est_end:(est_end + 35))
  P <- START[[kind]](seed); m1 <- lapply(P, function(p) 0 * p); m2 <- m1; best <- list(rv = Inf); trace <- NULL
  for (k in 1:100) {
    R <- GRAD[[kind]](P, De$X, De$Y)
    for (nm in names(P)) {
      m1[[nm]] <- 0.9 * m1[[nm]] + 0.1 * R$G[[nm]]; m2[[nm]] <- 0.999 * m2[[nm]] + 0.001 * R$G[[nm]]^2
      P[[nm]] <- P[[nm]] - 0.01 / (1 - 0.9^k) * m1[[nm]] / (sqrt(m2[[nm]]) / sqrt(1 - 0.999^k) + 1e-8)
    }
    if (k %% 10 == 0) {
      rv <- rmse(net_output(kind, P, Dv$X) - Dv$Y) * SD; trace <- rbind(trace, c(k, sqrt(R$loss) * SD, rv))
      if (rv < best$rv) best <- list(rv = rv, step = k, P = P)
    }
  }
  .nets[[key]] <- list(kind = kind, P = best$P, step = best$step, val = best$rv, trace = trace)
  .nets[[key]]
}

# Iterated forecast at h steps from the origin o (history: the first o months); the calendar is known.
forecast <- function(R, o, h) {
  z <- Z[1:o]
  for (k in 1:h) {
    t <- length(z); za <- c(z, 0)
    x <- if (R$kind %in% c("mlp", "boxes")) matrix(INPUT[[R$kind]](za, t), 1) else array(seq_(za, t), c(1, L, 4))
    z <- c(z, net_output(R$kind, R$P, x))
  }
  z[length(z)] * SD + MU
}

# Errors of the benchmark (seasonal AR + Ramadan) for the months start + 1 to end, at h steps, for each way to estimate:
# fixed: 2002-2017 once and for all; growing: each January, all the known months; a number w: each
# January, the last w known months (sliding window). .coef keeps the coefficients already estimated.
.coef <- new.env()
coefficients <- function(mode, o) {
  end <- if (identical(mode, "fixed")) NE else 12 * (o %/% 12); d <- if (is.numeric(mode)) end - mode else 0; key <- paste(d, end)
  if (is.null(.coef[[key]])) .coef[[key]] <- ols(pi, r, TRUE, end, d)
  .coef[[key]]
}
benchmark_errors <- function(mode, h, start = NV, end = N)
  sapply(start:(end - h), function(o) pi[o + h] - forecast_ar(coefficients(mode, o), r, TRUE, pi[1:o], h))

# Level correction: we add to the forecast a share a of the mean one-month error of the last 12 known months.
corrected_errors <- function(a, h, start = NV, end = N) {
  sapply(start:(end - h), function(o) {
    b <- coefficients("growing", o); recent <- mean(sapply((o - 11):o, function(t) pi[t] - forecast_ar(b, r, TRUE, pi[1:(t - 1)], 1)))
    pi[o + h] - forecast_ar(b, r, TRUE, pi[1:o], h) - a * recent
  })
}

# The networks of session 3.3, frozen, or trained again each January (suffix _c): the last 36 known months are used
# for validation, the months before for estimation; the seed is chosen among 3301 ... 3305 on this validation period.
SEEDS <- 3301:3305
LABELS <- c(fixed = "frozen benchmark", growing = "updated benchmark", mlp = "frozen MLP", mlp_c = "updated MLP", boxes = "frozen MLP, 12 boxes",
          boxes_c = "updated MLP, 12 boxes", lstm = "frozen LSTM", lstm_c = "updated LSTM", tr = "frozen Transformer", tr_c = "updated Transformer")
pad <- function(x, n) paste0(x, strrep(" ", max(0, n - length(utf8ToInt(x)))))
chosen_seed <- function(kind, est_end) SEEDS[which.min(sapply(SEEDS, function(g) train(kind, g, est_end)$val))]

.errors <- new.env()
errors <- function(name, h = 1) {                # errors (actual minus forecast) at h steps
  key <- paste(name, h); if (!is.null(.errors[[key]])) return(.errors[[key]])
  kind <- sub("_c$", "", name)
  .errors[[key]] <- if (name %in% c("fixed", "growing")) benchmark_errors(name, h) else sapply(NV:(N - h), function(o) {
    est_end <- if (name != kind) 12 * (o %/% 12) - 36 else NE; pi[o + h] - forecast(train(kind, chosen_seed(kind, est_end), est_end), o, h)
  })
  .errors[[key]]
}

# The comparisons: each network against the benchmark estimated in the same way.
PAIRS <- c(lapply(c("mlp", "boxes", "lstm", "tr"), function(k) c(k, "fixed")), lapply(c("mlp_c", "boxes_c", "lstm_c", "tr_c"), function(k) c(k, "growing")))

# Moving block bootstrap: 10 blocks of 6 consecutive months, starts drawn with Park and Miller (seed 3401),
# 999 draws; 95% interval of the RMSE gap (network minus benchmark) given by ranks 25 and 975.
bootstrap <- function(e_net, e_bench, B = 999, l = 6) {
  g <- pm_new(3401); n <- length(e_bench)
  d <- sort(sapply(1:B, function(b) {
    idx <- as.vector(sapply(floor(pm_uniforms(g, n %/% l) * (n - l + 1)), function(s) (s + 1):(s + l)))
    rmse(e_net[idx]) - rmse(e_bench[idx])
  }))
  c(d[25], d[975], mean(d < 0))
}

H <- c(1, 3, 12); join <- function(v) paste(v, collapse = " "); months_of <- function(j) 12 * (j - 1) + 1:12

part1 <- function() {
  for (mode in list("fixed", "growing", 120, 72)) {
    name <- if (is.character(mode)) mode else sprintf("sliding, %d months", mode)
    cat(sprintf("benchmark, %s: validation %s | test %s\n", pad(name, 19), join(sapply(H, function(h) f(rmse(benchmark_errors(mode, h, NE, NV))))), join(sapply(H, function(h) f(rmse(benchmark_errors(mode, h)))))))
  }
  for (year in c(2017, 2020:2024)) {
    end <- 12 * (year - D$a0 + 1)
    show(sprintf("data up to December %d: phi_1, phi_2, beta_0, beta_1, all", year), ols(pi, r, TRUE, end)[13:16], 3)
    show(sprintf("data up to December %d: phi_1, phi_2, beta_0, beta_1, 72 months", year), ols(pi, r, TRUE, end, end - 72)[13:16], 3)
  }
}

part2 <- function() {
  for (kind in c("mlp", "boxes", "lstm", "tr")) {
    for (year in 2020:2024) {
      est_end <- 12 * (year - D$a0 + 1) - 36; g <- chosen_seed(kind, est_end); R <- train(kind, g, est_end)
      cat(sprintf("%s in January %d: seed %d, step %3d, validation %s\n", pad(LABELS[[paste0(kind, "_c")]], 26), year + 1, g, R$step, f(R$val)))
    }
    for (k in c(kind, paste0(kind, "_c"))) cat(sprintf("%s: RMSE at 1, 3, 12 months %s\n", pad(LABELS[[k]], 26), join(sapply(H, function(h) f(rmse(errors(k, h)))))))
  }
}

part3 <- function() {
  show("mean of pi: 2002-2017, then 2021 ... 2025", c(mean(pi[2:NE]), sapply(1:5, function(j) mean(pi[NV + months_of(j)]))), 3)
  for (k in names(LABELS)) {
    e <- errors(k)
    cat(sprintf("%s RMSE, then mean error, 2021 ... 2025: %s | %s | overall %s\n", pad(LABELS[[k]], 26), join(sapply(1:5, function(j) f(rmse(e[months_of(j)]), 3))),
                join(sapply(1:5, function(j) f(mean(e[months_of(j)]), 3))), f(mean(e), 3)))
  }
}

part4 <- function() {
  for (a in c(0, 0.5, 1))
    cat(sprintf("level correction, share %s: validation %s | test %s\n", f(a, 1), join(sapply(H, function(h) f(rmse(corrected_errors(a, h, NE, NV))))), join(sapply(H, function(h) f(rmse(corrected_errors(a, h)))))))
  e <- corrected_errors(1, 1); show("mean error with the full correction, 2021 ... 2025", sapply(1:5, function(j) mean(e[months_of(j)])), 3)
}

part5 <- function() {
  y <- pi[(NV + 1):N]
  for (k in names(LABELS)) {
    e <- errors(k); fc <- y - e; X <- cbind(1, fc); b <- solve(crossprod(X), crossprod(X, y))[, 1]; u <- y - X %*% b
    F <- ((sum(e^2) - sum(u^2)) / 2) / (sum(u^2) / (length(y) - 2))
    cat(sprintf("Mincer-Zarnowitz, %s a = %s, b = %s, F = %s, p = %s\n", pad(LABELS[[k]], 26), f(b[1], 3), f(b[2], 3), f(F, 3), f(pf(F, 2, length(y) - 2, lower.tail = FALSE))))
  }
}

part6 <- function() {
  for (q in PAIRS) {
    e0 <- errors(q[2]); x <- e0 - errors(q[1]); lam <- sum(x * e0) / sum(x^2); u <- e0 - lam * x
    t <- lam / sqrt(sum(u^2) / (length(x) - 1) / sum(x^2))
    cat(sprintf("%s and %s: lambda = %s, t = %s, p = %s\n", LABELS[[q[2]]], pad(LABELS[[q[1]]], 26), f(lam, 3), f(t, 3), f(2 * pt(abs(t), length(x) - 1, lower.tail = FALSE))))
  }
}

part7 <- function() {
  for (q in c(list(c("growing", "fixed")), PAIRS)) {
    e <- errors(q[1]); e0 <- errors(q[2]); b <- bootstrap(e, e0); s <- diebold_mariano(e, e0, 1)
    cat(sprintf("%s minus %s: RMSE gap %s, 95%% interval [%s, %s], negative share %s | Diebold-Mariano %s, p = %s\n",
                pad(LABELS[[q[1]]], 26), LABELS[[q[2]]], f(rmse(e) - rmse(e0)), f(b[1]), f(b[2]), f(b[3], 3), f(s[1], 2), f(s[2])))
  }
}

part8 <- function() {
  for (q in PAIRS) {
    e <- errors(q[1]); e0 <- errors(q[2]); ratio <- sapply(12:length(e), function(j) rmse(e[(j - 11):j]) / rmse(e0[(j - 11):j]))
    cat(sprintf("%s / %s: RMSE ratio over 12 sliding months, min %s, max %s, windows won by the network %d of %d\n",
                pad(LABELS[[q[1]]], 26), LABELS[[q[2]]], f(min(ratio), 3), f(max(ratio), 3), sum(ratio < 1), length(ratio)))
  }
}

PARTS <- list(part1, part2, part3, part4, part5, part6, part7, part8)
if (sys.nframe() == 0) {
  args <- commandArgs(trailingOnly = TRUE)
  chosen <- if (length(args)) as.integer(args) else seq_along(PARTS)
  for (k in chosen) { cat(sprintf("--- part %d\n", k)); PARTS[[k]]() }
}
