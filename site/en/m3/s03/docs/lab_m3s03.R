# Module 3, session 3.3 — The networks against the benchmark.
# Computer lab in base R: MLP, LSTM, Transformer block, gradients and Adam written by hand;
# same output as the Python program (PyTorch).
#
#     Rscript lab_m3s03.R        runs the seven parts (a few minutes)
#     Rscript lab_m3s03.R 4      runs part 4 only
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
# (order 2, chosen in session 3.2 on the validation period).
# Here t = 1 is January of the first year; r[t + 1] is the Ramadan share of month t.
regressors <- function(y, r, ram, t) {
  x <- c(diag(12)[(t - 1) %% 12 + 1, ], y[t - 1], y[t - 2])
  if (ram) c(x, r[t + 1], r[t]) else x
}
ols <- function(y, r, ram, end) {
  d <- 4                                                # April 2002: first month whose two lags are known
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
make_data <- function(kind, z, T) {
  if (kind == "mlp") return(list(X = t(sapply(T, function(t) flat(z, t))), Y = z[T + 1]))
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
START <- list(mlp = mlp_start, lstm = lstm_start, tr = tr_start)
GRAD <- list(mlp = mlp_gradient, lstm = lstm_gradient, tr = tr_gradient)
net_output <- function(kind, P, X) switch(kind, mlp = mlp_forward(P, X)$s, lstm = lstm_forward(P, X)$s,
                                      tr = sapply(1:dim(X)[1], function(i) block(P, X[i, , ])$s))

# Adam (step 0.01), 300 steps on the estimation windows (179; fewer if start > FIRST); every 10 steps, RMSE on the
# validation period (36 windows); we keep the weights of the best step (early stopping). Trained networks stay in memory.
.nets <- new.env()
train <- function(kind, seed, start = FIRST) {
  key <- paste(kind, seed, start)
  if (!is.null(.nets[[key]])) return(.nets[[key]])
  De <- make_data(kind, Z, start:(NE - 1)); Dv <- make_data(kind, Z, NE:(NV - 1))
  P <- START[[kind]](seed); m1 <- lapply(P, function(p) 0 * p); m2 <- m1; best <- list(rv = Inf); trace <- NULL
  for (k in 1:300) {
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
    x <- if (R$kind == "mlp") matrix(flat(za, t), 1) else array(seq_(za, t), c(1, L, 4))
    z <- c(z, net_output(R$kind, R$P, x))
  }
  z[length(z)] * SD + MU
}

SEEDS <- 3301:3305
chosen_seed <- function(kind) SEEDS[which.min(sapply(SEEDS, function(g) train(kind, g)$val))]
LABELS <- c(mlp = "MLP", lstm = "LSTM", tr = "Transformer")

errors <- function(name, h) {
  org <- NV:(N - h)
  if (name == "naive") return(sapply(org, function(o) pi[o + h] - pi[o]))
  if (name == "constant mean") return(sapply(org, function(o) pi[o + h] - MU))
  if (name == "seasonal naive") return(sapply(org, function(o) pi[o + h] - pi[o + h - 12]))
  if (name %in% c("seasonal AR", "seasonal AR + Ramadan")) {
    ram <- name != "seasonal AR"; b <- ols(pi, r, ram, NE)
    return(sapply(org, function(o) pi[o + h] - forecast_ar(b, r, ram, pi[1:o], h)))
  }
  R <- train(name, chosen_seed(name))
  sapply(org, function(o) pi[o + h] - forecast(R, o, h))
}

part1 <- function() {
  cat("data:", D$source, "|", N, "months\n")
  cat("mean and standard deviation of the estimation period: ", f(MU), " ", f(SD), "\n", sep = "")
  cat("estimation windows, validation windows: ", length(FIRST:(NE - 1)), " ", length(NE:(NV - 1)), "\n", sep = "")
  X <- seq_(Z, NE)
  for (j in 10:12) show(sprintf("target January 2018, step %d [z, sin, cos, r of the next month]", j), X[j, ])
  show("MLP input for January 2018 (12 values, sin, cos, r_t, r_(t-1))", flat(Z, NE))
  for (kind in c("mlp", "lstm", "tr")) cat(sprintf("%s: %d parameters\n", LABELS[kind], sum(lengths(START[[kind]](3301)))))
}

part2 <- function() {
  R <- train("mlp", 3301)
  for (i in c(1:5, 10, 15, 20, 25, 30)) cat(sprintf("MLP 3301, step %3d: estimation RMSE %s, validation RMSE %s\n", R$trace[i, 1], f(R$trace[i, 2]), f(R$trace[i, 3])))
  cat(sprintf("step kept %d, validation RMSE %s\n", R$step, f(R$val)))
  cat(sprintf("March 2024, forecast from February: %s | actual %s\n", f(forecast(R, 266, 1)), f(pi[267])))
}

part3 <- function() {
  for (kind in c("lstm", "tr")) {
    R <- train(kind, 3301)
    for (i in c(2, 4, 6, 8, 10, 15, 20, 25, 30)) cat(sprintf("%s 3301, step %3d: estimation RMSE %s, validation RMSE %s\n", LABELS[kind], R$trace[i, 1], f(R$trace[i, 2]), f(R$trace[i, 3])))
    cat(sprintf("%s 3301: step kept %d, validation RMSE %s\n", LABELS[kind], R$step, f(R$val)))
  }
  b <- ols(pi, r, TRUE, NE)
  cat("seasonal AR + Ramadan: estimation RMSE ", f(rmse(sapply(4:NE, function(t) pi[t] - forecast_ar(b, r, TRUE, pi[1:(t - 1)], 1)))), " (189 months)\n", sep = "")
  cat("seasonal AR + Ramadan: validation RMSE ", f(rmse(sapply((NE + 1):NV, function(t) pi[t] - forecast_ar(b, r, TRUE, pi[1:(t - 1)], 1)))), "\n", sep = "")
}

part4 <- function() {
  for (kind in c("mlp", "lstm", "tr")) {
    for (g in SEEDS) {
      R <- train(kind, g); e <- sapply(NV:(N - 1), function(o) pi[o + 1] - forecast(R, o, 1))
      cat(sprintf("%-11s seed %d: step %3d, validation %s, test at 1 month %s\n", LABELS[kind], g, R$step, f(R$val), f(rmse(e))))
    }
    cat(sprintf("%s: seed chosen on the validation period %d\n", LABELS[kind], chosen_seed(kind)))
  }
}

part5 <- function() {
  models <- c("constant mean", "naive", "seasonal naive", "seasonal AR", "seasonal AR + Ramadan", "mlp", "lstm", "tr")
  E <- list(); for (n in models) for (h in c(1, 3, 12)) E[[paste(n, h)]] <- errors(n, h)
  ram <- r[(NV:(N - 1)) + 2] > 0
  for (n in models) {
    nn <- if (n %in% names(LABELS)) LABELS[[n]] else n
    cat(sprintf("%-24s RMSE at 1, 3, 12 months: %s | 1 month, Ramadan %s, others %s\n", nn,
                paste(sapply(c(1, 3, 12), function(h) f(rmse(E[[paste(n, h)]]))), collapse = " "),
                f(rmse(E[[paste(n, 1)]][ram])), f(rmse(E[[paste(n, 1)]][!ram]))))
  }
  cat("mean error at 1 month (actual - forecast), benchmark, MLP, LSTM, Transformer: ", paste(sapply(models[5:8], function(n) f(mean(E[[paste(n, 1)]]))), collapse = " "), "\n", sep = "")
  sdev <- function(x) sqrt(mean((x - mean(x))^2)); y <- pi[(NV + 1):N]
  cat("standard deviation of the 60 forecasts at 1 month, same models, then of the 60 actual values: ",
      paste(c(sapply(models[5:8], function(n) f(sdev(y - E[[paste(n, 1)]]))), f(sdev(y))), collapse = " "), "\n", sep = "")
  cmb <- function(h) (E[[paste("mlp", h)]] + E[[paste("lstm", h)]] + E[[paste("tr", h)]]) / 3
  cat(sprintf("%s RMSE at 1, 3, 12 months: %s\n", "average of 3 networks   ", paste(sapply(c(1, 3, 12), function(h) f(rmse(cmb(h)))), collapse = " ")))
}

part6 <- function() {
  for (n in c("mlp", "lstm", "tr", "average")) {
    row <- sapply(c(1, 3, 12), function(h) {
      e <- if (n == "average") (errors("mlp", h) + errors("lstm", h) + errors("tr", h)) / 3 else errors(n, h)
      s <- diebold_mariano(e, errors("seasonal AR + Ramadan", h), h); sprintf("%s (p = %s)", f(s[1], 3), f(s[2]))
    })
    nn <- if (n %in% names(LABELS)) LABELS[[n]] else n
    cat(sprintf("%s against seasonal AR + Ramadan, h = 1, 3, 12: %s\n", nn, paste(row, collapse = "; ")))
  }
}

part7 <- function() {                          # the last 60 estimation windows (2013-2017), or all of them?
  for (kind in c("mlp", "lstm", "tr")) for (start in c(NE - 60, FIRST)) {
    t1 <- sapply(SEEDS, function(g) { R <- train(kind, g, start); rmse(sapply(NV:(N - 1), function(o) pi[o + 1] - forecast(R, o, 1))) })
    v1 <- sapply(SEEDS, function(g) train(kind, g, start)$val)
    cat(sprintf("%-11s %3d windows: mean validation %s | test at 1 month, five seeds: %s | mean %s\n", LABELS[kind], NE - start, f(mean(v1)),
                paste(f(t1), collapse = " "), f(mean(t1))))
  }
}

PARTS <- list(part1, part2, part3, part4, part5, part6, part7)
if (sys.nframe() == 0) {
  args <- commandArgs(trailingOnly = TRUE)
  chosen <- if (length(args)) as.integer(args) else seq_along(PARTS)
  for (k in chosen) { cat(sprintf("--- part %d\n", k)); PARTS[[k]]() }
}
