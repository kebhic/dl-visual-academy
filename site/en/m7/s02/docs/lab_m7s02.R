# ============================================================================================
#  Module 7, session 7.2 — Convolution
#  A small filter that slides over the picture: compute it, count its weights, learn it with a regression, then use it to classify
#  Part 1: made-up numbers; 2, 4, 6, 7: REAL pictures (Fashion-MNIST, Zalando, 2017); 3: counting; 5: real pictures, SIMULATED noise
#  Hicham Kebieche — University of Béjaïa          Base R
#  Rscript lab_m7s02.R        all parts (about two minutes);   Rscript lab_m7s02.R 3    one part only
# ============================================================================================
invisible(suppressWarnings(Sys.setlocale("LC_CTYPE", "C.UTF-8")))
f <- function(v, k = 2) sprintf(paste0("%.", k, "f"), ifelse(abs(v) < 0.5 * 10^-k, 0, v))
say <- function(...) cat(..., "\n", sep = "")

# Park and Miller generator: x <- 16807 x mod (2^31 - 1); ten values thrown away. Uniform numbers, then normal ones (Box and Muller).
uniforms <- function(seed, n) {
  x <- seed; u <- numeric(n + 10)
  for (i in seq_len(n + 10)) { x <- (16807 * x) %% 2147483647; u[i] <- x / 2147483647 }
  u[-(1:10)]
}
normals <- function(seed, n) { u <- matrix(uniforms(seed, 2 * n), 2); sqrt(-2 * log(u[1, ])) * cos(2 * pi * u[2, ]) }

# The pictures: 12,000 fashion items, 28 x 28 pixels, from 0 (black) to 1 (white). 6,000 to learn, 2,000 to tune, 4,000 to test.
CLASSES <- c("t-shirt", "trousers", "pullover", "dress", "coat", "sandal", "shirt", "sneaker", "bag", "ankle boot")
file <- gzfile("articles.gz", "rb"); bytes <- matrix(readBin(file, "integer", 12000 * 785, size = 1, signed = FALSE), 785); close(file)
ITEM <- bytes[1, ]; PICTURES <- aperm(array(bytes[-1, ] / 255, c(28, 28, 12000)), c(3, 2, 1)); rm(bytes)  # pictures x lines x columns
LEARN <- 1:6000; TUNE <- 6001:8000; TEST <- 8001:12000

# Convolution: put the filter w on each square of the picture, multiply cell by cell, add up. X: pictures x lines x columns.
convolution <- function(X, w) {
  h <- dim(X)[2] - nrow(w) + 1; c <- dim(X)[3] - ncol(w) + 1; S <- array(0, c(dim(X)[1], h, c))
  for (a in seq_len(nrow(w))) for (b in seq_len(ncol(w))) if (w[a, b] != 0) S <- S + w[a, b] * X[, a - 1 + seq_len(h), b - 1 + seq_len(c), drop = FALSE]
  S
}

# Four edge filters written by hand: vertical, horizontal, and the two diagonals.
VERTICAL <- rbind(c(-1, 0, 1), c(-1, 0, 1), c(-1, 0, 1)); HORIZONTAL <- t(VERTICAL)
DIAGONAL <- rbind(c(0, 1, 1), c(-1, 0, 1), c(-1, -1, 0)); FILTERS <- list(VERTICAL, HORIZONTAL, DIAGONAL, DIAGONAL[, 3:1])

# Pooling: the mean (or the maximum) of each k x k square. Returns one row per picture.
pool <- function(S, k, maximum = FALSE) {
  h <- dim(S)[2] %/% k; c <- dim(S)[3] %/% k; r <- NULL
  for (a in seq_len(k)) for (b in seq_len(k)) {
    t <- S[, a + k * (seq_len(h) - 1), b + k * (seq_len(c) - 1), drop = FALSE]
    r <- if (is.null(r)) t else if (maximum) pmax(r, t) else r + t
  }
  matrix(if (maximum) r else r / k^2, dim(S)[1])
}

# The features of a picture: each filter, its positive part and its negative part, then the pooling.
features <- function(X, filters = FILTERS, k = 4, maximum = FALSE) {
  do.call(cbind, lapply(filters, function(w) { S <- convolution(X, w); cbind(pool(S * (S > 0), k, maximum), pool(-S * (S < 0), k, maximum)) }))
}
pixels <- function(X) matrix(X, dim(X)[1])
squares <- function(X) pool(X, 4)

# A linear classifier: ten regressions ("is it a bag: 0 or 1?"), with a penalty; we choose the largest of the ten answers.
classify <- function(Z, y, penalty) {
  m <- colMeans(Z); Y <- outer(y, 0:9, "==") + 0; q <- colMeans(Y); A <- Z - rep(m, each = nrow(Z))
  b <- solve(crossprod(A) + diag(penalty * nrow(A), ncol(A)), crossprod(A, Y - rep(q, each = nrow(Y))), tol = 1e-30)
  function(Q) max.col((Q - rep(m, each = nrow(Q))) %*% b + rep(q, each = nrow(Q)), "first") - 1
}
# The penalty is chosen on the 2,000 tuning pictures, never on the test.
train <- function(see, X = PICTURES[LEARN, , ], y = ITEM[LEARN]) {
  Z <- see(X); V <- see(PICTURES[TUNE, , ]); L <- c(0.0001, 0.001, 0.01, 0.1)
  r <- sapply(L, function(a) mean(classify(Z, y, a)(V) == ITEM[TUNE])); a <- L[which.max(r)]; h <- classify(Z, y, a)
  list(h = function(X) h(see(X)), p = ncol(Z), a = a)
}

# Push the picture d columns to the right; black comes in on the left.
shift <- function(X, d) { n <- dim(X)[3]; S <- array(0, dim(X)); S[, , (d + 1):n] <- X[, , 1:(n - d)]; S }
correct <- function(h, X, y) 100 * mean(h(X) == y)
row <- function(v, k = 0) paste(f(v, k), collapse = " ")

part1 <- function() {
  x <- array(rep(c(0, 0, 1, 1, 1), each = 5), c(1, 5, 5)); L <- list(vertical = VERTICAL, horizontal = HORIZONTAL)
  for (n in names(L)) say("5 x 5 picture, ", n, " filter: ", paste(apply(convolution(x, L[[n]])[1, , ], 1, row), collapse = " | "))
  L <- list("line" = c(0, 0, 0, 1, 1, 0, 0, 0), "shifted line" = c(0, 0, 0, 0, 1, 1, 0, 0))
  for (n in names(L)) { s <- as.vector(convolution(array(L[[n]], c(1, 1, 8)), rbind(c(-1, 0, 1)))); say(n, ": response ", row(s), "; sum of the positives ", f(sum(pmax(s, 0)), 0), ", maximum ", f(max(s), 0)) }
}

# Which edges in which items? Share of vertical edges in the energy (sum of squares) of the two responses.
part2 <- function() {
  e <- lapply(list(VERTICAL, HORIZONTAL), function(w) rowSums(convolution(PICTURES[LEARN, , ], w)^2)); p <- e[[1]] / (e[[1]] + e[[2]])
  for (c in 0:9) { i <- ITEM[LEARN] == c; say(CLASSES[c + 1], ": ", sum(i), " pictures, share of vertical edges ", f(100 * mean(p[i]), 1), "%") }
}

part3 <- function() {
  for (q in list(c(5, 3, 0, 1), c(28, 3, 0, 1), c(28, 3, 1, 1), c(28, 5, 2, 1), c(28, 3, 1, 2), c(28, 2, 0, 2)))
    say("picture ", q[1], ", filter ", q[2], ", padding ", q[3], ", stride ", q[4], ": output ", (q[1] + 2 * q[3] - q[2]) %/% q[4] + 1)
  say("from 28 x 28 to 26 x 26: dense layer ", f(28 * 28 * 26 * 26 + 26 * 26, 0), " weights, one 3 x 3 filter ", 3 * 3 + 1, " weights")
}

# Shift the picture, or shift the response: it is the same thing. Pictures placed on a black 40 x 40 background, so that nothing is lost.
part4 <- function() {
  X <- array(0, c(4000, 40, 40)); X[, 7:34, 7:34] <- PICTURES[TEST, , ]; S <- convolution(X, VERTICAL); D <- convolution(shift(X, 3), VERTICAL)
  say("filter then shift, shift then filter: largest gap ", f(max(abs(shift(S, 3) - D)), 6))
  say("mean of the positive responses: largest gap ", f(max(abs(rowMeans(S * (S > 0)) - rowMeans(D * (D > 0)))), 6))
  A <- pixels(X); for (d in 1:4) { B <- pixels(shift(X, d)); say("picture and picture shifted by ", d, ": correlation of the pixels ", f(mean(sapply(1:4000, function(i) cor(A[i, ], B[i, ]))))) }
}

# Learning a filter = a regression. Each 3 x 3 square is an observation, its nine pixels are the variables, the response is y.
part5 <- function() for (n in c(1, 20)) {
  X <- PICTURES[1:n, , , drop = FALSE]; order <- function(S) as.vector(aperm(S, c(3, 2, 1)))
  Z <- do.call(cbind, lapply(1:9, function(j) { a <- (j - 1) %/% 3; b <- (j - 1) %% 3; order(X[, a + 1:26, b + 1:26, drop = FALSE]) }))
  y <- order(convolution(X, VERTICAL)) + 0.5 * normals(7250, 676 * n); V <- solve(crossprod(Z)); w <- as.vector(V %*% crossprod(Z, y))
  s <- sqrt(sum((y - Z %*% w)^2) / (length(y) - 9) * diag(V))
  say(n, " picture(s), ", length(y), " squares: filter ", paste(sapply(c(1, 4, 7), function(j) row(w[j:(j + 2)], 2)), collapse = " | "), "; standard errors from ", f(min(s), 3), " to ", f(max(s), 3))
}

part6 <- function() {
  L <- list("raw pixels" = pixels, "means of 4 x 4 squares, no filter" = squares, "four filters, then 4 x 4 means" = features)
  for (n in names(L)) {
    m <- train(L[[n]]); r <- m$h(PICTURES[TEST, , ]) == ITEM[TEST]
    say(n, ": ", m$p, " variables, penalty ", f(m$a, 4), ", correct on the test ", f(100 * mean(r), 1), "%")
    say("   ", paste(CLASSES, f(100 * sapply(0:9, function(j) mean(r[ITEM[TEST] == j])), 0), collapse = ", "))
  }
}

# The test pictures are pushed to the right. The models do not change.
part7 <- function() {
  L <- list("raw pixels" = pixels, "filters, 4 x 4 means" = features, "filters, 13 x 13 means" = function(X) features(X, k = 13))
  for (n in names(L)) { h <- train(L[[n]])$h; say(n, ", shift 0 1 2 3 4: ", row(sapply(0:4, function(d) correct(h, shift(PICTURES[TEST, , ], d), ITEM[TEST])), 1)) }
}

PARTS <- list(part1, part2, part3, part4, part5, part6, part7)
if (sys.nframe() == 0) {
  args <- commandArgs(trailingOnly = TRUE); chosen <- if (length(args)) as.integer(args) else 1:7
  for (k in chosen) { cat(sprintf("--- part %d\n", k)); PARTS[[k]]() }
}
