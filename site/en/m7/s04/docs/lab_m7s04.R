# ============================================================================================
#  Module 7, session 7.4 — Learning from few pictures
#  Reuse a network already trained on other items: keep its stages, estimate again only the last layer
#  Part 1: made-up numbers; 2 to 7: REAL pictures (Fashion-MNIST, Zalando, 2017); the movement of the objects is SIMULATED
#  Hicham Kebieche — University of Béjaïa          Base R
#  Rscript lab_m7s04.R        all parts (a few minutes);   Rscript lab_m7s04.R 3    one part only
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

# The pictures, one per row: 12,000 fashion items, 28 x 28 pixels, from 0 (black) to 1 (white), stored line after line. 6,000 to learn, 2,000 to tune, 4,000 to test.
CLASSES <- c("t-shirt", "trousers", "pullover", "dress", "coat", "sandal", "shirt", "sneaker", "bag", "ankle boot")
file <- gzfile("articles.gz", "rb"); bytes <- matrix(readBin(file, "integer", 12000 * 785, size = 1, signed = FALSE), 785); close(file)
ITEM <- bytes[1, ]; PIXELS <- t(bytes[-1, ]) / 255; rm(bytes)
LEARN <- 1:6000; TUNE <- 6001:8000; TEST <- 8001:12000

# Three experiments. In each one, the source network has learnt some items; it has never been shown the "target" items.
TARGETS <- list(A = c(0, 5, 8, 9), B = c(2, 3, 4, 6, 9), C = c(1, 3, 4, 7, 8))

# Move the objects: each picture is pushed at random, by 0 to 5 pixels, in both directions. Black comes in from the borders.
push <- function(X, seed, m = 5) {
  n <- nrow(X); d <- matrix(floor((2 * m + 1) * uniforms(seed, 2 * n)), 2) - m; S <- matrix(0, n, 784); line <- rep(0:27, each = 28); col <- rep(0:27, 28)
  for (a in -m:m) for (b in -m:m) {
    q <- which(d[1, ] == a & d[2, ] == b); ok <- which(line - a >= 0 & line - a < 28 & col - b >= 0 & col - b < 28)
    if (length(q)) S[q, ok] <- X[q, ok - 28 * a - b]
  }
  S
}

# Where to read in the picture? Picture: c tables of n x n pixels, end to end. One row per position of the filter (or of the 2 x 2 square), one column per pixel read.
read_conv <- function(n, c, k = 3) {
  p <- 0:(n - k); base <- rep(p, each = length(p)) * n + rep(p, length(p)) + 1; L <- NULL
  for (t in 0:(c - 1)) for (a in 0:(k - 1)) for (b in 0:(k - 1)) L <- cbind(L, base + t * n * n + a * n + b)
  L
}
read_squares <- function(n, c) {
  p <- 2 * (0:(n %/% 2 - 1)); base <- rep(p, each = length(p)) * n + rep(p, length(p)) + 1; base <- as.vector(outer(base, (0:(c - 1)) * n * n, "+"))
  cbind(base, base + 1, base + n, base + n + 1, deparse.level = 0)
}

# The source network: three stages (16, 32, 64 filters), then the maximum of each of the last 64 tables. A picture becomes 64 features.
PLAN <- list(c(28, 1, 16), c(13, 16, 32), c(5, 32, 64))  # size of the tables read, how many, number of filters
SOURCES <- read.csv("sources.csv")
trained_network <- function(name) lapply(1:3, function(j) { p <- PLAN[[j]]; e <- 9 * p[2]; v <- SOURCES$weight[SOURCES$network == name & SOURCES$layer == j]; list(W = matrix(v[1:(e * p[3])], e), b = v[-(1:(e * p[3]))]) })
# The control: the same network, never trained (random weights).
random_network <- function(seed = 7400) { N <- normals(seed, 25000); i <- 0; lapply(PLAN, function(p) { e <- 9 * p[2]; W <- matrix(N[i + 1:(e * p[3])], e) * sqrt(2 / e); i <<- i + e * p[3]; list(W = W, b = rep(0, p[3])) }) }
WHERE <- lapply(PLAN, function(p) read_conv(p[1], p[2])); SQUARES <- lapply(PLAN[1:2], function(p) read_squares(p[1] - 2, p[3]))
features <- function(M, X) {
  do.call(rbind, lapply(split(seq_len(nrow(X)), (seq_len(nrow(X)) - 1) %/% 500), function(i) {
    Z <- X[i, , drop = FALSE]; n <- length(i)
    for (j in 1:3) {
      A <- Z[, WHERE[[j]]]; dim(A) <- c(n * nrow(WHERE[[j]]), ncol(WHERE[[j]])); A <- A %*% M[[j]]$W + rep(M[[j]]$b, each = nrow(A)); A <- A * (A > 0)
      if (j < 3) { dim(A) <- c(n, length(A) / n); C <- SQUARES[[j]]; Z <- pmax(A[, C[, 1], drop = FALSE], A[, C[, 2], drop = FALSE], A[, C[, 3], drop = FALSE], A[, C[, 4], drop = FALSE]) }
      else { dim(A) <- c(n, 9, 64); Z <- A[, 1, ]; for (p in 2:9) Z <- pmax(Z, A[, p, ]); Z <- matrix(Z, n) }
    }
    Z
  }))
}

# The last layer: one penalised regression per class (session 7.2). The penalty is chosen by leaving one picture out, each in turn.
last_layer <- function(Z, y, K, L = 10^(-6:1)) {
  n <- nrow(Z); m <- colMeans(Z); Y <- outer(y, 0:(K - 1), "==") + 0; q <- colMeans(Y); A <- Z - rep(m, each = n); e <- eigen(tcrossprod(A), symmetric = TRUE); v <- pmax(e$values, 0); U <- e$vectors
  r <- sapply(L * max(v), function(l) { H <- U %*% (t(U) * (v / (v + l))) + 1 / n; sum(((Y - H %*% Y) / (1 - diag(H)))^2) })  # H, the "hat" matrix: predictions = H y
  l <- L[which.min(r)] * max(v); b <- crossprod(A, U %*% (crossprod(U, Y - rep(q, each = n)) / (v + l)))
  function(Q) max.col((Q - rep(m, each = nrow(Q))) %*% b + rep(q, each = nrow(Q)), "first") - 1
}

# Twenty draws: k labelled pictures per class, taken at random. Returns a list of picture numbers.
draws <- function(target, k, seed = 7410, times = 20) {
  U <- matrix(uniforms(seed, 8000 * times), 8000); lapply(seq_len(times), function(t) { o <- order(U[, t]); unlist(lapply(target, function(c) o[ITEM[o] == c][1:k])) })
}
# The success rate, for each draw, of a linear model applied to the variables Z.
trials <- function(Z, name, k, times = 20) {
  target <- TARGETS[[name]]; test <- TEST[ITEM[TEST] %in% target]; truth <- match(ITEM[test], target) - 1; Q <- Z[test, ]; y <- rep(seq_along(target) - 1, each = k)
  sapply(draws(target, k, times = times), function(i) 100 * mean(last_layer(Z[i, ], y, length(target))(Q) == truth))
}
PUSHED <- push(PIXELS, 7405); done <- new.env()
variables <- function(what, name, X, key) {  # compute the features only once
  if (what == "pixels") return(X)
  c <- paste(what, if (what == "trained") name, key); if (is.null(done[[c]])) done[[c]] <- features(if (what == "trained") trained_network(name) else random_network(), X); done[[c]]
}
row <- function(v, k = 0) paste(f(v, k), collapse = " ")
spread <- function(v) sqrt(mean((v - mean(v))^2))
# A table: three sets of variables, five numbers of labels.
table_of <- function(X, key, K = c(5, 10, 20, 50, 100)) {
  say("labels per class: ", paste(K, collapse = " "))
  for (what in c("pixels", "random", "trained")) { r <- lapply(K, function(k) trials(variables(what, "A", X, key), "A", k)); say(what, ": mean ", row(sapply(r, mean), 1), "; standard deviation ", row(sapply(r, spread), 1)) }
}

part1 <- function() {
  z <- c(1, 2, 4, 5); y <- c(0, 0, 1, 1); a <- z - mean(z)
  for (l in c(0, 5)) { p <- sum(a * (y - mean(y))) / (sum(a * a) + l); c <- mean(y) - p * mean(z); say("penalty ", l, ": slope ", f(p), ", constant ", f(c), ", prediction for z = 3.5: ", f(c + p * 3.5)) }
  e <- 0 - (-0.4 + 0.3 * 1); h <- 1 / 4 + 4 / 10; say("picture 1 left out: ordinary error ", f(e), ", weight h ", f(h), ", error without it ", f(e / (1 - h), 3))
}

part2 <- function() {
  n <- sapply(trained_network("A"), function(c) length(c$W) + length(c$b)); say("weights kept, per stage: ", row(n), "; in all ", sum(n), "; features per picture: 64")
  say("weights estimated again for 4 classes: ", 4 * 65); for (n in names(TARGETS)) say("experiment ", n, ", new items: ", paste(CLASSES[TARGETS[[n]] + 1], collapse = ", "))
}

part3 <- function() {
  table_of(PIXELS, "centred")
}

part4 <- function() {
  table_of(PUSHED, "pushed")
}

# Multiply your pictures: four pushed copies of each labelled picture.
part5 <- function() {
  M <- trained_network("A"); target <- TARGETS$A; Z <- variables("trained", "A", PUSHED, "pushed"); test <- TEST[ITEM[TEST] %in% target]; truth <- match(ITEM[test], target) - 1
  for (k in c(5, 10, 20)) {
    I <- draws(target, k)
    r <- sapply(seq_along(I), function(t) { i <- I[[t]]; C <- features(M, push(PUSHED[rep(i, 4), ], 7420000 + 1000 * k + 37 * (t - 1), 3)); 100 * mean(last_layer(rbind(Z[i, ], C), rep(rep(0:3, each = k), 5), 4)(Z[test, ]) == truth) })
    say(k, " labels per class, with four pushed copies: mean ", f(mean(r), 1), ", standard deviation ", f(spread(r), 1))
  }
}

part6 <- function() {
  L <- list("centred" = PIXELS, "pushed" = PUSHED)
  for (name in names(TARGETS)) for (key in names(L)) say("experiment ", name, ", pictures ", key, ", 20 labels: pixels, random, trained ", row(sapply(c("pixels", "random", "trained"), function(q) mean(trials(variables(q, name, L[[key]], key), name, 20))), 1))
}

part7 <- function() {
  for (k in c(5, 20)) {
    a <- trials(PUSHED, "A", k); b <- trials(variables("trained", "A", PUSHED, "pushed"), "A", k)
    say(k, " labels, twenty draws: pixels from ", f(min(a), 1), " to ", f(max(a), 1), ", trained from ", f(min(b), 1), " to ", f(max(b), 1), "; trained wins ", sum(b > a), " times out of 20")
  }
}

PARTS <- list(part1, part2, part3, part4, part5, part6, part7)
if (sys.nframe() == 0) {
  args <- commandArgs(trailingOnly = TRUE); chosen <- if (length(args)) as.integer(args) else 1:7
  for (k in chosen) { cat(sprintf("--- part %d\n", k)); PARTS[[k]]() }
}
