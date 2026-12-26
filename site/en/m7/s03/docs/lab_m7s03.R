# ============================================================================================
#  Module 7, session 7.3 — A network that sees
#  A convolutional network written by hand: the forward pass, backpropagation, training, then a comparison with a logit and a dense network
#  Part 1: made-up numbers; 2: counting; 3 to 7: REAL pictures (Fashion-MNIST, Zalando, 2017)
#  Hicham Kebieche — University of Béjaïa          Base R
#  Rscript lab_m7s03.R        all parts (about ten minutes);   Rscript lab_m7s03.R 3    one part only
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

# A layer: its type, where it reads, its weights W (inputs x outputs) and its constants b. Starting weights: normal numbers x square root(2 / inputs).
build <- function(plan, seed) {
  N <- normals(seed, 90000); i <- 0; M <- list()
  for (q in plan) {
    c <- list(name = q[[1]]); e <- 0
    if (c$name == "conv") { c$where <- read_conv(q[[2]], q[[3]]); e <- 9 * q[[3]]; s <- q[[4]] }
    if (c$name == "max") c$where <- read_squares(q[[2]], q[[3]])
    if (c$name == "dense") { e <- q[[2]]; s <- q[[3]] }
    if (e > 0) { c$W <- matrix(N[i + 1:(e * s)], e) * sqrt(2 / e); c$b <- rep(0, s); i <- i + e * s }
    M[[length(M) + 1]] <- c
  }
  M
}

# The forward pass. Each layer keeps what we will need to come back. Returns the output S and the network M.
forward <- function(M, X) {
  n <- nrow(X)
  for (j in seq_along(M)) {
    c <- M[[j]]
    if (c$name == "conv") { c$P <- X[, c$where]; dim(c$P) <- c(length(c$P) / ncol(c$where), ncol(c$where)); X <- c$P %*% c$W + rep(c$b, each = nrow(c$P)); dim(X) <- c(n, length(X) / n) }
    else if (c$name == "relu") { c$active <- X > 0; X <- X * c$active }
    else if (c$name == "max") {
      c$width <- ncol(X); Q <- X[, c$where[, 1], drop = FALSE]; c$which <- matrix(1, n, ncol(Q))
      for (k in 2:4) { A <- X[, c$where[, k], drop = FALSE]; more <- A > Q; Q[more] <- A[more]; c$which[more] <- k }
      X <- Q
    }
    else { c$P <- X; X <- X %*% c$W + rep(c$b, each = n) }
    M[[j]] <- c
  }
  list(S = X, M = M)
}

# The backward pass: D is the derivative of the loss with respect to the output of the layer. Record the derivatives of the weights, then go back up.
backward <- function(M, D) {
  n <- nrow(D)
  for (j in rev(seq_along(M))) {
    c <- M[[j]]
    if (c$name == "conv") {
      dim(D) <- c(nrow(c$P), ncol(c$W)); c$dW <- crossprod(c$P, D); c$db <- colSums(D)
      if (j > 1) {
        Q <- tcrossprod(D, c$W); D <- matrix(0, n, max(c$where))
        for (k in seq_len(ncol(Q))) D[, c$where[, k]] <- D[, c$where[, k]] + Q[, k]
      }
    }
    else if (c$name == "relu") D <- D * c$active
    else if (c$name == "max") { Q <- D; D <- matrix(0, n, c$width); for (k in 1:4) D[, c$where[, k]] <- Q * (c$which == k) }
    else { c$dW <- crossprod(c$P, D); c$db <- colSums(D); D <- tcrossprod(D, c$W) }
    M[[j]] <- c
  }
  M
}

# Ten scores -> ten probabilities (softmax) -> the loss: minus the logarithm of the probability of the right class. Also returns the derivative.
loss <- function(S, y) { E <- exp(S - do.call(pmax, as.data.frame(S))); p <- E / rowSums(E); list(l = -mean(log(p[cbind(seq_along(y), y + 1)])), D = (p - outer(y, 0:9, "==")) / length(y)) }
predict <- function(M, X) unlist(lapply(split(seq_len(nrow(X)), (seq_len(nrow(X)) - 1) %/% 1000), function(i) max.col(forward(M, X[i, , drop = FALSE])$S, "first") - 1), use.names = FALSE)
correct <- function(M, X, rows) 100 * mean(predict(M, X[rows, ]) == ITEM[rows])

# Training: twelve epochs, batches of 100 pictures, Adam optimiser (session 1.5), a step that gets smaller. Returns the network and its history.
train <- function(plan, X = PIXELS, seed = 7300, epochs = 12, step = 0.01) {
  M <- build(plan, seed); h <- NULL; t <- 0; U <- matrix(uniforms(seed + 730000, 6000 * epochs), 6000); m <- v <- lapply(M, function(c) list(W = 0, b = 0))
  for (e in seq_len(epochs)) {
    shuffle <- order(U[, e]); L <- 0
    for (i in seq(1, 6000, 100)) {
      q <- shuffle[i:(i + 99)]; t <- t + 1; s <- forward(M, X[q, ]); l <- loss(s$S, ITEM[q]); M <- backward(s$M, l$D); L <- L + l$l / 60
      for (j in seq_along(M)) if (!is.null(M[[j]]$W)) for (a in c("W", "b")) {
        d <- M[[j]][[paste0("d", a)]]; m[[j]][[a]] <- 0.9 * m[[j]][[a]] + 0.1 * d; v[[j]][[a]] <- 0.999 * v[[j]][[a]] + 0.001 * d^2
        M[[j]][[a]] <- M[[j]][[a]] - step * (1 - (e - 1) / epochs) * (m[[j]][[a]] / (1 - 0.9^t)) / (sqrt(v[[j]][[a]] / (1 - 0.999^t)) + 1e-8)
      }
    }
    h <- rbind(h, c(L, correct(M, X, TUNE)))
  }
  list(M = M, h = h)
}

# The three networks: a logit (one layer), a dense network (one hidden layer of 100 neurons), a convolutional network.
LOGIT <- list(list("dense", 784, 10)); DENSE <- list(list("dense", 784, 100), list("relu"), list("dense", 100, 10))
CONV <- list(list("conv", 28, 1, 8), list("relu"), list("max", 26, 8), list("conv", 13, 8, 16), list("relu"), list("max", 11, 16), list("dense", 400, 10))
SHUFFLED <- (0:783 * 295) %% 784 + 1  # the pixels, shuffled in the same way in all the pictures (session 7.1)
done <- new.env()
network <- function(name, plan, X = PIXELS) { if (is.null(done[[name]])) done[[name]] <- train(plan, X); done[[name]] }  # train each network only once
count_weights <- function(M) sum(sapply(M, function(c) length(c$W) + length(c$b)))
shift <- function(X, d) { A <- array(X, c(nrow(X), 28, 28)); S <- array(0, dim(A)); S[, (d + 1):28, ] <- A[, 1:(28 - d), ]; matrix(S, nrow(X)) }
row <- function(v, k = 0) paste(f(v, k), collapse = " ")

part1 <- function() {
  x <- c(0, 2, 1); w <- c(1, 0.5); v <- 2; y <- 4
  for (moment in c("start", "after one step")) {
    s <- c(sum(w * x[1:2]), sum(w * x[2:3])); k <- which.max(s); r <- v * s[k] - y
    say(moment, ": responses ", row(s, 2), ", maximum ", f(s[k]), ", output ", f(v * s[k]), ", loss ", f(r^2 / 2, 3))
    dw <- r * v * x[k:(k + 1)]; dv <- r * s[k]; say("   derivatives: filter ", row(dw, 2), ", last weight ", f(dv)); w <- w - 0.01 * dw; v <- v - 0.01 * dv
  }
}

part2 <- function() {
  M <- build(CONV, 7300); X <- PIXELS[1, , drop = FALSE]; say("input: 1 table of 28 x 28, 784 numbers")
  t <- c("8 tables of 26 x 26", "", "8 tables of 13 x 13", "16 tables of 11 x 11", "", "16 tables of 5 x 5", "10 scores")
  for (j in 1:7) { X <- forward(M[j], X)$S; if (t[j] != "") say(M[[j]]$name, ": ", t[j], ", ", ncol(X), " numbers, ", count_weights(M[j]), " weights") }
  say("weights in all: convolutions ", count_weights(M), ", logit ", count_weights(build(LOGIT, 1)), ", dense ", count_weights(build(DENSE, 1)))
}

# Is the backpropagation right? Move a weight by a hair, and watch the loss move. A really thin hair (one ten-millionth): the maximum has corners.
part3 <- function() {
  M <- build(CONV, 7300); X <- PIXELS[1:20, ]; y <- ITEM[1:20]; s <- forward(M, X); G <- backward(s$M, loss(s$S, y)$D); labels <- c("first convolution", "second convolution", "dense layer")
  move <- function(j, i, h) { M[[j]]$W[i, 3] <- M[[j]]$W[i, 3] + h; loss(forward(M, X)$S, y)$l }
  for (n in 1:3) {
    j <- c(1, 4, 7)[n]; i <- c(2, 5, 8)
    say(labels[n], ": backpropagation ", row(G[[j]]$dW[i, 3], 5), "; by moving the weight ", row(sapply(i, function(k) (move(j, k, 1e-7) - move(j, k, -1e-7)) / 2e-7), 5))
  }
}

part4 <- function() {
  r <- network("conv", CONV); for (e in seq_len(nrow(r$h))) say("epoch ", e, ": loss ", f(r$h[e, 1], 3), ", correct on the tuning set ", f(r$h[e, 2], 1), "%")
  say("correct: learning ", f(correct(r$M, PIXELS, LEARN), 1), "%, test ", f(correct(r$M, PIXELS, TEST), 1), "%")
}

part5 <- function() {
  L <- list(logit = LOGIT, dense = DENSE, conv = CONV)
  for (n in names(L)) {
    r <- network(n, L[[n]])
    say(n, ": ", count_weights(r$M), " weights, correct: learning ", f(correct(r$M, PIXELS, LEARN), 1), "%, tuning ", f(r$h[12, 2], 1), "%, test ", f(correct(r$M, PIXELS, TEST), 1), "%")
  }
  v <- predict(r$M, PIXELS[TEST, ]) == ITEM[TEST]
  say("conv, by class: ", paste(CLASSES, f(100 * sapply(0:9, function(j) mean(v[ITEM[TEST] == j])), 0), collapse = ", "))
}

# Two tests: push the test pictures; shuffle the pixels everywhere, then learn everything again.
part6 <- function() {
  L <- list(logit = LOGIT, dense = DENSE, conv = CONV)
  for (n in names(L)) { M <- network(n, L[[n]])$M; say(n, ", shift 0 1 2 3 4: ", row(sapply(0:4, function(d) 100 * mean(predict(M, shift(PIXELS[TEST, ], d)) == ITEM[TEST])), 1)) }
  X <- PIXELS[, SHUFFLED]
  for (n in c("dense", "conv")) say(n, ", shuffled pixels: correct on the test ", f(correct(network(paste(n, "shuffled"), L[[n]], X)$M, X, TEST), 1), "%")
}

# Look at the first eight filters: their nine weights, then what we lose if we switch the filter off.
part7 <- function() {
  M <- network("conv", CONV)$M; W <- M[[1]]$W; b <- M[[1]]$b; r <- correct(M, PIXELS, TEST)
  for (j in 1:8) {
    M[[1]]$W <- W; M[[1]]$W[, j] <- 0; M[[1]]$b <- b; M[[1]]$b[j] <- 0
    say("filter ", j, ": ", paste(sapply(c(1, 4, 7), function(k) row(W[k:(k + 2), j], 2)), collapse = " | "), "; switched off: ", f(correct(M, PIXELS, TEST) - r, 1), " points")
  }
}

PARTS <- list(part1, part2, part3, part4, part5, part6, part7)
if (sys.nframe() == 0) {
  args <- commandArgs(trailingOnly = TRUE); chosen <- if (length(args)) as.integer(args) else 1:7
  for (k in chosen) { cat(sprintf("--- part %d\n", k)); PARTS[[k]]() }
}
