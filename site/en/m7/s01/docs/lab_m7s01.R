# ============================================================================================
#  Module 7, session 7.1 — A picture is a table of numbers
#  Read a picture as numbers: mean, contrast, distance, neighbours, resolution, principal components
#  Part 1: made-up numbers; 2, 4, 5, 6, 7: REAL pictures (Fashion-MNIST, Zalando, 2017); 3: counting; 5: SIMULATED lighting
#  Hicham Kebieche — University of Béjaïa          Base R
#  Rscript lab_m7s01.R        all parts (a few minutes);   Rscript lab_m7s01.R 3    one part only
# ============================================================================================
invisible(suppressWarnings(Sys.setlocale("LC_CTYPE", "C.UTF-8")))
f <- function(v, k = 2) sprintf(paste0("%.", k, "f"), ifelse(abs(v) < 0.5 * 10^-k, 0, v))
say <- function(...) cat(..., "\n", sep = "")

# The pictures, one per row: 12,000 fashion items, 28 x 28 pixels, from 0 (black) to 1 (white), stored line after line. 6,000 to learn, 2,000 to tune, 4,000 to test.
CLASSES <- c("t-shirt", "trousers", "pullover", "dress", "coat", "sandal", "shirt", "sneaker", "bag", "ankle boot")
file <- gzfile("articles.gz", "rb"); bytes <- matrix(readBin(file, "integer", 12000 * 785, size = 1, signed = FALSE), 785); close(file)
ITEM <- bytes[1, ]; PIXELS <- t(bytes[-1, ]) / 255; rm(bytes)
LEARN <- 1:6000; TUNE <- 6001:8000; TEST <- 8001:12000

# Mean and contrast (standard deviation of the pixels) of each picture; and the standardised picture.
brightness <- function(X) rowMeans(X)
contrast <- function(X) sqrt(rowMeans((X - rowMeans(X))^2))
standardise <- function(X) (X - brightness(X)) / contrast(X)

# Squared distances between each row of A and each row of B: |a|2 + |b|2 - 2 a.b
distances <- function(A, B) outer(rowSums(A^2), rowSums(B^2), "+") - 2 * tcrossprod(A, B)

# The mean item of each class; a picture gets the class of the nearest mean item.
mean_items <- function(X, y) t(sapply(0:9, function(c) colMeans(X[y == c, , drop = FALSE])))
by_mean <- function(X, y, Q) max.col(-distances(Q, mean_items(X, y)), "first") - 1

# The k nearest neighbours: they vote. If there is a tie, the smallest class wins.
by_neighbours <- function(X, y, Q, k = 5) {
  D <- t(distances(Q, X)); v <- sapply(seq_len(ncol(D)), function(i) { d <- D[, i]; p <- which(d <= sort(d, partial = k)[k]); y[p[order(d[p])][1:k]] })
  v <- matrix(v, k); max.col(sapply(0:9, function(c) colSums(v == c)), "first") - 1
}
correct <- function(r, where = TEST) 100 * mean(r == ITEM[where])

# Lower the resolution: the mean of each k x k square.
shrink <- function(X, k) {
  n <- 28 %/% k; square <- rep((0:27) %/% k, each = 28) * n + rep((0:27) %/% k, 28)
  sapply(0:(n^2 - 1), function(j) rowMeans(X[, square == j, drop = FALSE]))
}

# Principal components: the directions in which pictures vary the most. Returns the mean, the directions (in columns) and the variances.
components <- function(X) { m <- colMeans(X); e <- eigen(crossprod(X - rep(m, each = nrow(X))) / nrow(X), symmetric = TRUE); list(m = m, U = e$vectors, v = e$values) }
row <- function(v, k = 0) paste(f(v, k), collapse = " ")

part1 <- function() {
  A <- rep(c(2, 2, 6, 6), 4); B <- rep(c(1, 1, 3, 3), 4); C <- rep(4, 16); L <- list("A" = A, "B, less light" = B, "C, all grey" = C)
  for (n in names(L)) say("picture ", n, ": mean ", f(mean(L[[n]]), 0), ", contrast ", f(contrast(t(L[[n]])), 0))
  a <- standardise(t(A)); b <- standardise(t(B)); d <- function(a, b) sqrt(distances(rbind(as.vector(a)), rbind(as.vector(b))))
  say("A standardised, one line: ", row(a[1:4]), "; B standardised, one line: ", row(b[1:4]))
  say("distance from A to B ", f(d(A, B)), "; from A to C ", f(d(A, C)), "; from standardised A to standardised B ", f(d(a, b)))
  L <- list(red = c(255, 0, 0), green = c(0, 255, 0), blue = c(0, 0, 255), yellow = c(255, 255, 0)); for (n in names(L)) say(n, ": grey ", f(sum(c(0.299, 0.587, 0.114) * L[[n]]), 0))
}

part2 <- function() for (c in 0:9) {
  Z <- PIXELS[LEARN, ][ITEM[LEARN] == c, ]
  say(CLASSES[c + 1], ": mean ", f(mean(brightness(Z))), ", contrast ", f(mean(contrast(Z))), ", black pixels ", f(100 * mean(Z == 0), 0), "%")
}

part3 <- function() {
  L <- list("fashion item" = c(28, 28, 1), "colour thumbnail" = c(224, 224, 3), "phone photo" = c(3000, 4000, 3))
  for (n in names(L)) say(n, ": ", L[[n]][1], " x ", L[[n]][2], " pixels, ", L[[n]][3], " table(s), ", f(prod(L[[n]]), 0), " numbers, ", f(prod(L[[n]]) / 1e6, 3), " MB")
}

part4 <- function() {
  X <- PIXELS[LEARN, ]; y <- ITEM[LEARN]; say("nearest mean item: correct on the test ", f(correct(by_mean(X, y, PIXELS[TEST, ])), 1), "%")
  L <- c(1, 3, 5, 10, 20); r <- sapply(L, function(k) correct(by_neighbours(X, y, PIXELS[TUNE, ], k), TUNE)); k <- L[which.max(r)]
  say("neighbours 1 3 5 10 20, correct on the tuning set: ", row(r, 1), "; choice ", k); r <- by_neighbours(X, y, PIXELS[TEST, ], k)
  say(k, " neighbours: correct on the test ", f(correct(r), 1), "%")
  say("   ", paste(CLASSES, f(100 * sapply(0:9, function(j) mean(r[ITEM[TEST] == j] == j)), 0), collapse = ", "))
}

# Another lighting: each pixel is multiplied by a, then b is added. Only the test pictures change.
part5 <- function() {
  X <- PIXELS[LEARN, ]; y <- ITEM[LEARN]
  for (e in list(c(1, 0), c(0.5, 0), c(0.25, 0), c(0.5, 0.5))) {
    Q <- e[1] * PIXELS[TEST, ] + e[2]
    say("pixel x ", f(e[1]), " + ", f(e[2]), ": raw pixels ", f(correct(by_neighbours(X, y, Q)), 1), "%; standardised pictures ", f(correct(by_neighbours(standardise(X), y, standardise(Q))), 1), "%")
  }
}

part6 <- function() for (k in c(1, 2, 4, 7, 14, 28)) {
  n <- 28 %/% k; r <- by_neighbours(shrink(PIXELS[LEARN, ], k), ITEM[LEARN], shrink(PIXELS[TEST, ], k))
  say(n, " x ", n, " pixels, ", n^2, " numbers: correct on the test ", f(correct(r), 1), "%")
}

part7 <- function() {
  X <- PIXELS[LEARN, ]; Q <- PIXELS[TEST, ]; e <- components(X); p <- 100 * cumsum(e$v) / sum(e$v)
  say("components for 50 80 90 95 % of the variance: ", paste(sapply(c(50, 80, 90, 95), function(s) sum(p < s) + 1), collapse = " "))
  for (q in c(2, 5, 10, 20, 50, 100)) {
    Z <- lapply(list(X, Q), function(A) (A - rep(e$m, each = nrow(A))) %*% e$U[, 1:q])
    say(q, " components: ", f(p[q], 1), "% of the variance, correct on the test ", f(correct(by_neighbours(Z[[1]], ITEM[LEARN], Z[[2]])), 1), "%")
  }
}

PARTS <- list(part1, part2, part3, part4, part5, part6, part7)
if (sys.nframe() == 0) {
  args <- commandArgs(trailingOnly = TRUE); chosen <- if (length(args)) as.integer(args) else 1:7
  for (k in chosen) { cat(sprintf("--- part %d\n", k)); PARTS[[k]]() }
}
