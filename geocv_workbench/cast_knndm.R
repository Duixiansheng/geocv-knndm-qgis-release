# GeoCV adapter: calls the authors' CAST implementation without changing its algorithm.
args <- commandArgs(trailingOnly=TRUE)
if (length(args) != 9L) stop("Invalid adapter arguments.")
if (!requireNamespace("CAST", quietly=TRUE) || !requireNamespace("sf", quietly=TRUE))
  stop("Install R packages CAST and sf in this R installation first.")
if (as.character(utils::packageVersion("CAST")) != "1.2.0")
  stop(paste("This paper-reference mode requires CAST 1.2.0; found", utils::packageVersion("CAST")))
xy_sf <- function(path, crs) {
  q <- utils::read.csv(path)
  if (!identical(names(q),c("x","y")) || nrow(q) < 1L || any(!is.finite(as.matrix(q)))) stop("Invalid coordinates.")
  sf::st_as_sf(q, coords=c("x","y"), crs=crs)
}
crs <- sf::st_crs(paste(readLines(args[[3]],warn=FALSE),collapse="\n"))
if (is.na(crs) || isTRUE(crs$IsGeographic)) stop("Expected a valid projected CRS.")
train <- xy_sf(args[[1]],crs); target <- xy_sf(args[[2]],crs)
k <- as.integer(args[[4]]); seed <- as.integer(args[[5]])
set.seed(seed)
f <- CAST::knndm(tpoints=train,predpoints=target,k=k,clustering=args[[6]],maxp=as.numeric(args[[9]]))
if (length(f$indx_test) != k || length(f$indx_train) != k) stop("CAST did not return k test and training sets.")
fold <- integer(nrow(train))
for (j in seq_along(f$indx_test)) {
  idx <- as.integer(f$indx_test[[j]])
  if (!length(idx) || anyNA(idx) || any(idx < 1L | idx > nrow(train)) || anyDuplicated(idx) || any(fold[idx] != 0L))
    stop("CAST returned an invalid partition.")
  if (!setequal(as.integer(f$indx_train[[j]]), setdiff(seq_len(nrow(train)),idx)))
    stop("CAST training indices do not complement the test set.")
  fold[idx] <- j
}
if (any(fold == 0L) || length(f$W)!=1L || !is.finite(f$W) || f$W < 0) stop("CAST results failed validation.")
utils::write.csv(data.frame(row=seq_along(fold),fold=fold),args[[7]],row.names=FALSE)
writeLines(sprintf("%.17g",f$W),args[[8]])
