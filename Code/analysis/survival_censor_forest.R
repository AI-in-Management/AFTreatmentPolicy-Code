#!/usr/bin/env Rscript
# One persistent process fits the prespecified patient-held-out censor forests.
suppressPackageStartupMessages(library(grf))
suppressPackageStartupMessages(library(jsonlite))

fit_request <- function(job) {
  x <- as.matrix(job$x)
  xt <- as.matrix(job$x_test)
  y <- as.numeric(job$time)
  event <- as.integer(job$event)
  test_time <- as.numeric(job$test_time)
  horizon <- as.numeric(job$horizon)
  patients <- as.character(job$patients)
  test_patients <- as.character(job$test_patients)
  if (length(intersect(patients, test_patients))) stop("Censor prediction patients overlap training")
  if (nrow(x) != length(y) || nrow(xt) != length(test_time)) stop("Censor rows are not aligned")
  if (any(!is.finite(x)) || any(!is.finite(xt))) stop("Censor features must already be training-imputed")
  # Restoration is censoring for the censor-time model. Administrative follow-up
  # at H contributes to risk sets, but is not an early censoring event.
  d <- as.integer(event == 0L & y < horizon)
  if (!any(d)) return(list(g=rep(1, nrow(xt)), g_horizon=rep(1, nrow(xt)), early_events=0L))
  fit <- survival_forest(
    X=x, Y=y, D=d, clusters=as.integer(factor(patients)),
    equalize.cluster.weights=FALSE, num.trees=as.integer(job$trees),
    min.node.size=as.integer(job$min_node_size), sample.fraction=0.5,
    honesty=TRUE, honesty.fraction=0.5, honesty.prune.leaves=TRUE,
    alpha=0.05, compute.oob.predictions=FALSE,
    seed=as.integer(job$seed), num.threads=as.integer(job$threads)
  )
  predicted <- predict(fit, newdata=xt, prediction.type="Kaplan-Meier", num.threads=as.integer(job$threads))
  times <- as.numeric(predicted$failure.times)
  curves <- as.matrix(predicted$predictions)
  if (nrow(curves) != nrow(xt) || ncol(curves) != length(times)) stop("Censor curve shape mismatch")
  # Strictly earlier failure times implement G(U-), including event/censor ties.
  positions <- vapply(test_time, function(t) sum(times < t), integer(1))
  g <- rep(1, nrow(xt))
  use <- which(positions > 0L)
  if (length(use)) g[use] <- curves[cbind(use, positions[use])]
  hpos <- sum(times < horizon)
  gh <- if (hpos == 0L) rep(1, nrow(xt)) else curves[, hpos]
  if (any(!is.finite(c(g, gh))) || any(c(g, gh) < 0 | c(g, gh) > 1)) stop("Invalid censor survival probability")
  list(g=as.numeric(g), g_horizon=as.numeric(gh), early_events=sum(d),
       train_patients=length(unique(patients)), test_patients=length(unique(test_patients)))
}

input <- file("stdin", open="r")
repeat {
  line <- readLines(input, n=1L, warn=FALSE)
  if (!length(line)) break
  result <- tryCatch({
    job <- fromJSON(line)
    if (identical(job$action, "version")) {
      list(status="ok", R=R.version.string, grf=as.character(packageVersion("grf")))
    } else list(status="ok", result=fit_request(job))
  }, error=function(e) list(status="error", message=conditionMessage(e)))
  cat(toJSON(result, auto_unbox=TRUE, digits=NA, null="null"), "\n", sep="")
  flush(stdout())
}
close(input)
