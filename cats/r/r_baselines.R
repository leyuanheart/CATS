# R helper for native DART (Sparse BART, Linero 2018) and SSLASSO (Rockova & George 2018).
# Usage: Rscript r_baselines.R <input_csv_X> <input_csv_y> <output_json_txt> <seed> <methods_csv>

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 5) {
  stop("Usage: Rscript r_baselines.R <X_csv> <y_csv> <out_file> <seed> <methods>")
}

x_path <- args[1]
y_path <- args[2]
out_path <- args[3]
seed <- as.integer(args[4])
methods <- strsplit(args[5], ",")[[1]]

suppressPackageStartupMessages({
  library(BART)
  library(SSLASSO)
})

# Source official Liu & Rockova (2023) TVS implementation if requested
if ("TVS_BART" %in% methods || "TVS_SSL" %in% methods) {
  script_dir <- dirname(normalizePath(sub("--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1])))
  source(file.path(script_dir, "tvs_official.R"))
}

X <- as.matrix(read.csv(x_path, header = FALSE))
y <- as.numeric(read.csv(y_path, header = FALSE)[, 1])
p <- ncol(X)

lines_out <- c()

if ("DART" %in% methods) {
  set.seed(seed)
  t0 <- proc.time()[3]
  err_msg <- ""
  fit <- tryCatch({
    BART::wbart(
      x.train = X,
      y.train = y,
      ndpost = 1000,
      nskip = 250,
      ntree = 50,
      sparse = TRUE,
      printevery = 100000
    )
  }, error = function(e) {
    err_msg <<- gsub("[\r\n]+", " ", conditionMessage(e))
    NULL
  })
  elapsed <- as.numeric(proc.time()[3] - t0)
  if (!is.null(fit)) {
    # Posterior inclusion probability (PIP): fraction of posterior draws using feature j
    pip <- as.numeric(colMeans(fit$varcount > 0))
    sel <- which(pip > 0.5) - 1L  # 0-based indices for Python
    scores <- pip
    status <- "OK"
  } else {
    sel <- integer(0)
    scores <- rep(0, p)
    status <- "ERROR"
  }
  lines_out <- c(
    lines_out,
    paste0("DART_STATUS=", status),
    paste0("DART_ERR=", err_msg),
    paste0("DART_TIME=", sprintf("%.6f", elapsed)),
    paste0("DART_SEL=", paste(sel, collapse = ",")),
    paste0("DART_SCORES=", paste(sprintf("%.6f", scores), collapse = ","))
  )
}

if ("SSLASSO" %in% methods) {
  set.seed(seed)
  t0 <- proc.time()[3]
  err_msg <- ""
  fit <- tryCatch({
    SSLASSO::SSLASSO(X, y, variance = "unknown")
  }, error = function(e) {
    err_msg <<- gsub("[\r\n]+", " ", conditionMessage(e))
    NULL
  })
  elapsed <- as.numeric(proc.time()[3] - t0)
  if (!is.null(fit)) {
    beta <- as.numeric(fit$beta[, ncol(fit$beta)])
    sel <- which(abs(beta) > 1e-8) - 1L  # 0-based
    scores <- abs(beta)
    status <- "OK"
  } else {
    sel <- integer(0)
    scores <- rep(0, p)
    status <- "ERROR"
  }
  lines_out <- c(
    lines_out,
    paste0("SSLASSO_STATUS=", status),
    paste0("SSLASSO_ERR=", err_msg),
    paste0("SSLASSO_TIME=", sprintf("%.6f", elapsed)),
    paste0("SSLASSO_SEL=", paste(sel, collapse = ",")),
    paste0("SSLASSO_SCORES=", paste(sprintf("%.6f", scores), collapse = ","))
  )
}

if ("TVS_BART" %in% methods) {
  set.seed(seed)
  t0 <- proc.time()[3]
  err_msg <- ""
  fit <- tryCatch({
    TVS(
      Y = y,
      X = X,
      selector = "bart",
      maxnrep = 300,
      stop_crit = 30,
      niter = 200,
      ntree = 10,
      a = 1,
      b = 1,
      binary_reward = TRUE
    )
  }, error = function(e) {
    err_msg <<- gsub("[\r\n]+", " ", conditionMessage(e))
    NULL
  })
  elapsed <- as.numeric(proc.time()[3] - t0)
  if (!is.null(fit)) {
    prob <- as.numeric(posterior(fit))
    sel <- which(prob > 0.5) - 1L  # 0-based
    scores <- prob
    status <- "OK"
  } else {
    sel <- integer(0)
    scores <- rep(0, p)
    status <- "ERROR"
  }
  lines_out <- c(
    lines_out,
    paste0("TVS_BART_STATUS=", status),
    paste0("TVS_BART_ERR=", err_msg),
    paste0("TVS_BART_TIME=", sprintf("%.6f", elapsed)),
    paste0("TVS_BART_SEL=", paste(sel, collapse = ",")),
    paste0("TVS_BART_SCORES=", paste(sprintf("%.6f", scores), collapse = ","))
  )
}

if ("TVS_SSL" %in% methods) {
  set.seed(seed)
  t0 <- proc.time()[3]
  err_msg <- ""
  fit <- tryCatch({
    TVS(
      Y = y,
      X = X,
      selector = "SSL",
      maxnrep = 300,
      stop_crit = 30,
      niter = 200,
      ntree = 10,
      a = 1,
      b = 1,
      binary_reward = TRUE
    )
  }, error = function(e) {
    err_msg <<- gsub("[\r\n]+", " ", conditionMessage(e))
    NULL
  })
  elapsed <- as.numeric(proc.time()[3] - t0)
  if (!is.null(fit)) {
    prob <- as.numeric(posterior(fit))
    sel <- which(prob > 0.5) - 1L  # 0-based
    scores <- prob
    status <- "OK"
  } else {
    sel <- integer(0)
    scores <- rep(0, p)
    status <- "ERROR"
  }
  lines_out <- c(
    lines_out,
    paste0("TVS_SSL_STATUS=", status),
    paste0("TVS_SSL_ERR=", err_msg),
    paste0("TVS_SSL_TIME=", sprintf("%.6f", elapsed)),
    paste0("TVS_SSL_SEL=", paste(sel, collapse = ",")),
    paste0("TVS_SSL_SCORES=", paste(sprintf("%.6f", scores), collapse = ","))
  )
}

writeLines(lines_out, con = out_path)
