## Daily GAM of H. Filahi's PhD thesis (EDF R&D / Ecole Polytechnique, 2024), re-estimated with mgcv on PUBLIC data
## (RTE eCO2mix load, ERA5 temperature, open calendar rules from src/breaks.py).
## Usage: Rscript R/gam_these.R   (after src/download_public.py and src/prepare_data.py)
suppressMessages(library(mgcv))

d <- read.csv("data/france_daily.csv")
d$Date <- as.Date(d$Date)

## --- variables exactly as in the thesis script ---------------------------------
d$JourSemaine <- as.POSIXlt(d$Date)$wday            # thesis convention: 0 = Sunday ... 6 = Saturday
d$SemWe       <- d$JourSemaine %in% c(0, 6)
d$JourFerie   <- d$holiday
fer           <- d$Date[d$JourFerie == 1]
d$VL_jourfer  <- as.integer(d$Date %in% c(fer - 1, fer + 1))   # day before / after a holiday
d$Posan       <- d$posan
# trend doh: day index (= 1 on the first day), frozen after 2019-12-31 as in the thesis
d$doh <- pmin(as.numeric(d$Date - d$Date[1] + 1), as.numeric(as.Date("2019-12-31") - d$Date[1] + 1))
# heating / cooling terms weighted by the trend
d$toh_chauff <- pmax(d$doh * (14.9 - d$Tliss_11), 0)
d$toh_clim   <- pmax(d$doh * (d$Tliss_11 - 19), 0)
d$Load <- d$load

d$rup_11 <- d$rupture                                # 11 break classes (thesis name)
train <- d[d$Date < as.Date("2018-01-01"), ]           # 2012-2017 (public RTE data start in 2012)
test  <- d[d$Date >= as.Date("2018-01-01") & d$Date < as.Date("2020-01-01"), ]   # 2018-2019, as in the thesis

formule_jour <- Load ~ s(doh, k = 3) + s(tas) + s(Tliss) + toh_chauff + toh_clim + s(Tliss_11) +
  s(Posan, bs = "cc", k = 30, by = as.factor(SemWe)) +
  as.factor(JourSemaine):(as.factor(JourFerie) + as.factor(JourSemaine):as.factor(VL_jourfer)) +
  as.factor(rup_11) + as.factor(JourSemaine)

t0  <- Sys.time()
fit <- gam(formule_jour, data = train)
cat(sprintf("fit en %.1f s\n", as.numeric(Sys.time() - t0, units = "secs")))

p_tr <- predict(fit, train); p_te <- predict(fit, test)
mape <- function(y, p) 100 * mean(abs(y - p) / y)
rmse <- function(y, p) sqrt(mean((y - p)^2))
cat(sprintf("GAM these | MAPE train %.2f %% | MAPE test %.2f %% | RMSE test %.0f MW\n",
            mape(train$Load, p_tr), mape(test$Load, p_te), rmse(test$Load, p_te)))
cat(sprintf("R2 ajuste %.4f | deviance expliquee %.1f %%\n", summary(fit)$r.sq, 100 * summary(fit)$dev.expl))

## GAM refit on 2012-2016 only: its 2017 predictions are out-of-sample -> honest validation year for ML/hybrid tuning
fit_cv <- gam(formule_jour, data = train[train$Date < as.Date("2017-01-01"), ])
p_cv   <- predict(fit_cv, train)
cat(sprintf("GAM fit 2012-2016 | MAPE validation 2017 %.2f %%\n",
            mape(train$Load[train$Date >= as.Date("2017-01-01")], p_cv[train$Date >= as.Date("2017-01-01")])))

write.csv(data.frame(Date = format(c(train$Date, test$Date)),
                     split = c(rep("train", nrow(train)), rep("test", nrow(test))),
                     load = c(train$Load, test$Load), pred_gam = c(p_tr, p_te), pred_gam_cv = c(p_cv, predict(fit_cv, test))),
          "data/pred_gam_these.csv", row.names = FALSE)
