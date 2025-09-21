# install.packages(c("sandwich","lmtest","dplyr","readr"))
library(dplyr)
library(readr)
library(sandwich)
library(lmtest)

results <- read.csv("experiments/analysis/statistics-round-0.1.csv")

results <- results %>%
  mutate(
    id = as.integer(id),
    decision = as.logical(decision) %>% as.integer(),
    distorted = as.logical(distorted) %>% as.integer(),
    bayesian = as.logical(bayesian) %>% as.integer()
  ) %>%
  tidyr::drop_na(id, decision, distorted, bayesian)

m0 <- glm(decision ~ bayesian * distorted, family = binomial("logit"), data = results)

summary(m0)

vc <- vcovCL(m0, cluster = ~ id, type = "HC1")

coeftest(m0, vcov. = vc)

m1 <- glm(decision ~ bayesian * distorted + round, family = binomial("logit"), data = results)

summary(m1)

vc <- vcovCL(m1, cluster = ~ id, type = "HC1")

coeftest(m1, vcov. = vc)

m2 <- glm(decision ~ bayesian * distorted * round, family = binomial("logit"), data = results)

summary(m2)

vc <- vcovCL(m2, cluster = ~ id, type = "HC1")

coeftest(m2, vcov. = vc)

