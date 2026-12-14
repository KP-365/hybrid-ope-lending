# Hybrid Doubly Robust Off-Policy Evaluation for Lending Under Thin Support

Code for my MSc Artificial Intelligence dissertation (Queen Mary University of London, 2026).
Supervisor: David Mguni.

## What this project does

Lenders who want to approve borrowers they used to reject must evaluate the new rule using data produced by the old one. Under thin support (very few past approvals in the target group) inverse-propensity weights explode and doubly robust (DR) estimates become unstable.

This repository builds a **known-truth thinning testbed** on 358,894 finished LendingClub loans (2007 to 2014) and tests whether **covariate-only hybrid synthetic augmentation** (Xu, 2026), using a TVAE generator, improves DR off-policy evaluation.

## Main findings

- The hybrid estimator beats standard DR only under extreme thinning (q_low ≤ 0.001) and loses at mild thinning (q_low = 0.005).
- Algebraically, the hybrid approximately reduces to halving DR's thin-band correction, which is Su et al.'s (2020) optimistic weight shrinkage at a single global λ = (1/q_low)². A half-shrink estimator with no generator matches the hybrid (p = 0.06 to 0.86).
- DR's 95% Bayesian bootstrap intervals hold 0.92 coverage at every level; the hybrid's fall as low as 0.46.

## Research questions

1. Under thin support, does covariate-only hybrid augmentation reduce DR's error?
2. Does the generator add anything beyond weight shrinkage?
3. Do Bayesian bootstrap intervals keep nominal coverage?

## Repository structure

| Path | Purpose |
|---|---|
| [`cleaning/real_data_processing.ipynb`](archive/cleaning/real_data_processing.ipynb) | Data cleaning and leak removal |
| [`XGBModel/Model1propensity.ipynb`](XGBModel/Model1propensity.ipynb) | Propensity model (approval) and leak diagnosis |
| [`XGBModel/Model2propensity.ipynb`](XGBModel/Model2propensity.ipynb) | Outcome model (repayment). Despite the file name, this is the outcome model |
| [`cutoff_check_v2.ipynb`](cutoff_check_v2.ipynb) | H3: support below credit score 660, ESS and maximum weight (Figure D1) |
| [`DM_IPS_DR_Hypothesis.ipynb`](DM_IPS_DR_Hypothesis.ipynb) | Thinning testbed, DM / IPS / DR baselines and bootstrap |
| [`hybrid_dr_generator_combined.ipynb`](hybrid_dr_generator_combined.ipynb) | Final experiment: TVAE, hybrid estimator, half-shrink, Su shrinkage, naive generator, 50-seed benchmark, unit tests, refit check |
| [`H8_rolling_test.ipynb`](H8_rolling_test.ipynb) | H8: rolling out-of-time test of propensity and outcome models |
| [`archive/`](archive/) | Earlier versions kept for transparency (not needed to reproduce results) |

## How to run

The notebooks were run on Google Colab (Python 3.13, GPU runtime for TVAE).

1. Install dependencies: `pip install -r requirements.txt`
2. Download the LendingClub data from Kaggle (see below). **Data files are not committed to this repository.**
3. Run in this order:
   1. `cleaning/real_data_processing.ipynb`
   2. `XGBModel/Model1propensity.ipynb`, then `XGBModel/Model2propensity.ipynb`
   3. `cutoff_check_v2.ipynb`
   4. `DM_IPS_DR_Hypothesis.ipynb`
   5. `hybrid_dr_generator_combined.ipynb` (the 50-seed run takes roughly 110 to 200 seconds of GPU time per seed across 250 seed-runs; results are checkpointed to Google Drive and resume after a disconnect)
   6. `H8_rolling_test.ipynb`

Final results are written to Google Drive as `bigrun_q*.csv` (one file per q_low level).

## Data

LendingClub accepted and rejected loan data (2007 to 2018), available on Kaggle:
https://www.kaggle.com/datasets/wordsforthewise/lending-club

Use is subject to the dataset's Kaggle licence. Never store API keys in notebooks; use Colab Secrets.

## Reproducibility

- 50 seeds per thinning level, q_low ∈ {0.005, 0.002, 0.001, 0.0005, 0.0001}
- torch and NumPy are seeded before every TVAE fit
- Twofold cross-fitting for all outcome models
- Unit tests on a 4-loan toy example with hand-computed values (section 9 of the final notebook)

## Citation

Parkes, K. (2026). *Doubly Robust Off-Policy Evaluation for Lending Under Thin Support*. MSc dissertation, Queen Mary University of London.
