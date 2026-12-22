# RIPPLE: tourism risk detection and early warning

Code, data and stored predictions for the paper

> **Tourism risk detection and early warning for enhancing tourism resilience: Evidence from Indian destinations**
> Tirth Patel and Sushil Kumar Tiwari, Indian Institute of Information Technology Lucknow.

RIPPLE (*Risk Identification and Persistence Projection for Loss-aware Early warning*) estimates, every month,
the probability that a destination's arrivals will fall at least 15 % below their normal level one, two and
three months ahead. It pools three global classifiers (logistic regression, random forest, LightGBM) trained
on features tied to the normal level with two local forecasters of each destination's own arrivals (damped
seasonal ETS and Chronos-2 given the normal level). A decision layer turns the probabilities into alerts,
severity levels, recovery norms, likely drivers and action packages.

## What is in this repository

| Path | Contents |
|---|---|
| `data/RIPPLE_India_tourism_dataset.xlsx` | all monthly arrivals used in the paper: 11 official series and 20 air destinations, the coverage and source of every series, the documented shocks |
| `ripple/` | the method: data loading, normal level and labels, features, models, recurrent networks, Chronos-2, evaluation, decision layer, figures |
| `run.py` | runs the pipeline step by step; every step is saved and skipped when it is already done |
| `tests/test_integrity.py` | identity, label, normal-level and look-ahead checks |
| `notebooks/RIPPLE_Colab.ipynb` | the same steps in Google Colab, with all outputs kept on Google Drive |
| `results/predictions/` | out-of-sample predictions (test years 2014-2026) of RIPPLE and the comparison models |
| `results/tables/`, `results/figures/` | tables and figures produced from these predictions |

## Run it

### Google Colab (recommended)
1. Open `notebooks/RIPPLE_Colab.ipynb` in Colab (*File -> Open notebook -> GitHub*, paste the repository URL).
2. *Runtime -> Run all* and allow access to Google Drive. The code is copied to `MyDrive/RIPPLE/code` and
   every output goes to `MyDrive/RIPPLE/outputs`, so nothing is lost if the session ends.
3. If Colab disconnects, run all cells again. Finished steps, models and folds are skipped.

The CPU steps take about 10 minutes. The recurrent networks take another 20-40 minutes on CPU.
The Chronos-2 step needs a GPU runtime (*Runtime -> Change runtime type -> T4 GPU*) and about 30 minutes.

### Local
```bash
pip install -r requirements.txt
python run.py                                  # labels, benchmarks, RIPPLE, recurrent models, tables, figures
python run.py --steps labels,ripple,evaluate   # selected steps
python tests/test_integrity.py                 # should end with ALL CHECKS PASSED
```

| Step | What it does | CPU time |
|---|---|---|
| `labels` | normal level, labels A and B, identity check, forecast rows | seconds |
| `benchmarks` | base rate, naive, seasonal naive, seasonal AR(1), ETS, XGBoost and classifier pools | about 2 min |
| `ripple` | RIPPLE's members and the pool | about 3 min |
| `recurrent` | LSTM, GRU, hierarchical attention LSTM (rebuild of Verma et al., 2026) and its tuned version | 20-40 min |
| `chronos` | Chronos-2 quantile forecasts (GPU) | about 30 min on a T4 |
| `evaluate` | scores, bootstrap gains, subsets, alerts, recovery norms | about 5 min |
| `figures` | Figures 2-5 of the paper | seconds |

Without a GPU, the `ripple` step refits the four CPU members and pools them with the stored Chronos-2 member
predictions in `results/predictions/`. The refit reproduces the paper's PR-AUC (0.536 for label A, 0.592 for
label B); single probabilities can differ in the second or third decimal because of library versions.
With the `chronos` step done, RIPPLE is refitted with all five members from scratch.

## Data

| Series | Source |
|---|---|
| Kerala domestic and foreign | Department of Tourism, Government of Kerala, https://www.keralatourism.org/touriststatistics |
| Himachal Pradesh domestic and foreign | Department of Tourism and Civil Aviation, Government of Himachal Pradesh, https://himachaltourism.gov.in |
| Kashmir domestic and foreign, Jammu domestic | Department of Tourism, Government of Jammu and Kashmir, https://jandktourism.jk.gov.in |
| Rajasthan domestic and foreign | Department of Tourism, Government of Rajasthan, https://tourism.rajasthan.gov.in |
| Vaishno Devi pilgrims | Shri Mata Vaishno Devi Shrine Board, https://www.maavaishnodevi.org/yatrastatistics |
| India foreign tourist arrivals | Ministry of Tourism, Government of India, https://tourism.gov.in/market-research-and-statistics |
| 20 air destinations | DGCA domestic city-pair traffic, compiled at https://github.com/Vonter/india-aviation-traffic (ODbL 1.0) |

Only figures published as monthly values are used; months estimated from annual totals are left blank.
The sheet `Series` lists the coverage of every series. Months from March 2020 to March 2022 are masked by the
code as a structural break (COVID-19).

## Comparison models

Included in this repository: base rate, naive (persistence), seasonal naive, seasonal AR(1), ETS, XGBoost and
logistic regression + random forest + LightGBM on growth features, LSTM, GRU, the hierarchical attention LSTM
of Verma et al. (2026, rebuilt from the published description) and its tuned version, Chronos-2 (zero-shot,
cross-learning and with the normal level) and TabPFN-2 (stored predictions).
The turning-point logit, the KLR signal approach, SARIMA and the seven neural forecasters of Table 4 were run in
the reference environment; their code and predictions will be added to this repository.

## Licence and citation

Code: MIT licence (see `LICENSE`). Air data: Open Database License 1.0; attribute DGCA and the Ministry of Civil
Aviation. Official series: public statistics of the agencies listed above; cite them when you reuse the data.

```bibtex
@misc{patel2026ripple,
  author = {Patel, Tirth and Tiwari, Sushil Kumar},
  title  = {RIPPLE: Tourism risk detection and early warning for Indian destinations -- code, data and predictions},
  year   = {2026},
  url    = {https://github.com/Tp20000/RIPPLE-tourism-early-warning}
}
```
