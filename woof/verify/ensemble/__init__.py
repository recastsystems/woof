"""Ensemble scoring against observations: ``woof verify-ensemble`` (EXPERIMENTAL, opt-in).

Any ensemble (members of one run, or pooled from several runs and either engine) and any baseline set (HRRR, RRFS,
REFS built from its public members, HREF where its members can be fetched) are put on one verification lattice and
scored by lead hour against ASOS stations, soundings, buoys, MRMS and GOES GLM:

- ensemble-mean bias, RMSE and MAE; CRPS (empirical and fair); spread against error with the observation error added
  in quadrature; rank histograms (members perturbed by the observation error);
- 2 m fields also after removing each engine's mean bias;
- Brier score and Brier skill, reliability and ROC for probability events, at stations and on the lattice
  (neighbourhood maximum ensemble probability against the observed event within the same radius);
- FSS of the neighbourhood ensemble probability, of each member, and between members (dispersion).

The numbers come from the shipped Rust verification engine (``rw_verify --ensemble-score``); Python reads files,
fetches observations and baselines, and draws the charts. No forecast imports this package. Formats: docs/verify-ensemble.md.
"""
