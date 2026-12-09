# Third-party code and attribution

LISAI's own code is licensed under GNU GPL version 3 only (see `LICENSE`).
Third-party code retains its applicable copyright and license terms. The
following source references are present in the implementation and/or its
associated research documentation:

- Hierarchical DivNoising (HDN), Mangal Prakash et al.,
  https://github.com/juglab/HDN — including the adapted stochastic code in
  `src/lisai/lib/hdn/aa.py` and the HDN/LVAE implementation.
- ScaleInvPSNR, https://github.com/juglab/ScaleInvPSNR — adapted metric in
  `src/lisai/evaluation/metrics/ra_psnr.py`.
- CARE, https://github.com/CSBDeep/CSBDeep, and RCAN,
  https://github.com/yulunzhang/RCAN — architecture references; exact code
  provenance must be distinguished from independent implementations.

Before distributing a release, confirm the applicable upstream licenses at the
revisions used, preserve their required copyright and license notices, and
resolve any unclear provenance or redistribution permissions. This inventory
is not a completed third-party license clearance. Model weights and datasets
are distributed separately under the terms of their respective records.
