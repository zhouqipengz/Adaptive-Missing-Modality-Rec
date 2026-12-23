# Source attribution

`data/dataset.py` and `data/dataloader.py` retain the dataset splitting, cold-user filtering, interaction iteration and negative sampling logic from the local frozen DGMRec framework. Unused LMDB/image imports were removed from `dataset.py`; this repository only consumes precomputed features. These utilities do not invoke the DGMRec model.

Upstream: https://github.com/ptkjw1997/DGMRec, SIGIR 2025 code lineage, commit `992196e68eb2614f3198868d19113568bc51f45b`. The local frozen source includes documented engineering fixes. No upstream license file was present in the archived local source; this packaging does not invent a license for upstream code or datasets.

The proposed model implementation is copied from the final Experiment 8 snapshot, with relative imports adjusted. The evaluation metrics are copied from the corresponding frozen `fast_validation.py`. Model computations and checkpoint parameter names are preserved.

TikTok features: MMHCL author dataset `Xu-SII-BNU/MMHCL`, revision `7c5f435183175c2470a381d593fe36b40526da35`. Interactions and missing masks use the DGMRec data lineage. See `docs/DATA.md` for split naming and provenance.
