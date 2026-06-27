from __future__ import annotations

import torch


def gaussian_embedding_noise(
    embeddings: torch.Tensor,
    sigma:      float,
    generator:  torch.Generator | None = None,
) -> torch.Tensor:
    """
    Add iid Gaussian noise N(0, sigma^2) to BERT CLS embeddings.

    Notes:
      - Operates on a copy (input is not modified).
      - `sigma` is in the same units as the embedding -- DistilBERT CLS
        embeddings have per-dimension std on the order of 0.1-1.0 (verify
        empirically on the cache), so sigma=0.1 is a meaningful perturbation.
      - At sigma=0, returns embeddings unchanged.

    Args
    ----
    embeddings : Tensor of shape [N, turns, bert_dim] -- the cached BERT output.
    sigma      : standard deviation of the Gaussian noise.
    generator  : optional torch.Generator for reproducible noise.

    Returns
    -------
    Tensor of the same shape as embeddings.
    """
    if sigma <= 0:
        return embeddings.clone()
    noise = torch.empty_like(embeddings).normal_(mean=0.0, std=sigma, generator=generator)
    return embeddings + noise
