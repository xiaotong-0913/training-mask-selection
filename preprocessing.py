"""Exact source excerpts: fit-only encoding and semantic field masking."""
import numpy as np
import pandas as pd

# Source: mare/data.py :: Preprocessor
class Preprocessor:
    """Fit only on gradient-training rows; masking acts on original feature blocks."""
    def fit(self, x):
        self.columns = list(x.columns)
        self.specs, self.blocks, self.missing_values = [], [], []
        offset = 0
        for col in self.columns:
            s = x[col]
            if pd.api.types.is_numeric_dtype(s):
                median = float(s.median()) if s.notna().any() else 0.
                filled = s.fillna(median).to_numpy(float)
                mean, std = float(filled.mean()), float(filled.std())
                std = std if std > 1e-12 else 1.
                self.specs.append(("num", median, mean, std))
                missing = np.array([(median - mean) / std])
            else:
                categories = sorted(s.dropna().astype(str).unique())
                self.specs.append(("cat", {v: i for i, v in enumerate(categories)}))
                # Last two channels are missing and unseen categories, respectively.
                missing = np.zeros(len(categories) + 2)
                missing[-2] = 1
            self.blocks.append(slice(offset, offset + len(missing)))
            self.missing_values.append(missing)
            offset += len(missing)
        self.width = offset
        return self

    def encode(self, x):
        z = np.zeros((len(x), self.width), dtype=np.float32)
        natural = x[self.columns].isna().to_numpy()
        for j, (col, spec, block) in enumerate(zip(self.columns, self.specs, self.blocks)):
            if spec[0] == "num":
                _, median, mean, std = spec
                z[:, block] = ((x[col].fillna(median).to_numpy(float) - mean) / std)[:, None]
            else:
                mapping = spec[1]
                indices = [len(mapping) if pd.isna(v) else mapping.get(str(v), len(mapping) + 1) for v in x[col]]
                z[np.arange(len(x)), block.start + np.asarray(indices)] = 1
        return z, natural

    def apply(self, encoded, mask, native_nan=False):
        z = encoded.copy()
        for j, block in enumerate(self.blocks):
            z[mask[:, j], block] = np.nan if native_nan else self.missing_values[j]
        return z if native_nan else np.concatenate([z, mask.astype(np.float32)], axis=1)

# Source: mare/data.py :: mcar_mask
def mcar_mask(natural, rates, rng):
    """Hide round-half-up(rate * observed_count) observed fields without replacement.

    Rates describe additional missingness among observed fields. Gate sees total
    actual missingness. On complete data this matches fixed-count MCAR exactly.
    """
    rates = np.broadcast_to(np.asarray(rates), (len(natural),))
    if np.any((rates < 0) | (rates > 1)):
        raise ValueError("rates must be in [0,1]")
    count = np.floor(rates * (~natural).sum(axis=1) + .5).astype(int)
    scores = rng.random(natural.shape)
    scores[natural] = 2.
    ranks = np.argsort(np.argsort(scores, axis=1), axis=1)
    return natural | (ranks < count[:, None])
