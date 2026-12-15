import numpy as np
from sklearn.preprocessing import normalize

def bank_distances(Z, bank):
    unit_bank = normalize(bank.reshape(-1, bank.shape[-1])).reshape(bank.shape)
    return 1.0 - np.einsum("nd,ckd->nck", normalize(Z), unit_bank).max(axis=2)

def leaf_decision(D, tau):
    nearest = np.argmin(D, axis=1)
    d1 = D[np.arange(len(D)), nearest]
    return nearest, d1, d1 <= tau[nearest]

def root_centroid(class_protos):
    return normalize(np.asarray(class_protos).mean(axis=0, keepdims=True))[0]
