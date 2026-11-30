# knnvc_utils.py
# -*- coding: utf-8 -*-
import numpy as np


def generate_matrix_from_index(index: int, length: int = 25) -> np.ndarray:
    """Return a one-hot vector selecting an encoder layer."""
    vec = np.zeros(length, dtype=float)
    if 0 <= index < length:
        vec[index] = 1.0
    return vec


def retrieve_index_from_matrix(matrix: np.ndarray) -> int:
    """Return the selected index or -1 if no entry equals one."""
    idx = np.where(matrix == 1)[0]
    if len(idx) == 0:
        return -1
    return int(idx[0])


if __name__ == "__main__":

    A = 6
    length = 25
    m = generate_matrix_from_index(A, length=length)
    print("Generated vector:", m)
    print("Retrieved index:", retrieve_index_from_matrix(m))
