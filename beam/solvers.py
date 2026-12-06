import numpy as np

def remontee(U, b):
    x = np.zeros(len(b))
    for i in range(len(b) -1 , -1, -1):
        s = 0
        for k in range(i + 1, len(b)):
            s += U[i][k] * x[k]
        x[i] = (b[i] - s) / U[i][i]
    return (x)

def gauss_pivot(A, b):
    A1 = A.astype(float)
    b1 = b.astype(float)
    for i in range(0, len(b1)):
        max = i
        for j in range(i + 1, len(b1)):
            if abs(A1[j, i]) > abs(A1[max, i]):
                max = j
        if (max != i):
            tmp = A1[i, :].copy() 
            A1[i, :] = A1[max, :]
            A1[max, :] = tmp
            tmp_b = b1[i].copy()
            b1[i] = b1[max]
            b1[max] = tmp_b
        for j in range(i + 1, len(b1)):
            coeff = A1[j][i] / A1[i][i]
            A1[j , i:] = A1[j, i:] - (coeff * A1[i, i:])
            b1[j] = b1[j] - (coeff * b1[i])
    return A1, b1
