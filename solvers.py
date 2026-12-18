import numpy as np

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

def remontee(U, b):
    x = np.zeros(len(b))
    for i in range(len(b) -1 , -1, -1):
        s = 0
        for k in range(i + 1, len(b)):
            s += U[i][k] * x[k]
        x[i] = (b[i] - s) / U[i][i]
    return (x)

def gauss(A, b):
    A1, b1 = gauss_pivot(A, b)
    x = remontee(A1, b1)
    return (x)

def cholesky_band(B):
    p = B.shape[0] - 1
    n = B.shape[1]
    L = np.zeros_like(B, dtype=float)

    for j in range(n):
        s = 0.0
        for d in range(1, min(p, j) + 1):
            s += L[d, j - d] ** 2
        L[0, j] = np.sqrt(B[0, j] - s)

        for k in range(1, min(p, n - 1 - j) + 1):
            s = 0.0
            for d in range(1, min(p - k, j) + 1):
                s += L[k + d, j - d] * L[d, j - d]
            L[k, j] = (B[k, j] - s) / L[0, j]

    return L

def descente_band(L, b):
    p = L.shape[0] - 1
    n = len(b)
    y = np.zeros(n, dtype=float)

    for i in range(n):
        s = 0.0
        for m in range(max(0, i - p), i):
            s += L[i - m, m] * y[m]
        y[i] = (b[i] - s) / L[0, i]

    return y

def remontee_band(L, y):
    p = L.shape[0] - 1
    n = len(y)
    x = np.zeros(n, dtype=float)

    for i in range(n - 1, -1, -1):
        s = 0.0
        for m in range(i + 1, min(n, i + p + 1)):
            s += L[m - i, i] * x[m]
        x[i] = (y[i] - s) / L[0, i]

    return x

def solve_cholesky_band(B, b):
    L = cholesky_band(B)
    y = descente_band(L, b)
    return remontee_band(L, y)

def gradient_conjugue(A, b, x0, max_iteration, e):
    rk = b - A @ x0
    pk = rk
    xk = x0.astype(float).copy()

    for i in range(max_iteration):
        Apk = A @ pk
        ak = (rk @ rk) / (pk @ ( Apk))
        xk = xk + ak * pk
        old_r = rk @ rk
        rk = rk - ak *( Apk)
        B = rk @ rk/(old_r)
        pk = rk + B * pk

        if np.linalg.norm(rk) < e:
            break
        
    return (xk, i + 1)


def puissance_inverse(A, x0, max_iteration , e):
    val_p_old = 0
    xk = x0
    val_p = 0
    A_l = cholesky_band(A)
    for i in range(max_iteration):
        yk = remontee_band(A_l, descente_band(A_l, xk))
        norme_yk = np.linalg.norm(yk)
        if (norme_yk == 0 ):
            print("algo s'arrete car norme de Yk nulle")
            break
        val_p_old = val_p
        val_p = xk @ yk
        xk = yk / (norme_yk)
        if (abs(val_p - val_p_old) <= e):
            print("tolerance atteinte")
            break
    return (1 / val_p, xk, i + 1)


        
def puissance_inverse_deflation(A, max_iteration , e, nb_mode):
    p = []
    vecteurs = []
    A_l = cholesky_band(A)
    n = A.shape[1]

    for j in range(nb_mode):
        np.random.seed(0)       
        x0 = np.random.randn(n)
        xk = x0 / np.linalg.norm(x0)
        val_p_old = 0
        val_p = 0
        for i in range(max_iteration):
            yk = remontee_band(A_l, descente_band(A_l, xk))
            for vk in vecteurs:
                yk -= (vk @ yk) * (vk)
            norme_yk = np.linalg.norm(yk)
            if (norme_yk == 0 ):
                print("algo s'arrete car norme de Yk nulle")
                break
            val_p_old = val_p
            val_p = xk @ yk
            xk = yk / (norme_yk)
            if (abs(val_p - val_p_old) <= e):
                print("tolerance atteinte")
                break
        vecteurs.append(xk)
        p.append(1/val_p)
    return (p, vecteurs)

    
