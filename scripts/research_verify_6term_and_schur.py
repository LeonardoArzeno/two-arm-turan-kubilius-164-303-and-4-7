import math
import os
import sys
import numpy as np
from scipy.sparse.linalg import eigsh

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from verify_artigo1_theorems import build_cross_sparse_shift_h


def verify_six_term_cancellation_and_schur():
    """
    1) Verifica exatamente o cancelamento de 6 termos na identidade de posto 1:
         Tr((S - E)^4) = Tr(S^4) - 4 v^T S^3 v + 4 ||v||^2 (v^T S^2 v) + 2 (v^T S v)^2 - 4 ||v||^4 (v^T S v) + ||v||^8 + diag_corr
       no bloco super-hiperbolico puro p > sqrt(2X), mostrando que os 4 funcionais suaves
       (v^T S v, v^T S^2 v, v^T S^3 v, Tr(S^4)) convergem para ||v||^{2j} com erro o(1) (ou O(M^3/X^2))!
    2) Verifica a cota incondicional de Schur ||S^(2)||_2 <= max_p sum_q S^(2)_pq <= (z/X) * tau_win(2(p+1))
       contra lambda_max(S^(2)) e a borda de Wigner sqrt(2M/X).
    """
    print("=" * 108)
    print("CHECK 1: IDENTIDADE DE 6 TERMOS EM Tr((S - E)^4) NO BLOCO SUPER-HIPERBOLICO p > sqrt(2X)")
    print("=" * 108)
    for u, X in [(1.50, 100000), (1.50, 300000), (1.35, 100000), (1.35, 300000), (1.25, 100000)]:
        z = int(round(X ** (1.0 / u)))
        primes, S_sp, u_v, w_v, d_d, _, _ = build_cross_sparse_shift_h(X, z, h=2)
        idx_sup = np.nonzero(primes > math.sqrt(2.0 * X))[0]
        M = len(idx_sup)
        p_sup = primes[idx_sup]

        # Matriz pura S_tilde[i,j] = sqrt(p_i p_j)/(2X) * C_{p_i p_j} (sem fator (1-2/p)^(-1/2))
        # e matriz E_tilde[i,j] = 1/sqrt(p_i p_j) (rank-1 v v^T com diagonal zerada)
        mu = 2.0 / p_sup.astype(np.float64)
        corr_std = np.sqrt(1.0 - mu)  # S_sp tem inv_std = sqrt(p/2) / sqrt(1-2/p)
        S_sub = S_sp[idx_sup, :][:, idx_sup].toarray()
        # Converte para S_tilde exato = diag(corr_std) * S_sub * diag(corr_std)
        S = (corr_std[:, None] * S_sub) * corr_std[None, :]
        np.fill_diagonal(S, 0.0)

        v = 1.0 / np.sqrt(p_sup.astype(np.float64))
        E_rank1 = np.outer(v, v)
        E = E_rank1.copy()
        np.fill_diagonal(E, 0.0)

        D = S - E
        tr4_exact = float(np.sum((D @ D) ** 2))
        # Decomposicao exata Tr(D^4) = W2 + W3 + W4
        D2 = D ** 2
        W2 = float(np.sum(D2 ** 2))
        W3 = 2.0 * float(np.sum(np.sum(D2, axis=1) ** 2)) - 2.0 * W2
        W4 = tr4_exact - W2 - W3

        # Os 4 funcionais suaves (com E_rank1 = v v^T exato):
        v2 = float(np.dot(v, v))
        Sv = S @ v
        S2v = S @ Sv
        S3v = S @ S2v
        f1 = float(np.dot(v, Sv))      # esperado: v2^2
        f2 = float(np.dot(v, S2v))     # esperado: v2^3
        f3 = float(np.dot(v, S3v))     # esperado: v2^4
        trS4 = float(np.sum((S @ S) ** 2))  # esperado: v2^4 + W3_S + W2_S

        # Checa o cancelamento exato de Tr((S - E_rank1)^4):
        tr4_r1 = trS4 - 4.0 * f3 + 4.0 * v2 * f2 + 2.0 * (f1 ** 2) - 4.0 * (v2 ** 2) * f1 + (v2 ** 4)
        rel1 = (f1 - v2 ** 2) / (v2 ** 2)
        rel2 = (f2 - v2 ** 3) / (v2 ** 3)
        rel3 = (f3 - v2 ** 4) / (v2 ** 4)
        wig_tr4 = (M ** 3) / (2.0 * (X ** 2))
        print(f"\n  [u={u:.2f}, X={X:,}, M_sup={M:,}, ||v||^2={v2:.4f}, ||v||^8={v2**4:.5f}]")
        print(f"    v^T S v / ||v||^4 - 1 = {rel1:+.5f} | v^T S^2 v / ||v||^6 - 1 = {rel2:+.5f} | v^T S^3 v / ||v||^8 - 1 = {rel3:+.5f}")
        print(f"    Tr(S^4) = {trS4:.5f} | Tr((S-E_r1)^4) = {tr4_r1:.5f} | Tr((S-E)^4) = {tr4_exact:.5f} (W3={W3:.5f}, W4={W4:+.5f}, M^3/2X^2={wig_tr4:.5f})")

    print("\n" + "=" * 108)
    print("CHECK 2: COTA DE SCHUR INCONDICIONAL PARA S^(2) vs lambda_max(S^(2)) vs BORDA DE WIGNER")
    print("=" * 108)
    print("   u   |     X     |   z    |  Wigner  | lmax(S2) | max_row_sum(S2) | (z/2X)*max_deg(S2) | (z/2X)*max_tau(2p+2)")
    for u, X in [(1.50, 100000), (1.50, 400000), (1.35, 100000), (1.35, 400000), (1.25, 100000), (1.25, 400000)]:
        z = int(round(X ** (1.0 / u)))
        primes, S_sp, u_v, w_v, d_d, _, tr2_ex = build_cross_sparse_shift_h(X, z, h=2)
        M = len(primes)
        wig = 2.0 * math.sqrt(tr2_ex) / math.sqrt(M)

        # Constroi matriz S2 (somente colisoes super-hiperbolicas |k|=2)
        idx_sup = np.nonzero(primes > math.sqrt(2.0 * X))[0]
        p_sup = primes[idx_sup]
        S_sub = S_sp[idx_sup, :][:, idx_sup]
        coo = S_sub.tocoo()
        r2, c2, d2 = [], [], []
        for a_i, b_i, val in zip(coo.row, coo.col, coo.data):
            if a_i >= b_i:
                continue
            p = int(p_sup[a_i])
            q = int(p_sup[b_i])
            diff = q - p
            hit = False
            if (2 * (p + 1)) % diff == 0:
                bv = (2 * (p + 1)) // diff
                if bv >= 1 and (bv + 2) * p <= X:
                    hit = True
            if not hit and (2 * (q - 1)) % diff == 0:
                bv = (2 * (q - 1)) // diff
                if bv >= 3 and (bv - 2) * q <= X:
                    hit = True
            if hit:
                r2.extend([a_i, b_i])
                c2.extend([b_i, a_i])
                d2.extend([val, val])
        from scipy.sparse import coo_matrix
        M_s = len(p_sup)
        S2 = coo_matrix((d2, (r2, c2)), shape=(M_s, M_s)).tocsr()
        ev2, _ = eigsh(S2, k=1, which='LA', tol=1e-6)
        lmax2 = float(ev2[0])
        max_row = float(np.max(np.asarray(S2.sum(axis=1)).ravel()))
        max_deg = int(np.max(np.diff(S2.indptr)))

        # Calcula max_tau(2*(p+1)) sobre p in (sqrt(2X), z] via SPF
        N_m = 2 * (z + 1) + 2
        spf = np.arange(N_m + 1, dtype=np.int32)
        for p in range(2, int(N_m ** 0.5) + 1):
            if spf[p] == p:
                spf[p * p : N_m + 1 : p] = np.minimum(spf[p * p : N_m + 1 : p], p)
        max_tau = 0
        for p in p_sup:
            n = 2 * (int(p) + 1)
            t = 1
            while n > 1:
                pr = int(spf[n])
                e = 0
                while n % pr == 0:
                    n //= pr
                    e += 1
                t *= (e + 1)
            if t > max_tau:
                max_tau = t
        schur_tau = (z / (2.0 * X)) * max_tau
        schur_deg = (z / (2.0 * X)) * max_deg
        print(f"  {u:.2f} | {X:9,d} | {z:6,d} | {wig:8.5f} | {lmax2:8.5f} |     {max_row:8.5f}    |      {schur_deg:8.5f}      |       {schur_tau:8.5f} (tau={max_tau})")


if __name__ == "__main__":
    verify_six_term_cancellation_and_schur()
