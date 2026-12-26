import math
import os
import sys
import time
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import LinearOperator, eigsh

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cross_arm_outliers_1e6 import build_cross_sparse_exact, exact_tr4_chunked


def build_collisions_by_k(X, z, h=2):
    """
    Constroi as colisoes cruzadas exatas p | n, q | (n + h) para 3 <= p, q <= z (p != q),
    classificando cada colisao pelo parametro k = a - b onde n = a*p e n + h = b*q.
    Para h = 2 e p, q impares: b*(q - p) = k*p + 2 => k e sempre par!
    """
    N_tot = X + h
    spf = np.arange(N_tot + 1, dtype=np.int32)
    spf[0] = 0
    for p in range(2, int(N_tot ** 0.5) + 1):
        if spf[p] == p:
            spf[p * p : N_tot + 1 : p] = np.minimum(spf[p * p : N_tot + 1 : p], p)

    primes = np.array([p for p in range(3, z + 1) if spf[p] == p and (h % p) != 0], dtype=np.int64)
    M = len(primes)
    p_to_idx = np.full(z + 1, -1, dtype=np.int32)
    p_to_idx[primes] = np.arange(M, dtype=np.int32)

    MAX_F = 6
    fac_mat = np.full((N_tot + 1, MAX_F), -1, dtype=np.int32)
    fac_cnt = np.zeros(N_tot + 1, dtype=np.int8)
    rem = np.arange(N_tot + 1, dtype=np.int32)
    while True:
        ev = (rem > 0) & ((rem & 1) == 0)
        if not np.any(ev):
            break
        rem[ev] >>= 1

    for _ in range(MAX_F):
        alive = rem > 1
        if not np.any(alive):
            break
        idx_al = np.nonzero(alive)[0]
        ps_cur = spf[rem[idx_al]]
        in_z = ps_cur <= z
        if np.any(in_z):
            ia_z = idx_al[in_z]
            p_z = ps_cur[in_z]
            c_z = fac_cnt[ia_z]
            fac_mat[ia_z, c_z] = p_to_idx[p_z]
            fac_cnt[ia_z] = c_z + 1
        r_al = rem[idx_al]
        while True:
            div = (r_al % ps_cur) == 0
            if not np.any(div):
                break
            r_al[div] //= ps_cur[div]
        rem[idx_al] = r_al

    ns = np.arange(1, X + 1, dtype=np.int64)
    fa = fac_mat[ns]
    fb = fac_mat[ns + h]

    rows_l, cols_l, ks_l = [], [], []
    for a_s in range(MAX_F):
        ia = fa[:, a_s]
        ma = ia >= 0
        if not np.any(ma):
            break
        for b_s in range(MAX_F):
            ib = fb[:, b_s]
            mab = ma & (ib >= 0)
            if not np.any(mab):
                continue
            n_hit = ns[mab]
            i_hit = ia[mab]
            j_hit = ib[mab]
            p_hit = primes[i_hit]
            q_hit = primes[j_hit]
            a_hit = n_hit // p_hit
            b_hit = (n_hit + h) // q_hit
            k_hit = a_hit - b_hit
            rows_l.append(i_hit)
            cols_l.append(j_hit)
            ks_l.append(k_hit)

    rows = np.concatenate(rows_l)
    cols = np.concatenate(cols_l)
    ks = np.concatenate(ks_l)
    return primes, rows, cols, ks


def run_part1_k_anatomy():
    print("=" * 105)
    print("PARTE 1: ANATOMIA DAS COLISOES POR k = a - b (h = 2) E ABLACAO DE k = +-2, +-4")
    print("=" * 105)
    for X, u in [(100000, 1.35), (400000, 1.35), (400000, 1.25), (1000000, 1.35)]:
        z = int(round(X ** (1.0 / u)))
        t0 = time.time()
        primes, rows, cols, ks = build_collisions_by_k(X, z, h=2)
        M = len(primes)
        ps_sp, S_sp, C_sp, u_v, w_v, d_d, linop, frob_ex = build_cross_sparse_exact(X, z)
        assert np.array_equal(primes, ps_sp)

        # Somente colisoes super-hiperbolicas pq > 2X (onde C_pq in {0, 1})
        p_r = primes[rows]
        q_c = primes[cols]
        super_m = (p_r * q_c) > 2 * X
        ks_sup = ks[super_m]
        n_sup = len(ks_sup)
        n_odd = int(np.sum((ks_sup & 1) != 0))
        counts_k = {}
        for k_val in [0, 2, -2, 4, -4, 6, -6, 8, -8]:
            counts_k[k_val] = int(np.sum(ks_sup == k_val))

        # Autovalor maximo real
        evals_max, evecs_max = eigsh(linop, k=1, which='LA', tol=1e-6)
        lmax_real = float(evals_max[0])
        vmax = evecs_max[:, 0]
        wigner = 2.0 * frob_ex / math.sqrt(M)

        # Ablacao: remove da matriz Delta_cruz apenas a contribuicao das colisoes com |k| == 2 (ou |k| <= 4)
        mu = 2.0 / primes.astype(np.float64)
        inv_std = 1.0 / np.sqrt(mu * (1.0 - mu))

        def lmax_ablated(mask_remove):
            rr = rows[mask_remove]
            cc = cols[mask_remove]
            r_sym = np.concatenate([rr, cc])
            c_sym = np.concatenate([cc, rr])
            Rm = coo_matrix((np.ones(len(r_sym), dtype=np.float64), (r_sym, c_sym)), shape=(M, M)).tocsr()
            Rm.sum_duplicates()
            Rm_coo = Rm.tocoo()
            S_rem = coo_matrix(
                (Rm_coo.data * inv_std[Rm_coo.row] * inv_std[Rm_coo.col] / float(X),
                 (Rm_coo.row, Rm_coo.col)),
                shape=(M, M),
            ).tocsr()
            S_new = (S_sp - S_rem).tocsr()

            def mv(v):
                uv = float(np.dot(u_v, v))
                wv = float(np.dot(w_v, v))
                return S_new.dot(v) + (2.0 * uv - wv) * u_v - uv * w_v - d_d * v

            op = LinearOperator((M, M), matvec=mv, rmatvec=mv, dtype=np.float64)
            ev, _ = eigsh(op, k=1, which='LA', tol=1e-6)
            return float(ev[0]), float(vmax @ mv(vmax))

        lmax_no_k2, ray_no_k2 = lmax_ablated(np.abs(ks) == 2)
        lmax_no_k24, ray_no_k24 = lmax_ablated((np.abs(ks) == 2) | (np.abs(ks) == 4))
        lmax_no_k246, _ = lmax_ablated((np.abs(ks) == 2) | (np.abs(ks) == 4) | (np.abs(ks) == 6))

        # Quanto da energia v_max^T S v_max vem de |k|=2, |k|=4, |k|=6?
        e_k2 = lmax_real - ray_no_k2
        e_k24 = lmax_real - ray_no_k24

        print(f"\n  [X = {X:,}, u = {u:.2f}, z = {z:,}, M = {M:,}] ({time.time()-t0:.1f}s)")
        print(f"    Colisoes pq>2X: {n_sup:,} (k impar = {n_odd}) | k=0: {counts_k[0]} | "
              f"|k|=2: {counts_k[2]+counts_k[-2]:,} ({100*(counts_k[2]+counts_k[-2])/n_sup:.2f}%) | "
              f"|k|=4: {counts_k[4]+counts_k[-4]:,} ({100*(counts_k[4]+counts_k[-4])/n_sup:.2f}%) | "
              f"|k|=6: {counts_k[6]+counts_k[-6]:,} ({100*(counts_k[6]+counts_k[-6])/n_sup:.2f}%)")
        print(f"    Wigner = {wigner:.5f} | lmax_real = {lmax_real:.5f} ({lmax_real/wigner:.3f}x Wig)")
        print(f"    Ablacao |k|=2     : lmax = {lmax_no_k2:.5f} ({lmax_no_k2/wigner:.3f}x Wig) | drop em v_max^T Dc v_max = {e_k2:.5f} ({100*e_k2/lmax_real:.1f}%)")
        print(f"    Ablacao |k| in 2,4: lmax = {lmax_no_k24:.5f} ({lmax_no_k24/wigner:.3f}x Wig) | drop em v_max^T Dc v_max = {e_k24:.5f} ({100*e_k24/lmax_real:.1f}%)")
        print(f"    Ablacao |k|<=6    : lmax = {lmax_no_k246:.5f} ({lmax_no_k246/wigner:.3f}x Wig)")


def run_part2_rayleigh_mod210_and_scaling():
    print("\n" + "=" * 105)
    print("PARTE 2: RANKING DE RAYLEIGH MOD 210 (PREDICAO: r=1, 209 PARA |k|=2; r=53, 157 PARA |k|=4!)")
    print("=" * 105)
    X, u = 1000000, 1.35
    z = int(round(X ** (1.0 / u)))
    primes, S_sp, C_sp, u_v, w_v, d_d, linop, frob_ex = build_cross_sparse_exact(X, z)
    M = len(primes)
    wigner = 2.0 * frob_ex / math.sqrt(M)
    evals_max, evecs_max = eigsh(linop, k=1, which='LA', tol=1e-6)
    lmax_real = float(evals_max[0])
    vmax = evecs_max[:, 0]

    # Testa todas as 48 classes reduzidas mod 210 em p > 2*sqrt(X)
    Q = 210
    p_cut = 2.0 * math.sqrt(X)
    res_list = []
    for r in range(1, Q):
        if math.gcd(r, Q) != 1:
            continue
        mask = (primes > p_cut) & ((primes % Q) == r)
        cnt = int(np.sum(mask))
        if cnt < 5:
            continue
        vec = np.zeros(M, dtype=np.float64)
        vec[mask] = 1.0 / math.sqrt(cnt)
        ray = float(vec @ linop.matvec(vec))
        ov = abs(float(np.dot(vec, vmax)))
        # Calcula menor |k| par tal que k*r == -2 mod Q (equivalente a k/2 * r == -1 mod 105)
        inv_r = pow(r, -1, Q // 2)
        m_pos = (-inv_r) % (Q // 2)
        m_min = min(m_pos, (Q // 2) - m_pos)
        k_min = 2 * m_min
        res_list.append((ray, r, k_min, ov, cnt))

    res_list.sort(reverse=True)
    print(f"  [X = {X:,}, u = {u:.2f}, z = {z:,}, lmax = {lmax_real:.5f}, Wigner = {wigner:.5f}]")
    print("  Top 12 classes mod 210 por quociente de Rayleigh R(u_r):")
    print("  Rank |   r  | min |k| (k*r == -2 mod 210) |   R(u_r)   | |<u_r, v_max>| | #primos")
    for idx, (ray, r, k_min, ov, cnt) in enumerate(res_list[:12], 1):
        print(f"  {idx:4d} | {r:4d} |           {k_min:4d}            | {ray:+10.5f} |     {ov:6.4f}     |  {cnt:4d}")
    print("  Bottom 5 classes:")
    for idx, (ray, r, k_min, ov, cnt) in enumerate(res_list[-5:], len(res_list) - 4):
        print(f"  {idx:4d} | {r:4d} |           {k_min:4d}            | {ray:+10.5f} |     {ov:6.4f}     |  {cnt:4d}")

    # Escala do quociente de Rayleigh R(u_Q^-) com Q = 6, 30, 210, 2310 e vetor ponderado por tau(p+1)
    print("\n  Teste de vetores-teste otimizados (congruencia vs peso divisor tau_window(2(p+-1))):")
    for Q_t in [6, 30, 210, 2310]:
        for sign, lbl in [(-1, "p == -1"), (+1, "p == +1")]:
            r_t = (Q_t + sign) % Q_t
            mask = (primes > math.sqrt(X)) & ((primes % Q_t) == r_t)
            cnt = int(np.sum(mask))
            if cnt < 5:
                continue
            vec = np.zeros(M, dtype=np.float64)
            vec[mask] = 1.0 / math.sqrt(cnt)
            ray = float(vec @ linop.matvec(vec))
            # Peso sqrt(p)
            vec_w = np.zeros(M, dtype=np.float64)
            vec_w[mask] = np.sqrt(primes[mask].astype(np.float64))
            vec_w /= np.linalg.norm(vec_w)
            ray_w = float(vec_w @ linop.matvec(vec_w))
            print(f"    Q = {Q_t:4d} ({lbl:7s}, n={cnt:4d}): R(unif) = {ray:+.5f} | R(sqrt(p)) = {ray_w:+.5f} ({ray_w/wigner:.3f}x Wig)")


def run_part3_tr4_decomposition():
    print("\n" + "=" * 105)
    print("PARTE 3: DECOMPOSICAO EXATA DE Tr(Delta_cruz^4) = W2 + W3 + W4 (4-CICLOS GENUINOS!)")
    print("=" * 105)
    print("   u   |     X     |   M   |   Tr(D^2) |  Tr(D^4)  |    W2     |    W3     |    W4     | W4/W3  | M^3/(2X^2) | Tr4/(M^3/2X^2)")
    configs = [
        (1.50, 20000), (1.50, 100000), (1.50, 400000), (1.50, 1000000),
        (1.35, 20000), (1.35, 100000), (1.35, 400000),
        (1.25, 20000), (1.25, 100000), (1.25, 400000),
    ]
    for u, X in configs:
        z = int(round(X ** (1.0 / u)))
        ps, S_sp, C_sp, u_v, w_v, d_d, linop, frob_ex = build_cross_sparse_exact(X, z)
        M = len(ps)
        tr2 = frob_ex ** 2
        tr4 = exact_tr4_chunked(S_sp, u_v, w_v, d_d, block=256)

        # Calcula EXATAMENTE W2 = sum_{i!=j} D_ij^4 e W3 = 2*sum_i (sum_j D_ij^2)^2 - 2*W2 em blocos!
        W2 = 0.0
        row_sq = np.zeros(M, dtype=np.float64)
        block = 256
        for j0 in range(0, M, block):
            j1 = min(M, j0 + block)
            B = j1 - j0
            V = S_sp[:, j0:j1].toarray()
            V += np.outer(u_v, 2.0 * u_v[j0:j1] - w_v[j0:j1]) - np.outer(w_v, u_v[j0:j1])
            V[np.arange(j0, j1), np.arange(B)] -= d_d[j0:j1]
            V2 = V ** 2
            W2 += float(np.sum(V2 ** 2))
            row_sq += np.sum(V2, axis=1)
        W3 = 2.0 * float(np.sum(row_sq ** 2)) - 2.0 * W2
        W4 = tr4 - W2 - W3
        wig_tr4 = (M ** 3) / (2.0 * (X ** 2))
        print(f"  {u:.2f} | {X:9,d} | {M:5,d} | {tr2:9.5f} | {tr4:9.5f} | {W2:9.5f} | {W3:9.5f} | {W4:+9.5f} | {W4/W3:+6.3f} | {wig_tr4:10.5f} | {tr4/wig_tr4:9.4f}")


def run_part4_tr4_k2_ablation():
    print("\n" + "=" * 105)
    print("PARTE 4: QUANTO DOS 4-CICLOS GENUINOS W4 VEM DE |k| = 2?")
    print("=" * 105)
    for u, X in [(1.50, 100000), (1.35, 100000), (1.25, 100000), (1.35, 400000)]:
        z = int(round(X ** (1.0 / u)))
        primes, rows, cols, ks = build_collisions_by_k(X, z, h=2)
        ps, S_sp, C_sp, u_v, w_v, d_d, linop, frob_ex = build_cross_sparse_exact(X, z)
        M = len(ps)
        mu = 2.0 / primes.astype(np.float64)
        inv_std = 1.0 / np.sqrt(mu * (1.0 - mu))

        def compute_w(S_cur):
            tr4 = exact_tr4_chunked(S_cur, u_v, w_v, d_d, block=256)
            W2 = 0.0
            row_sq = np.zeros(M, dtype=np.float64)
            for j0 in range(0, M, 256):
                j1 = min(M, j0 + 256)
                B = j1 - j0
                V = S_cur[:, j0:j1].toarray()
                V += np.outer(u_v, 2.0 * u_v[j0:j1] - w_v[j0:j1]) - np.outer(w_v, u_v[j0:j1])
                V[np.arange(j0, j1), np.arange(B)] -= d_d[j0:j1]
                V2 = V ** 2
                W2 += float(np.sum(V2 ** 2))
                row_sq += np.sum(V2, axis=1)
            W3 = 2.0 * float(np.sum(row_sq ** 2)) - 2.0 * W2
            W4 = tr4 - W2 - W3
            tr2 = float(np.sum(row_sq))
            kappa = M * tr4 / (tr2 ** 2)
            return tr4, W2, W3, W4, kappa

        tr4_0, W2_0, W3_0, W4_0, kap_0 = compute_w(S_sp)

        # Remove |k| == 2
        m2 = np.abs(ks) == 2
        r_sym = np.concatenate([rows[m2], cols[m2]])
        c_sym = np.concatenate([cols[m2], rows[m2]])
        Rm = coo_matrix((np.ones(len(r_sym), dtype=np.float64), (r_sym, c_sym)), shape=(M, M)).tocsr()
        Rm.sum_duplicates()
        Rm_coo = Rm.tocoo()
        S_rem = coo_matrix(
            (Rm_coo.data * inv_std[Rm_coo.row] * inv_std[Rm_coo.col] / float(X),
             (Rm_coo.row, Rm_coo.col)),
            shape=(M, M),
        ).tocsr()
        S_no2 = (S_sp - S_rem).tocsr()
        tr4_1, W2_1, W3_1, W4_1, kap_1 = compute_w(S_no2)

        # Remove |k| in {2, 4}
        m24 = (np.abs(ks) == 2) | (np.abs(ks) == 4)
        r_sym = np.concatenate([rows[m24], cols[m24]])
        c_sym = np.concatenate([cols[m24], rows[m24]])
        Rm = coo_matrix((np.ones(len(r_sym), dtype=np.float64), (r_sym, c_sym)), shape=(M, M)).tocsr()
        Rm.sum_duplicates()
        Rm_coo = Rm.tocoo()
        S_rem24 = coo_matrix(
            (Rm_coo.data * inv_std[Rm_coo.row] * inv_std[Rm_coo.col] / float(X),
             (Rm_coo.row, Rm_coo.col)),
            shape=(M, M),
        ).tocsr()
        S_no24 = (S_sp - S_rem24).tocsr()
        tr4_2, W2_2, W3_2, W4_2, kap_2 = compute_w(S_no24)

        print(f"  [u={u:.2f}, X={X:,}, M={M:,}]")
        print(f"    Original      : Tr4 = {tr4_0:.5f} | W3 = {W3_0:.5f} | W4 = {W4_0:+.5f} (W4/W3={W4_0/W3_0:+.3f}) | kappa = {kap_0:.4f}")
        print(f"    Sem |k|=2     : Tr4 = {tr4_1:.5f} | W3 = {W3_1:.5f} | W4 = {W4_1:+.5f} (W4/W3={W4_1/W3_1:+.3f}) | kappa = {kap_1:.4f}")
        print(f"    Sem |k| in 2,4: Tr4 = {tr4_2:.5f} | W3 = {W3_2:.5f} | W4 = {W4_2:+.5f} (W4/W3={W4_2/W3_2:+.3f}) | kappa = {kap_2:.4f}")


if __name__ == "__main__":
    run_part1_k_anatomy()
    run_part2_rayleigh_mod210_and_scaling()
    run_part3_tr4_decomposition()
    run_part4_tr4_k2_ablation()
