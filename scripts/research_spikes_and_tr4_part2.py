import math
import os
import sys
import time
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import LinearOperator, eigsh

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cross_arm_outliers_1e6 import build_cross_sparse_exact, exact_tr4_chunked
from research_spikes_and_tr4 import build_collisions_by_k


def part_a_honest_ablation_and_k2_subgraph():
    """
    Teste rigoroso (sem vies de norma de Frobenius):
      1) Mede o espectro da submatriz PURA de |k|=2 (so colisoes com |a-b|=2) vs matriz completa.
      2) Compara a ablacao de |k|=2 usando a borda de Wigner RECALCULADA (2 * ||Dc_no_k2||_F / sqrt(M))
         E contra a ablacao de um conjunto ALEATORIO de colisoes com o MESMO perfil de tamanhos (p, q)!
    """
    print("=" * 108)
    print("PARTE A: ABLACAO RIGOROSA DE |k|=2 (COM BORDA DE WIGNER RECALCULADA + CONTROLE POR PESO IDENTICO)")
    print("=" * 108)
    rng = np.random.default_rng(2026)
    for X, u in [(100000, 1.35), (400000, 1.35), (400000, 1.25), (1000000, 1.35)]:
        z = int(round(X ** (1.0 / u)))
        primes, rows, cols, ks = build_collisions_by_k(X, z, h=2)
        ps_sp, S_sp, C_sp, u_v, w_v, d_d, linop, frob_ex = build_cross_sparse_exact(X, z)
        M = len(primes)
        mu = 2.0 / primes.astype(np.float64)
        inv_std = 1.0 / np.sqrt(mu * (1.0 - mu))

        evals_real, evecs_real = eigsh(linop, k=1, which='LA', tol=1e-6)
        lmax_real = float(evals_real[0])
        wig_real = 2.0 * frob_ex / math.sqrt(M)

        def eval_after_removing(mask_rem):
            rr = rows[mask_rem]
            cc = cols[mask_rem]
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

            # Frobenius EXATO de Dc_new = S_new + R - D
            s_f2 = float(np.sum(S_new.data ** 2))
            Su = S_new.dot(u_v)
            tr_SR = 2.0 * float(np.dot(u_v, Su)) - 2.0 * float(np.dot(w_v, Su))
            uu = float(np.dot(u_v, u_v))
            ww = float(np.dot(w_v, w_v))
            uw = float(np.dot(u_v, w_v))
            r_f2 = 4.0 * uu * uu + 2.0 * ww * uu + 2.0 * uw * uw - 8.0 * uu * uw - float(np.sum(d_d ** 2))
            frob_new = math.sqrt(max(s_f2 + 2.0 * tr_SR + r_f2, 0.0))
            wig_new = 2.0 * frob_new / math.sqrt(M)

            def mv(v):
                uv = float(np.dot(u_v, v))
                wv = float(np.dot(w_v, v))
                return S_new.dot(v) + (2.0 * uv - wv) * u_v - uv * w_v - d_d * v

            op = LinearOperator((M, M), matvec=mv, rmatvec=mv, dtype=np.float64)
            ev, _ = eigsh(op, k=1, which='LA', tol=1e-6)
            return float(ev[0]), frob_new, wig_new, S_rem

        m_k2 = np.abs(ks) == 2
        lmax_no2, frob_no2, wig_no2, S_k2 = eval_after_removing(m_k2)

        # Controle: remove o MESMO numero de colisoes em cada faixa de log2(p*q), mas escolhidas ALEATORIAMENTE entre |k| != 2!
        log_pq = np.floor(2.0 * np.log2(primes[rows].astype(np.float64) * primes[cols].astype(np.float64))).astype(np.int32)
        m_ctrl = np.zeros(len(ks), dtype=bool)
        for b_val in np.unique(log_pq[m_k2]):
            need = int(np.sum(m_k2 & (log_pq == b_val)))
            pool = np.nonzero((~m_k2) & (log_pq == b_val))[0]
            take = min(need, len(pool))
            if take > 0:
                chosen = rng.choice(pool, size=take, replace=False)
                m_ctrl[chosen] = True
        lmax_ctrl, frob_ctrl, wig_ctrl, _ = eval_after_removing(m_ctrl)

        # Espectro da matriz PURA S_k2 (so arestas |k|=2, sem subtracao de media)
        ev_k2, _ = eigsh(S_k2, k=1, which='LA', tol=1e-6)
        frob_k2 = math.sqrt(float(np.sum(S_k2.data ** 2)))

        print(f"\n  [X = {X:,}, u = {u:.2f}, M = {M:,}]")
        print(f"    Original          : ||Dc||_F = {frob_ex:.4f} | Wigner = {wig_real:.5f} | lmax = {lmax_real:.5f} | lmax/Wig = {lmax_real/wig_real:.4f}")
        print(f"    Sem |k|=2         : ||Dc||_F = {frob_no2:.4f} | Wigner = {wig_no2:.5f} | lmax = {lmax_no2:.5f} | lmax/Wig = {lmax_no2/wig_no2:.4f}")
        print(f"    Controle (m/peso) : ||Dc||_F = {frob_ctrl:.4f} | Wigner = {wig_ctrl:.5f} | lmax = {lmax_ctrl:.5f} | lmax/Wig = {lmax_ctrl/wig_ctrl:.4f}")
        print(f"    Subgrafo puro k=2 : ||S_k2||_F = {frob_k2:.4f} ({100*frob_k2**2/frob_ex**2:.1f}% de ||Dc||_F^2) | lmax(S_k2) = {float(ev_k2[0]):.5f}")


def part_b_why_r1_209_dominate_mod210():
    """
    Explica EXATAMENTE por que r = 209 e r = 1 superam r = 53, 157 por 10x:
    decompoe o quociente de Rayleigh R(u_r) termo a termo por |k|!
    """
    print("\n" + "=" * 108)
    print("PARTE B: DECOMPOSICAO EXATA DE R(u_r) POR k = a - b PARA r in {209, 1, 157, 53, 191} MOD 210")
    print("=" * 108)
    X, u = 1000000, 1.35
    z = int(round(X ** (1.0 / u)))
    primes, rows, cols, ks = build_collisions_by_k(X, z, h=2)
    _, S_sp, _, u_v, w_v, d_d, linop, _ = build_cross_sparse_exact(X, z)
    M = len(primes)
    mu = 2.0 / primes.astype(np.float64)
    inv_std = 1.0 / np.sqrt(mu * (1.0 - mu))

    Q = 210
    p_cut = 2.0 * math.sqrt(X)
    for r in [209, 1, 191, 157, 53, 143]:
        mask_p = (primes > p_cut) & ((primes % Q) == r)
        cnt = int(np.sum(mask_p))
        vec = np.zeros(M, dtype=np.float64)
        vec[mask_p] = 1.0 / math.sqrt(cnt)
        ray_tot = float(vec @ linop.matvec(vec))
        # Parte de media (negativa)
        uv = float(np.dot(u_v, vec))
        wv = float(np.dot(w_v, vec))
        ray_mean = float(vec @ ((2.0 * uv - wv) * u_v - uv * w_v - d_d * vec))
        ray_pos = ray_tot - ray_mean

        # Colisoes com AMBOS p, q em mask_p
        both = mask_p[rows] & mask_p[cols]
        ks_b = ks[both]
        wt_b = 2.0 * inv_std[rows[both]] * inv_std[cols[both]] / (float(X) * cnt)
        # Agrupa por |k|
        uniq_k = {}
        for kv, wv_i in zip(ks_b, wt_b):
            ak = abs(int(kv))
            uniq_k[ak] = uniq_k.get(ak, 0.0) + float(wv_i)
        top_k = sorted(uniq_k.items(), key=lambda x: -x[1])[:6]
        top_str = ", ".join([f"|k|={k}:{v:.5f}" for k, v in top_k])
        print(f"  r={r:3d} (n={cnt:2d}): R={ray_tot:+.5f} (pos={ray_pos:.5f}, mean={ray_mean:+.5f}, hits={int(np.sum(both)):3d}) | top |k|: {top_str}")


def part_c_rayleigh_scaling_vs_wigner():
    """
    Mede como o quociente de Rayleigh R(u_Q^-) (otimizado sobre Q suave = 30, 210, 2310 e sobre
    um vetor ponderado pelo numero de divisores pequenos de p+-1!) escala vs a borda de Wigner
    quando X cresce de 20k ate 1,000,000!
    """
    print("\n" + "=" * 108)
    print("PARTE C: ESCALA DO QUOCIENTE DE RAYLEIGH ARITMETICO VS BORDA DE WIGNER (X = 20k -> 1,000,000)")
    print("=" * 108)
    for u in [1.50, 1.35, 1.25]:
        print(f"\n  --- u = {u:.2f} (theta = {1.0/u:.4f}) ---")
        print("       X    |   M   | Wigner  |  lmax   | R(p=-1 m30) | R(p=-1 m210) | R(tau(p+1)) | R(tau)/Wig | R(tau)/lmax")
        for X in [20000, 100000, 400000, 1000000]:
            if u == 1.25 and X == 1000000:
                continue
            z = int(round(X ** (1.0 / u)))
            primes, S_sp, C_sp, u_v, w_v, d_d, linop, frob_ex = build_cross_sparse_exact(X, z)
            M = len(primes)
            wigner = 2.0 * frob_ex / math.sqrt(M)
            ev, _ = eigsh(linop, k=1, which='LA', tol=1e-6)
            lmax = float(ev[0])

            def ray_mod(Q, rem):
                m = (primes > math.sqrt(X)) & ((primes % Q) == rem)
                if np.sum(m) < 3:
                    return float('nan')
                v = np.zeros(M)
                v[m] = np.sqrt(primes[m].astype(np.float64))
                v /= np.linalg.norm(v)
                return float(v @ linop.matvec(v))

            r30 = ray_mod(30, 29)
            r210 = ray_mod(210, 209)

            # Vetor-teste analitico puro (ZERO conhecimento de Delta_cruz!):
            # w(p) = sqrt(p) * tau_win(2*(p+1)) para p > sqrt(X), onde tau_win conta divisores d | 2(p+1)
            # com d <= X / p (e d >= 2*(p+1)/(z - p) para q <= z, ou simplesmente d <= X/p)!
            # Vamos testar d | 2(p+1) com d <= X/p (completamente explicito e aritmetico!).
            v_tau = np.zeros(M, dtype=np.float64)
            sup_idx = np.nonzero(primes > math.sqrt(X))[0]
            for idx in sup_idx:
                p = int(primes[idx])
                dmax = X // p
                val = 2 * (p + 1)
                # Conta divisores d de val com 1 <= d <= dmax (rapido pois dmax <= sqrt(X) <= 1000!)
                cnt_d = 0
                for d in range(1, min(dmax, int(val ** 0.5)) + 1):
                    if val % d == 0:
                        cnt_d += 1
                        other = val // d
                        if other != d and other <= dmax:
                            cnt_d += 1
                v_tau[idx] = math.sqrt(p) * cnt_d
            # Centraliza? Nao, testa puro! (E testa tambem subtraindo media suavizada)
            v_tau /= np.linalg.norm(v_tau)
            r_tau = float(v_tau @ linop.matvec(v_tau))
            print(f"  {X:9,d} | {M:5,d} | {wigner:.5f} | {lmax:.5f} |   {r30:+.5f}   |   {r210:+.5f}    |   {r_tau:+.5f}   |   {r_tau/wigner:6.3f}x  |   {100*r_tau/lmax:5.1f}%")


def part_d_tr4_k_breakdown_and_scaling():
    """
    Analisa Tr(Delta_cruz^4) e a estrutura dos 4-ciclos genuinos W4:
      - Compara o crescimento de W4 com o crescimento de W3 e M^3/(2X^2)
      - Calcula tambem o 4o momento da matriz de sinais aleatorios (media de 5 sementes)
        para separar o termo deterministico de W4 da variancia de amostra!
    """
    print("\n" + "=" * 108)
    print("PARTE D: 4-CICLOS GENUINOS W4 vs MODELO NULO DE SINAIS ALEATORIOS E LEI DE ESCALA")
    print("=" * 108)
    rng = np.random.default_rng(12345)
    for u in [1.50, 1.35, 1.25]:
        print(f"\n  --- u = {u:.2f} (theta = {1.0/u:.4f}, 3*theta - 2 = {3.0/u - 2.0:+.4f}) ---")
        print("       X    |   M   |    W3     |  W4_real  | W4_rnd(avg) | W4_real/W3 | (W4_real)/(M^3/2X^2) | lmax^4 / Tr4")
        for X in [10000, 30000, 100000, 300000]:
            z = int(round(X ** (1.0 / u)))
            ps, S_sp, C_sp, u_v, w_v, d_d, linop, frob_ex = build_cross_sparse_exact(X, z)
            M = len(ps)
            # Para M <= 2500 podemos montar densa rapido e rodar nulo de sinais aleatorios exato!
            if M > 3000:
                continue
            Dc = S_sp.toarray() + 2.0 * np.outer(u_v, u_v) - np.outer(w_v, u_v) - np.outer(u_v, w_v)
            np.fill_diagonal(Dc, 0.0)
            Dc2 = Dc @ Dc
            tr4 = float(np.sum(Dc2 ** 2))
            V2 = Dc ** 2
            W2 = float(np.sum(V2 ** 2))
            row_sq = np.sum(V2, axis=1)
            W3 = 2.0 * float(np.sum(row_sq ** 2)) - 2.0 * W2
            W4 = tr4 - W2 - W3

            ev, _ = eigsh(linop, k=1, which='LA', tol=1e-6)
            lmax4 = float(ev[0]) ** 4

            # Nulo de sinais aleatorios (mesmo W2 e W3 identicamente! Media de 4 sorteios)
            w4_rnds = []
            for _ in range(4):
                R_sign = rng.choice([-1.0, 1.0], size=(M, M))
                R_sign = np.triu(R_sign, 1)
                R_sign = R_sign + R_sign.T
                Dr = np.abs(Dc) * R_sign
                tr4_r = float(np.sum((Dr @ Dr) ** 2))
                w4_rnds.append(tr4_r - W2 - W3)
            w4_rnd_avg = float(np.mean(w4_rnds))
            wig_tr4 = (M ** 3) / (2.0 * (X ** 2))
            print(f"  {X:9,d} | {M:5,d} | {W3:9.5f} | {W4:+9.5f} |  {w4_rnd_avg:+10.5f} |   {W4/W3:+6.3f}   |       {W4/wig_tr4:+8.4f}       |    {100*lmax4/tr4:5.1f}%")


if __name__ == "__main__":
    part_a_honest_ablation_and_k2_subgraph()
    part_b_why_r1_209_dominate_mod210()
    part_c_rayleigh_scaling_vs_wigner()
    part_d_tr4_k_breakdown_and_scaling()
