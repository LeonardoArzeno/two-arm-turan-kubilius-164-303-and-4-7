import math
import os
import sys
import time
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import LinearOperator, eigsh

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from verify_artigo1_theorems import build_cross_sparse_shift_h


def test_h_fixed_point_prediction():
    """
    Teste falsificavel da identidade T_{k,b}(p) = ((b+k)/b)*(p + h/k) - h/k:
      - h = 2: pontos fixos inteiros -h/k = +-1 (k = +-2) -> r == +-1 mod 210 em #1 e #2.
      - h = 4: k = +-2 da ponto fixo +-2 (impar, p+-2 impar -> nao divisivel por 2),
               k = +-4 da ponto fixo +-1 (par, p+-1 divisivel por 2,3,5,7!).
      - h = 6: k = +-2 da ponto fixo +-3 (p+-3 par, divisivel por 2,5,7 -> p == +-3 mod 70, mas nao mod 3!),
               k = +-6 da ponto fixo +-1 (p+-1 divisivel por 6,30,210!).
    Testa TODAS as classes reduzidas mod Q (Q=210 para h=2,4; Q=210 para h=6, removendo 3) em X = 400,000, u = 1.35!
    """
    print("=" * 108)
    print("EXP 1: TESTE FALSIFICAVEL DOS PONTOS FIXOS -h/k PARA h = 2, 4, 6 (X = 400,000, u = 1.35)")
    print("=" * 108)
    X = 400000
    u = 1.35
    z = int(round(X ** (1.0 / u)))
    p_cut = 2.0 * math.sqrt(X)

    for h, Q in [(2, 210), (4, 210), (6, 210)]:
        primes, S_sp, u_v, w_v, d_d, linop, tr2_ex = build_cross_sparse_shift_h(X, z, h=h)
        M = len(primes)
        ev, evec = eigsh(linop, k=1, which='LA', tol=1e-6)
        lmax = float(ev[0])
        vmax = evec[:, 0]
        wig = 2.0 * math.sqrt(tr2_ex) / math.sqrt(M)

        res = []
        for r in range(1, Q):
            if math.gcd(r, Q) != 1:
                continue
            mask = (primes > p_cut) & ((primes % Q) == r)
            cnt = int(np.sum(mask))
            if cnt < 5:
                continue
            v = np.zeros(M)
            v[mask] = 1.0 / math.sqrt(cnt)
            ray = float(v @ linop.matvec(v))
            ov = abs(float(np.dot(v, vmax)))
            # Menor |k| par com k*r == +-h mod Q
            best_k = None
            for k in range(2, Q + 1, 2):
                if (k * r + h) % Q == 0 or (k * r - h) % Q == 0:
                    best_k = k
                    break
            res.append((ray, r, best_k, ov, cnt))
        res.sort(reverse=True)
        print(f"\n  [h = {h}, Q = {Q}, M = {M:,}, lmax = {lmax:.5f} ({lmax/wig:.3f}x Wig)]")
        print("  Top 8 classes mod 210:")
        for idx, (ray, r, bk, ov, cnt) in enumerate(res[:8], 1):
            # Verifica quais h/k inteiros batem com r mod 210 (isto e, r == +-h/k mod 210 ou mod 70/105)
            tags = []
            for d in range(1, h + 1):
                if h % d == 0:
                    if (r + d) % Q == 0:
                        tags.append(f"p+{d}==0(210)")
                    elif (r - d) % Q == 0:
                        tags.append(f"p-{d}==0(210)")
                    elif (r + d) % (Q // 3) == 0:
                        tags.append(f"p+{d}==0(70)")
                    elif (r - d) % (Q // 3) == 0:
                        tags.append(f"p-{d}==0(70)")
            tag_s = ", ".join(tags) if tags else "-"
            print(f"    #{idx}: r={r:3d} (min|k|={str(bk):>3s}) | R={ray:+.5f} | ov={ov:.3f} | n={cnt:2d} | {tag_s}")


def test_superhyperbolic_w4_and_commutative_squares():
    """
    Mede EXATAMENTE W2, W3, W4 no BLOCO SUPER-HIPERBOLICO PURO p, q in (sqrt(2X), z]
    (onde C_pq in {0, 1} e p1*p2 > 2X => IMPOSSIVEL dois primos dividirem o mesmo n!)
    e conta exatamente:
      1) Quantos 4-ciclos de arestas reais C_p1q1=C_q1p2=C_p2q2=C_q2p1=1 existem;
      2) Quantos deles sao QUADRADOS COMUTATIVOS (k1=k3 e k2=k4, ou mesma constante de deslocamento k);
      3) Quanto os quadrados comutativos explicam do sinal positivo W4_real!
    """
    print("\n" + "=" * 108)
    print("EXP 2: 4-CICLOS NO BLOCO SUPER-HIPERBOLICO PURO p > sqrt(2X) E QUADRADOS COMUTATIVOS!")
    print("=" * 108)
    for u, X in [(1.50, 100000), (1.35, 100000), (1.35, 300000), (1.25, 100000), (1.25, 300000)]:
        z = int(round(X ** (1.0 / u)))
        primes, S_sp, u_v, w_v, d_d, linop, tr2_ex = build_cross_sparse_shift_h(X, z, h=2)
        M_full = len(primes)

        # Restringe ao bloco super-hiperbolico puro p > sqrt(2X)
        sup_mask = primes > math.sqrt(2.0 * X)
        idx_sup = np.nonzero(sup_mask)[0]
        M = len(idx_sup)
        p_sup = primes[idx_sup]

        # Reconstroi submatriz exata Dc_sup (M x M)
        S_sub = S_sp[idx_sup, :][:, idx_sup].toarray()
        u_s = u_v[idx_sup]
        w_s = w_v[idx_sup]
        d_s = d_d[idx_sup]
        Dc = S_sub + 2.0 * np.outer(u_s, u_s) - np.outer(w_s, u_s) - np.outer(u_s, w_s)
        np.fill_diagonal(Dc, 0.0)

        Dc2 = Dc @ Dc
        tr4 = float(np.sum(Dc2 ** 2))
        V2 = Dc ** 2
        W2 = float(np.sum(V2 ** 2))
        row_sq = np.sum(V2, axis=1)
        W3 = 2.0 * float(np.sum(row_sq ** 2)) - 2.0 * W2
        W4 = tr4 - W2 - W3

        # Calcula tambem o 4o momento puro da matriz de colisao POSITIVA S_sub (sem subtrair media!)
        # Tr(S_sub^4) = W2_S + W3_S + W4_S (W4_S conta EXATAMENTE os 4-ciclos reais de arestas com peso prod sqrt(p_i q_i)/(2X)!)
        S2 = S_sub @ S_sub
        tr4_S = float(np.sum(S2 ** 2))
        S_sq = S_sub ** 2
        W2_S = float(np.sum(S_sq ** 2))
        rs_S = np.sum(S_sq, axis=1)
        W3_S = 2.0 * float(np.sum(rs_S ** 2)) - 2.0 * W2_S
        W4_S = tr4_S - W2_S - W3_S

        # Valor esperado de W4_S se as arestas C_pq fossem Bernoulli(2X/(pq)) INDEPENDENTES:
        # E[sum_{distintos} S_ij S_jk S_kl S_li] = sum_{distintos} (1/sqrt(p_i p_j)) * (1/sqrt(p_j p_k)) * (1/sqrt(p_k p_l)) * (1/sqrt(p_l p_i))
        #                                        = sum_{distintos} 1 / (p_i p_j p_k p_l) ~ (sum 1/p)^4!
        # Nota: cada entrada media E[S_ij] = (sqrt(pq)/(2X)) * (2X/(pq)) = 1/sqrt(pq)!
        inv_p = 1.0 / p_sup.astype(np.float64)
        # Matriz media E_ij = 1/sqrt(p_i p_j) (zero diagonal)
        E_mat = np.outer(np.sqrt(inv_p), np.sqrt(inv_p))
        np.fill_diagonal(E_mat, 0.0)
        E2 = E_mat @ E_mat
        tr4_E = float(np.sum(E2 ** 2))
        E_sq = E_mat ** 2
        W2_E = float(np.sum(E_sq ** 2))
        W3_E = 2.0 * float(np.sum(np.sum(E_sq, axis=1) ** 2)) - 2.0 * W2_E
        W4_E = tr4_E - W2_E - W3_E

        # Excesso de 4-ciclos positivos sobre independencia:
        excess_4cyc = W4_S - W4_E

        # Agora conta EXATAMENTE quantos 4-ciclos (pesados) vem da familia de quadrados comutativos de k = +-2!
        # Para cada par (p_i, p_j) com colisao S_sub[i,j] > 0, classifica se vem de k = +2 ou k = -2:
        # No bloco pq > 2X, C_pq = 1 iff existe n <= X com p|n, q|n+2 ou q|n, p|n+2.
        # Em particular, k = +2 iff (b+2)p + 2 = bq => b = 2(p+1)/(q-p) inteiro e (b+2)*p <= X (ou p<->q)!
        # E k = -2 iff (b-2)p + 2 = bq => b = 2(p-1)/(p-q) inteiro e (b-2)*p <= X (ou p<->q)!
        ii, jj = np.nonzero(S_sub > 0)
        S_k2p = np.zeros_like(S_sub)  # k = +2 (p+1 lattice)
        S_k2m = np.zeros_like(S_sub)  # k = -2 (p-1 lattice)
        for a_idx, b_idx in zip(ii, jj):
            if a_idx >= b_idx:
                continue
            p = int(p_sup[a_idx])
            q = int(p_sup[b_idx])  # q > p
            diff = q - p
            # k = +2: b*(q - p) = 2*(p + 1), n = (b + 2)*p <= X
            if (2 * (p + 1)) % diff == 0:
                b_val = (2 * (p + 1)) // diff
                if b_val >= 1 and (b_val + 2) * p <= X:
                    S_k2p[a_idx, b_idx] = S_sub[a_idx, b_idx]
                    S_k2p[b_idx, a_idx] = S_sub[a_idx, b_idx]
            # k = -2: (b - 2)*q + 2 = b*p => b*(q - p) = 2*(q - 1), n = (b - 2)*q <= X
            if (2 * (q - 1)) % diff == 0:
                b_val = (2 * (q - 1)) // diff
                if b_val >= 3 and (b_val - 2) * q <= X:
                    S_k2m[a_idx, b_idx] = S_sub[a_idx, b_idx]
                    S_k2m[b_idx, a_idx] = S_sub[a_idx, b_idx]

        def w4_of(A):
            A2 = A @ A
            t4 = float(np.sum(A2 ** 2))
            Asq = A ** 2
            w2 = float(np.sum(Asq ** 2))
            w3 = 2.0 * float(np.sum(np.sum(Asq, axis=1) ** 2)) - 2.0 * w2
            return t4 - w2 - w3

        w4_k2p = w4_of(S_k2p)
        w4_k2m = w4_of(S_k2m)
        w4_k2_both = w4_of(S_k2p + S_k2m)

        wig_tr4 = (M ** 3) / (2.0 * (X ** 2))
        print(f"\n  [u={u:.2f}, X={X:,}, M_sup={M:,} (de {M_full:,})]")
        print(f"    Dc_sup: W3 = {W3:.5f} | W4 = {W4:+.5f} (W4/W3 = {W4/W3:+.3f}, W4/(M^3/2X^2) = {W4/wig_tr4:+.4f})")
        print(f"    Arestas S_sub: W4_S = {W4_S:.5f} | E_indep[W4_S] = {W4_E:.5f} | Excesso (W4_S - W4_E) = {excess_4cyc:+.5f}")
        print(f"    Quadrados comutativos |k|=2: W4(p+1) = {w4_k2p:.5f} | W4(p-1) = {w4_k2m:.5f} | Soma = {w4_k2p+w4_k2m:.5f} ({100*(w4_k2p+w4_k2m)/max(W4,1e-12):.1f}% de W4!)")


def test_w4_growth_exponent_superhyperbolic():
    """
    Mede EXATAMENTE o expoente de crescimento (ou decaimento!) de W4_sup / W3_sup e W4_sup
    no bloco super-hiperbolico puro p > sqrt(2X) de X = 10k ate X = 600k!
    """
    print("\n" + "=" * 108)
    print("EXP 3: LEI DE ESCALA DE W4_sup (BLOCO PURO p > sqrt(2X)) DE X = 10k ATE 600k")
    print("=" * 108)
    for u in [1.50, 1.35, 1.25]:
        print(f"\n  --- u = {u:.2f} (theta = {1.0/u:.4f}, 3*theta - 2 = {3.0/u - 2.0:+.4f}, 4*theta - 3 = {4.0/u - 3.0:+.4f}) ---")
        print("       X    | M_sup |    W3_sup   |   W4_sup    | W4/W3  | W4/(M^3/2X^2) | W4/(z^4/X^3)")
        for X in [10000, 30000, 100000, 300000, 600000]:
            z = int(round(X ** (1.0 / u)))
            primes, S_sp, u_v, w_v, d_d, _, _ = build_cross_sparse_shift_h(X, z, h=2)
            idx_sup = np.nonzero(primes > math.sqrt(2.0 * X))[0]
            M = len(idx_sup)
            if M > 4500:
                continue
            S_sub = S_sp[idx_sup, :][:, idx_sup].toarray()
            u_s = u_v[idx_sup]
            w_s = w_v[idx_sup]
            Dc = S_sub + 2.0 * np.outer(u_s, u_s) - np.outer(w_s, u_s) - np.outer(u_s, w_s)
            np.fill_diagonal(Dc, 0.0)
            Dc2 = Dc @ Dc
            tr4 = float(np.sum(Dc2 ** 2))
            V2 = Dc ** 2
            W2 = float(np.sum(V2 ** 2))
            row_sq = np.sum(V2, axis=1)
            W3 = 2.0 * float(np.sum(row_sq ** 2)) - 2.0 * W2
            W4 = tr4 - W2 - W3
            wig_tr4 = (M ** 3) / (2.0 * (X ** 2))
            z4_x3 = (float(z) ** 4) / (float(X) ** 3)
            print(f"  {X:9,d} | {M:5,d} | {W3:11.6f} | {W4:+11.6f} | {W4/W3:+6.3f} |    {W4/wig_tr4:+8.4f}   | {W4/z4_x3:+10.4f}")


if __name__ == "__main__":
    test_h_fixed_point_prediction()
    test_superhyperbolic_w4_and_commutative_squares()
    test_w4_growth_exponent_superhyperbolic()
