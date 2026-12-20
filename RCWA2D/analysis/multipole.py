"""粒子の中の分極（または電流）から多重極を求める。S4 に依存しない純粋な関数。

粒子の中の電場 E から、分極 P = ε0 (ε_p − ε_env) E、電流 J = −iω P（時間の因子 exp(−iωt)）。
単位は ε0 = μ0 = c = 1、長さは nm（ω = k0 = 2π/λ、媒質の中の波数 k = n_env·k0）。入射光の電場の振幅を 1 とする。

既定（exact=True）は、長波長近似を外した式（Alaee, Rockstuhl, Fernandez-Corbaton, Opt. Commun. 407, 17 (2018)）:
  p_α  = ∫ P_α j0(kr) dV + (k²/2) ∫ [3(r·P) r_α − r² P_α] j2(kr)/(kr)² dV      （トロイダル双極子を含む）
  m_α  = (3/2) ∫ (r × J)_α j1(kr)/(kr) dV
  Qe_αβ = 3 ∫ [3(r_α P_β + r_β P_α) − 2(r·P) δ_αβ] j1(kr)/(kr) dV
          + 6k² ∫ [5 r_α r_β (r·P) − (r_α P_β + r_β P_α) r² − r² (r·P) δ_αβ] j3(kr)/(kr)³ dV
  Qm_αβ = 15 ∫ [r_α (r × J)_β + r_β (r × J)_α] j2(kr)/(kr)² dV
exact=False は長波長近似の式（j0 → 1、j1/(kr) → 1/3、j2/(kr)² → 1/15、k² の項なし）。

散乱断面積への寄与（散乱光の電力 ÷ 入射光の強さ。孤立した球の Mie の multipole_cross_sections と同じ量）:
  C_ED = k0⁴/(6π) Σ|p|²         C_MD = k0⁴/(6π) n² Σ|m|²
  C_EQ = k0⁴/(6π) k²/120 Σ|Qe|²  C_MQ = k0⁴/(6π) k² n²/120 Σ|Qm|²
（孤立した球なら C_ED = (2π/k²)·3|a1|² などに一致する。）配列中の粒子は隣の粒子・基板と結合しているので、
ここで求めるのは「この粒子の中の電流が、どの多重極の形をしているか」の目安。
"""
import numpy as np
from scipy.special import spherical_jn


def _bessel_ratio(l, x):
    """j_l(x)/x^l（x → 0 でも有限。j0 → 1、j1/x → 1/3、j2/x² → 1/15、j3/x³ → 1/105）。"""
    x = np.asarray(x, float)
    small = x < 1e-3
    limit = {0: 1.0, 1: 1.0 / 3.0, 2: 1.0 / 15.0, 3: 1.0 / 105.0}[l]
    nxt = {0: -1.0 / 6.0, 1: -1.0 / 30.0, 2: -1.0 / 210.0, 3: -1.0 / 1890.0}[l]   # x² の係数
    with np.errstate(divide='ignore', invalid='ignore'):
        v = spherical_jn(l, x) / np.where(small, 1.0, x) ** l
    return np.where(small, limit + nxt * x ** 2, v)


def multipoles(r_nm, P, dV, wl_nm, n_env=1.0, exact=True):
    """多重極モーメント → {'p': (3,), 'm': (3,), 'Qe': (3,3), 'Qm': (3,3)}（complex）。

    r_nm: [点, 3] 多重極の原点（粒子の重心など）からの位置 [nm]。P: [点, 3] 分極（complex）。
    dV: [点] 体積要素 [nm³]。n_env: まわりの媒質の屈折率（実数）。"""
    r = np.asarray(r_nm, float)
    P = np.asarray(P, complex)
    w = np.asarray(dV, float)[:, None]
    k0 = 2.0 * np.pi / float(wl_nm)
    n = float(np.real(n_env))
    k = n * k0
    J = -1j * k0 * P
    rr2 = np.sum(r * r, axis=1)
    kr = k * np.sqrt(rr2)
    if exact:
        f0, f1, f2, f3 = (_bessel_ratio(l, kr)[:, None] for l in range(4))   # j_l(kr)/(kr)^l
    else:
        f0, f1, f2, f3 = (np.full((r.shape[0], 1), c) for c in (1.0, 1.0 / 3.0, 1.0 / 15.0, 0.0))
    rP = np.sum(r * P, axis=1)[:, None]
    rxJ = np.cross(r, J)

    p = np.sum(w * P * f0, axis=0)
    if exact:
        p = p + 0.5 * k ** 2 * np.sum(w * (3 * rP * r - rr2[:, None] * P) * f2, axis=0)
    m = 1.5 * np.sum(w * rxJ * f1, axis=0)

    I3 = np.eye(3)
    sym = r[:, :, None] * P[:, None, :] + P[:, :, None] * r[:, None, :]      # r_α P_β + r_β P_α
    W3 = w[:, :, None]
    Qe = 3 * np.sum(W3 * (3 * sym - 2 * rP[:, :, None] * I3) * f1[:, :, None], axis=0)
    if exact:
        rr = r[:, :, None] * r[:, None, :]
        term = 5 * rr * rP[:, :, None] - sym * rr2[:, None, None] - (rr2[:, None] * rP)[:, :, None] * I3
        Qe = Qe + 6 * k ** 2 * np.sum(W3 * term * f3[:, :, None], axis=0)
    Qm = 15 * np.sum(W3 * (r[:, :, None] * rxJ[:, None, :] + rxJ[:, :, None] * r[:, None, :]) * f2[:, :, None], axis=0)
    return {'p': p, 'm': m, 'Qe': Qe, 'Qm': Qm}


def cross_sections(moments, wl_nm, n_env=1.0):
    """multipoles の結果 → 散乱断面積への寄与 [nm²] {'ED', 'MD', 'EQ', 'MQ'}（入射光の電場の振幅 1 として）。"""
    k0 = 2.0 * np.pi / float(wl_nm)
    n = float(np.real(n_env))
    k = n * k0
    c = k0 ** 4 / (6.0 * np.pi)
    s = lambda v: float(np.sum(np.abs(v) ** 2))
    return {'ED': c * s(moments['p']), 'MD': c * n ** 2 * s(moments['m']),
            'EQ': c * k ** 2 / 120.0 * s(moments['Qe']), 'MQ': c * k ** 2 * n ** 2 / 120.0 * s(moments['Qm'])}
