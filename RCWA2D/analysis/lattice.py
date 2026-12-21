"""格子の回折の境目（Rayleigh anomaly）。S4 に依存しない純粋な関数。

回折次数 (m, n) の面内の波数は k∥ + G_mn（k∥ は入射光の面内の波数、G_mn = m·b1 + n·b2 は逆格子ベクトル）。
屈折率 n_side の媒質の中にその次数が伝搬し始める（出始める）波長は |k∥ + G_mn| = 2π·n_side/λ を λ について
解いたもの。これより短い波長では、その次数の光が斜めに出ていく（反射・透過の一部が鏡面方向から外れる）。
  垂直入射・正方格子（周期 P）の (±1, 0): λ = P·n_side
  垂直入射・六方格子（格子定数 a）の最初の次数: λ = (√3/2)·a·n_side
"""
import numpy as np


def reciprocal_vectors(a1, a2):
    """格子ベクトル a1, a2（2 成分）→ 逆格子ベクトル b1, b2（b_i·a_j = 2π δ_ij）。"""
    a1, a2 = np.asarray(a1, float), np.asarray(a2, float)
    det = a1[0] * a2[1] - a1[1] * a2[0]
    b1 = 2.0 * np.pi * np.array([a2[1], -a2[0]]) / det
    b2 = 2.0 * np.pi * np.array([-a1[1], a1[0]]) / det
    return b1, b2


def _solve_wavelength(G, n_inc, s, u, n_side):
    """|(2π/λ)·n_inc·s·u + G| = (2π/λ)·n_side の正の解 λ（無ければ None）。x = 2π/λ の 2 次方程式
    x²(n_side² − n_inc²s²) − 2x·n_inc·s·(u·G) − |G|² = 0 の正の根。"""
    A = n_side ** 2 - (n_inc * s) ** 2
    B = -2.0 * n_inc * s * float(np.dot(u, G))
    C = -float(np.dot(G, G))
    if abs(A) < 1e-12:
        x = -C / B if B != 0 else None
    else:
        disc = B * B - 4 * A * C
        if disc < 0:
            return None
        roots = [(-B + sg * np.sqrt(disc)) / (2 * A) for sg in (1, -1)]
        pos = [r for r in roots if r > 0]
        x = max(pos) if pos else None
    return None if x is None or x <= 0 else 2.0 * np.pi / x


def rayleigh_anomalies(a1_nm, a2_nm, n_inc, n_side, theta_deg=0.0, phi_deg=0.0, wl_range=(380.0, 780.0),
                       max_order=2, tol_nm=0.05):
    """回折の境目の波長 → [{'wl': λ, 'orders': [(m, n), …]}, …]（λ の長い順）。

    a1_nm, a2_nm: 格子ベクトル [nm]。n_inc: 入射側（光が来る側）の屈折率（実数）。
    n_side: 回折光が出ていく側の屈折率。実数か、波長 [nm] → 複素屈折率 の関数（基板の分散。実部を使い、
    λ が収まるまで繰り返し解く）。theta_deg, phi_deg: 入射角と方位角（φ は a1 から測る、S4 と同じ）。
    max_order: |m|, |n| の上限。同じ波長になる次数（対称な次数）は 1 本にまとめる。"""
    b1, b2 = reciprocal_vectors(a1_nm, a2_nm)
    s = float(np.sin(np.radians(theta_deg)))
    u = np.array([np.cos(np.radians(phi_deg)), np.sin(np.radians(phi_deg))])
    n_fn = n_side if callable(n_side) else (lambda wl, _n=float(np.real(n_side)): _n)
    lo, hi = float(min(wl_range)), float(max(wl_range))
    found = []
    for m in range(-max_order, max_order + 1):
        for n in range(-max_order, max_order + 1):
            if m == 0 and n == 0:
                continue
            G = m * b1 + n * b2
            wl = 0.5 * (lo + hi)
            for _ in range(40):          # 媒質の分散: λ が動かなくなるまで解き直す
                nn = float(np.real(complex(n_fn(wl))))
                new = _solve_wavelength(G, float(n_inc), s, u, nn)
                if new is None:
                    wl = None
                    break
                if abs(new - wl) < 1e-6:
                    wl = new
                    break
                wl = new
            if wl is not None and lo - tol_nm <= wl <= hi + tol_nm:
                found.append((wl, (m, n)))
    out = []
    for wl, mn in sorted(found, key=lambda t: -t[0]):
        if out and abs(out[-1]['wl'] - wl) <= tol_nm:
            out[-1]['orders'].append(mn)
        else:
            out.append({'wl': float(wl), 'orders': [mn]})
    return out


def first_anomaly(a1_nm, a2_nm, n_inc, n_side, theta_deg=0.0, phi_deg=0.0, wl_max=5000.0):
    """一番長い回折の境目の波長 [nm]（これより長い波長では、その側に回折光が出ない）。"""
    ra = rayleigh_anomalies(a1_nm, a2_nm, n_inc, n_side, theta_deg, phi_deg, (1.0, wl_max), max_order=2)
    return ra[0]['wl'] if ra else None


# ---------------------------------------------------------------- オパール（面心立方）の Bragg 反射
def opal_filling(radius_nm, a_nm):
    """面心立方に並べた球の体積の割合（直径 = a の最密で π/(3√2) ≈ 0.74）。"""
    return float(np.pi / (3.0 * np.sqrt(2.0)) * (2.0 * radius_nm / a_nm) ** 3)


def bragg_opal(a_nm, radius_nm, n_sphere, n_gap, n_inc=1.0, theta_deg=0.0, n_iter=30):
    """面心立方の (111) 面の 1 次の Bragg 反射の波長（Bragg–Snell の式）[nm]:
        λ = 2·d₁₁₁·√(n_eff² − n_inc²·sin²θ)、d₁₁₁ = a√(2/3)、n_eff² = f·n_球² + (1 − f)·n_すき間²
    θ は入射側の媒質（屈折率 n_inc）での入射角。n_sphere・n_gap は数か、波長 [nm] → 複素屈折率の関数
    （分散があれば λ について反復して解く。実部だけ使う）。全反射などで解が無ければ None。"""
    f = opal_filling(radius_nm, a_nm)
    d = a_nm * np.sqrt(2.0 / 3.0)
    val = lambda v, wl: float(np.real(complex(v(wl)))) if callable(v) else float(np.real(complex(v)))
    s2 = (float(np.real(complex(n_inc))) * np.sin(np.radians(theta_deg))) ** 2
    wl = 2.0 * d * 1.5
    for _ in range(n_iter):
        neff2 = f * val(n_sphere, wl) ** 2 + (1.0 - f) * val(n_gap, wl) ** 2
        if neff2 <= s2:
            return None
        new = 2.0 * d * np.sqrt(neff2 - s2)
        if abs(new - wl) < 1e-6:
            break
        wl = new
    return float(wl)
