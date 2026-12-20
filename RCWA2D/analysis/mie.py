"""孤立した球（まわりは一様な媒質）の Mie 理論。S4 に依存しない純粋な関数。

共鳴の解析タブ（配列中の粒子の多重極と比べる基準）と、逆設計の結果の説明（どの大きさでどの波長に共鳴が
出るか）に使う。配列した粒子の反射率そのものは S4 で計算する（基板と隣の粒子の影響で、共鳴の波長は
ここの値からずれる）。円盤や半球には厳密な Mie 解が無いので、同じ体積の球（equivalent_sphere_diameter）を
目安にする。

式は Bohren & Huffman, "Absorption and Scattering of Light by Small Particles"（4.5 節）に従う。
a_l が電気、b_l が磁気の多重極（l = 1 が双極子、2 が四重極）。
"""
import numpy as np
from scipy.special import spherical_jn, spherical_yn

MULTIPOLE_KEYS = ('ED', 'MD', 'EQ', 'MQ')   # 電気双極子・磁気双極子・電気四重極・磁気四重極


def _as_wl_array(v, wl):
    return np.broadcast_to(np.asarray(v, complex), wl.shape)


def mie_coefficients(n_sphere, diameter_nm, wl_nm, n_env=1.0, l_max=4):
    """Mie 係数 → (a, b, x)。a, b は [l−1, 波長] の complex、x はサイズパラメータ π·d·n_env/λ。
    n_sphere・n_env はスカラーか [波長] の複素屈折率（まわりの媒質は吸収しないものとして実部を使う）。"""
    wl = np.atleast_1d(np.asarray(wl_nm, float))
    n_out = np.real(_as_wl_array(n_env, wl))
    m = _as_wl_array(n_sphere, wl) / n_out
    x = np.pi * float(diameter_nm) * n_out / wl
    mx = m * x
    a, b = [], []
    for l in range(1, l_max + 1):
        jx, djx = spherical_jn(l, x), spherical_jn(l, x, True)
        yx, dyx = spherical_yn(l, x), spherical_yn(l, x, True)
        jm, djm = spherical_jn(l, mx), spherical_jn(l, mx, True)
        hx, dhx = jx + 1j * yx, djx + 1j * dyx
        psi, dpsi = x * jx, jx + x * djx
        xi, dxi = x * hx, hx + x * dhx
        psim, dpsim = mx * jm, jm + mx * djm
        a.append((m * psim * dpsi - psi * dpsim) / (m * psim * dxi - xi * dpsim))
        b.append((psim * dpsi - m * psi * dpsim) / (psim * dxi - m * xi * dpsim))
    return np.array(a), np.array(b), x


def mie_multipoles(n_sphere, diameter_nm, wl_nm, n_env=1.0, l_max=4):
    """散乱効率 Q_sca への次数ごとの寄与 → {'a': [l, 波長]（電気）, 'b': [l, 波長]（磁気）}（l = 1 が双極子）。
    n_sphere: [波長] の複素屈折率（n + ik）。"""
    a, b, x = mie_coefficients(n_sphere, diameter_nm, wl_nm, n_env, l_max)
    f = np.array([2.0 / x ** 2 * (2 * l + 1) for l in range(1, l_max + 1)])
    return {'a': f * np.abs(a) ** 2, 'b': f * np.abs(b) ** 2}


def mie_efficiencies(n_sphere, diameter_nm, wl_nm, n_env=1.0, l_max=None):
    """消光・散乱・吸収の効率 → {'Q_ext', 'Q_sca', 'Q_abs'}（各 [波長]。断面積 = 効率 × π(d/2)²）。
    l_max を省くと Wiscombe の目安 x + 4x^(1/3) + 2 まで足す。"""
    wl = np.atleast_1d(np.asarray(wl_nm, float))
    if l_max is None:
        x_max = float(np.max(np.pi * float(diameter_nm) * np.real(_as_wl_array(n_env, wl)) / wl))
        l_max = int(np.ceil(x_max + 4.0 * x_max ** (1.0 / 3.0) + 2.0))
    a, b, x = mie_coefficients(n_sphere, diameter_nm, wl, n_env, l_max)
    w = np.array([2 * l + 1 for l in range(1, l_max + 1)])[:, None]
    q_ext = 2.0 / x ** 2 * np.sum(w * np.real(a + b), axis=0)
    q_sca = 2.0 / x ** 2 * np.sum(w * (np.abs(a) ** 2 + np.abs(b) ** 2), axis=0)
    return {'Q_ext': q_ext, 'Q_sca': q_sca, 'Q_abs': q_ext - q_sca}


def multipole_cross_sections(n_sphere, diameter_nm, wl_nm, n_env=1.0):
    """散乱断面積 [nm²] の多重極ごとの寄与 → {'ED', 'MD', 'EQ', 'MQ'}（各 [波長]）。
    C = (2π/k²)(2l+1)|a_l|²（電気）、|b_l|²（磁気）。配列中の粒子の多重極（multipole.py）と同じ量。"""
    wl = np.atleast_1d(np.asarray(wl_nm, float))
    a, b, _ = mie_coefficients(n_sphere, diameter_nm, wl, n_env, 2)
    k = 2.0 * np.pi * np.real(_as_wl_array(n_env, wl)) / wl
    f = 2.0 * np.pi / k ** 2
    return {'ED': f * 3 * np.abs(a[0]) ** 2, 'MD': f * 3 * np.abs(b[0]) ** 2,
            'EQ': f * 5 * np.abs(a[1]) ** 2, 'MQ': f * 5 * np.abs(b[1]) ** 2}


def equivalent_sphere_diameter(kind, radius_nm, height_nm=None):
    """同じ体積の球の直径 [nm]。kind: 'sphere'・'disk'（円柱、height_nm が要る）・'hemisphere'。"""
    r = float(radius_nm)
    if kind == 'sphere':
        return 2.0 * r
    if kind == 'disk':
        v = np.pi * r ** 2 * float(height_nm)
    elif kind == 'hemisphere':
        v = 2.0 / 3.0 * np.pi * r ** 3
    else:
        raise ValueError(f'同じ体積の球を決められない形です: {kind}')
    return float((6.0 * v / np.pi) ** (1.0 / 3.0))


def peaks(wl, v):
    """[波長] の曲線の極大の波長のリスト（短い順）。"""
    wl, v = np.asarray(wl, float), np.asarray(v, float)
    return [float(wl[k]) for k in range(1, wl.size - 1) if v[k] > v[k - 1] and v[k] >= v[k + 1]]


def _longest_peak(wl, v):
    p = peaks(wl, v)
    return p[-1] if p else None


def dipole_resonances(nk_fn, diameter_nm, n_env=1.0, wl_lo=380.0, wl_hi=1000.0):
    """磁気双極子・電気双極子の共鳴波長 [nm]（最も長波長のピーク。範囲に無ければ None）。"""
    wl = np.arange(wl_lo, wl_hi + 0.5, 2.0)
    q = mie_multipoles(np.array([complex(nk_fn(w)) for w in wl]), diameter_nm, wl, n_env, l_max=1)
    return {'magnetic': _longest_peak(wl, q['b'][0]), 'electric': _longest_peak(wl, q['a'][0])}
