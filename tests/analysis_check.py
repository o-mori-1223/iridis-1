"""共鳴の解析の S4 を使わない部分（RCWA2D/analysis の mie・lattice・multipole）の確認。

実行: python tests/analysis_check.py（リポジトリのルートで。S4 は要らない）。失敗すると AssertionError で止まる。
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from RCWA2D.analysis import fields as fields_mod, lattice, mie, multipole  # noqa: E402


def check(name, cond, detail=''):
    print(('OK  ' if cond else 'NG  ') + name + (f'  ({detail})' if detail else ''))
    assert cond, name


def test_mie_bohren_huffman():
    """Bohren & Huffman 付録 A の例: m = 1.55、x = 5.213（λ = 632.8 nm、半径 525 nm）→ Q_ext = Q_sca = 3.10543。"""
    q = mie.mie_efficiencies(1.55 + 0j, 1050.0, [632.8], 1.0)
    x = np.pi * 1050.0 / 632.8
    check('Mie: サイズパラメータ', abs(x - 5.213) < 1e-3, f'x = {x:.4f}')
    check('Mie: Q_ext（Bohren & Huffman 3.10543）', abs(q['Q_ext'][0] - 3.10543) < 2e-3, f"{q['Q_ext'][0]:.5f}")
    check('Mie: 吸収なしで Q_abs = 0', abs(q['Q_abs'][0]) < 1e-9, f"{q['Q_abs'][0]:.2e}")


def test_mie_small_sphere_rayleigh():
    """小さい球の電気双極子 = Rayleigh 散乱 C = (8π/3) k⁴ a⁶ |(m²−1)/(m²+2)|²。"""
    a, wl, m = 5.0, 600.0, 1.5
    k = 2 * np.pi / wl
    C = mie.multipole_cross_sections(m + 0j, 2 * a, [wl], 1.0)
    ray = 8 * np.pi / 3 * k ** 4 * a ** 6 * abs((m * m - 1) / (m * m + 2)) ** 2
    check('Mie: 小さい球の ED = Rayleigh', abs(C['ED'][0] / ray - 1) < 1e-3, f"比 {C['ED'][0] / ray:.5f}")
    check('Mie: 小さい球では MD ≪ ED', C['MD'][0] < 1e-3 * C['ED'][0])


def test_mie_compat():
    """移す前の関数（逆設計が使う mie_multipoles・dipole_resonances）が同じ値を返す。"""
    from RCWA2D.inverse import mie as old
    q = old.mie_multipoles(np.full(3, 3.9 + 0.02j), 150.0, [500.0, 600.0, 700.0], 1.0, l_max=2)
    C = mie.multipole_cross_sections(np.full(3, 3.9 + 0.02j), 150.0, [500.0, 600.0, 700.0], 1.0)
    area = np.pi * 75.0 ** 2
    check('Mie: Q_sca の寄与 × 断面積 = 散乱断面積（ED）', np.allclose(q['a'][0] * area, C['ED']))
    check('Mie: Q_sca の寄与 × 断面積 = 散乱断面積（MQ）', np.allclose(q['b'][1] * area, C['MQ']))
    r = old.dipole_resonances(lambda w: 3.9 + 0.02j, 150.0)
    check('Mie: 磁気双極子の共鳴が電気双極子より長波長', r['magnetic'] > r['electric'], str(r))


def test_equivalent_sphere():
    d = mie.equivalent_sphere_diameter('disk', 50.0, 100.0)
    check('同じ体積の球: 円柱', abs(np.pi * d ** 3 / 6 - np.pi * 50 ** 2 * 100) < 1e-6, f'{d:.3f} nm')
    d = mie.equivalent_sphere_diameter('hemisphere', 60.0)
    check('同じ体積の球: 半球', abs(d ** 3 - 4 * 60.0 ** 3) < 1e-6, f'{d:.3f} nm')


def test_rayleigh_anomaly():
    sq = lattice.rayleigh_anomalies([300, 0], [0, 300], 1.0, 1.5, 0.0, 0.0, (300, 800))
    check('回折の境目: 正方・垂直 λ = P·n', abs(sq[0]['wl'] - 450.0) < 1e-6 and len(sq[0]['orders']) == 4,
          f"{sq[0]['wl']:.3f} nm {sq[0]['orders']}")
    a = 300.0
    hx = lattice.rayleigh_anomalies([a, 0], [a / 2, a * np.sqrt(3) / 2], 1.0, 1.5, 0.0, 0.0, (300, 800))
    check('回折の境目: 六方・垂直 λ = (√3/2)·a·n', abs(hx[0]['wl'] - np.sqrt(3) / 2 * a * 1.5) < 1e-6
          and len(hx[0]['orders']) == 6, f"{hx[0]['wl']:.3f} nm {len(hx[0]['orders'])} 次数")
    ob = lattice.rayleigh_anomalies([300, 0], [0, 300], 1.0, 1.0, 30.0, 0.0, (300, 800))
    check('回折の境目: 斜め 30°・空気側の (−1, 0) は λ = P(1 + sinθ)', abs(ob[0]['wl'] - 450.0) < 1e-6
          and (-1, 0) in ob[0]['orders'], f"{ob[0]['wl']:.3f} nm")
    disp = lattice.rayleigh_anomalies([300, 0], [0, 300], 1.0, lambda w: 1.4 + 1e-4 * (w - 400), 0, 0, (300, 800))
    w = disp[0]['wl']
    check('回折の境目: 分散のある媒質（λ = P·n(λ) を満たす）', abs(w - 300 * (1.4 + 1e-4 * (w - 400))) < 1e-6, f'{w:.3f} nm')


def _ball(a, h):
    g = np.arange(-a, a + h / 2, h)
    X, Y, Z = np.meshgrid(g, g, g, indexing='ij')
    inside = X ** 2 + Y ** 2 + Z ** 2 <= a * a
    r = np.column_stack([X[inside], Y[inside], Z[inside]])
    return r, np.full(len(r), h ** 3)


def test_multipole_uniform():
    """一様な分極の小さい球: p = P·V、m = 0、四重極 = 0。"""
    a, wl = 10.0, 600.0
    r, dV = _ball(a, 0.5)
    P = np.tile([0, 1.0 + 0.5j, 0], (len(r), 1))
    mom = multipole.multipoles(r, P, dV, wl, 1.0)
    V = dV.sum()
    check('多重極: 一様な分極で p = P·V', abs(mom['p'][1] / (V * (1 + 0.5j)) - 1) < 2e-3, f"{mom['p'][1] / V:.4f}")
    check('多重極: 一様な分極で m ≈ 0', np.max(np.abs(mom['m'])) < 1e-6 * abs(mom['p'][1]))
    check('多重極: 一様な分極で Qe ≈ 0', np.max(np.abs(mom['Qe'])) < 1e-3 * a * abs(mom['p'][1]))


def test_multipole_rotation():
    """渦を巻く分極 P = c ẑ × r: m_z = ½(−iω)c∫(r² − z²)dV = ½(−iω)c·(8π/15)a⁵（長波長近似）、p = 0。"""
    a, wl, c = 20.0, 2000.0, 1.0
    r, dV = _ball(a, 0.5)
    P = c * np.column_stack([-r[:, 1], r[:, 0], np.zeros(len(r))]).astype(complex)
    k0 = 2 * np.pi / wl
    want = 0.5 * (-1j * k0) * c * 8 * np.pi / 15 * a ** 5
    for exact in (False, True):
        mom = multipole.multipoles(r, P, dV, wl, 1.0, exact=exact)
        check(f'多重極: 渦の分極で m_z（{"厳密" if exact else "長波長"}の式）', abs(mom['m'][2] / want - 1) < 1e-2,
              f"比 {mom['m'][2] / want:.4f}")
    check('多重極: 渦の分極で p ≈ 0', np.max(np.abs(mom['p'])) < 1e-6 * abs(want) * k0 * a)


def test_multipole_matches_mie_units():
    """散乱断面積の係数: Mie の a1・b1 から作った双極子 p = 6πi·n²·a1/k³、m = 6πi·n·b1/k³ が、
    mie.multipole_cross_sections の ED・MD と同じ値になる（両方の単位系がそろっていること）。"""
    wl, d, n_env = 600.0, 150.0, 1.33
    a, b, _ = mie.mie_coefficients(3.9 + 0.02j, d, [wl], n_env, 1)
    k = 2 * np.pi * n_env / wl
    mom = {'p': np.array([6j * np.pi * n_env ** 2 * a[0, 0] / k ** 3, 0, 0]),
           'm': np.array([0, 6j * np.pi * n_env * b[0, 0] / k ** 3, 0]), 'Qe': np.zeros((3, 3)), 'Qm': np.zeros((3, 3))}
    C = multipole.cross_sections(mom, wl, n_env)
    ref = mie.multipole_cross_sections(3.9 + 0.02j, d, [wl], n_env)
    check('単位: ED の散乱断面積が Mie と一致', abs(C['ED'] / ref['ED'][0] - 1) < 1e-9, f"{C['ED']:.4g} nm²")
    check('単位: MD の散乱断面積が Mie と一致', abs(C['MD'] / ref['MD'][0] - 1) < 1e-9, f"{C['MD']:.4g} nm²")



def test_bragg_opal():
    """Bragg–Snell の式: シリカ（n = 1.45）の最密のオパール（直径 250 nm）は垂直で約 550 nm、斜めで短く、
    分散のある材料では λ と n(λ) がそろう。"""
    f = lattice.opal_filling(125.0, 250.0)
    check('オパール: 最密の体積の割合 π/(3√2)', abs(f - np.pi / (3 * np.sqrt(2))) < 1e-12, f'{f:.4f}')
    want = 2 * 250 * np.sqrt(2 / 3) * np.sqrt(f * 1.45 ** 2 + (1 - f))
    b0 = lattice.bragg_opal(250.0, 125.0, 1.45, 1.0)
    check('オパール: 垂直の Bragg の波長', abs(b0 - want) < 1e-9 and abs(b0 - 550) < 2, f'{b0:.1f} nm')
    b45 = lattice.bragg_opal(250.0, 125.0, 1.45, 1.0, 1.0, 45.0)
    check('オパール: 45° で短波長へ', abs(b45 - 2 * 250 * np.sqrt(2 / 3) * np.sqrt(want ** 2 / (2 * 250 * np.sqrt(2 / 3)) ** 2 - 0.5)) < 1e-9,
          f'{b45:.1f} nm')
    nf = lambda w: 1.45 + 1e-4 * (600 - w)
    bd = lattice.bragg_opal(250.0, 125.0, nf, 1.0)
    check('オパール: 分散のある材料で自己無撞着',
          abs(bd - 2 * 250 * np.sqrt(2 / 3) * np.sqrt(f * nf(bd) ** 2 + (1 - f))) < 1e-6, f'{bd:.2f} nm')


def test_opal_layers():
    """オパールの層: 球の数・中心・高さがそろい、同じ層の円（周期像を含む）が重ならない。"""
    from RCWA2D.rcwa_s4_array2d_backend import opal_disk_layers
    a = 250.0
    a1, a2 = np.array([a, 0.0]), np.array([a / 2, a * np.sqrt(3) / 2])
    layers = opal_disk_layers(a / 2, a1, a2, 4, 'S', dz_max_nm=5.0)
    total = sum(L['thickness_nm'] for L in layers)
    check('オパール: 全体の高さ = 直径 + 3·a√(2/3)', abs(total - (a + 3 * a * np.sqrt(2 / 3))) < 1e-9, f'{total:.1f} nm')
    parts = fields_mod.particles_info(layers, 'S')
    check('オパール: 球を 4 個に分けられる', len(parts) == 4, str(len(parts)))
    zc = [p['center_nm'][2] for p in parts]
    check('オパール: 球の中心の高さの間隔 = a√(2/3)', np.allclose(np.diff(zc), a * np.sqrt(2 / 3), atol=0.5),
          str(np.round(np.diff(zc), 2)))
    imgs = [i * a1 + j * a2 for i in (-1, 0, 1) for j in (-1, 0, 1)]
    worst = np.inf
    for L in layers:
        ds = L['disks']
        for i, d in enumerate(ds):
            for e in ds[i:]:
                for g in imgs:
                    if e is d and not g.any():
                        continue
                    dist = np.hypot(d['cx_nm'] - e['cx_nm'] - g[0], d['cy_nm'] - e['cy_nm'] - g[1])
                    worst = min(worst, dist - d['radius_nm'] - e['radius_nm'])
    check('オパール: 同じ層の円が重ならない（周期像を含む）', worst > 0, f'一番近いすき間 {worst:.3f} nm')
    try:
        opal_disk_layers(a / 2, a1, np.array([0.0, a]), 3, 'S')
        ok = False
    except ValueError:
        ok = True
    check('オパール: 六方格子でなければ作らない', ok)
    from RCWA2D.rcwa_s4_array2d_backend import opal_sequence, opal_sphere_centers
    check('積み方: AB は ABAB…、ABC は ABCABC…（下から）',
          opal_sequence('AB', 5) == list('ABABA') and opal_sequence('abc', 4) == list('ABCA'))
    bad = []
    for s in ('AAB', 'ABA', 'ABX'):     # 続く 2 層が同じ（くり返しの継ぎ目を含む）・使えない文字
        try:
            opal_sequence(s, 6)
            bad.append(s)
        except ValueError:
            pass
    check('積み方: 重なる並び・使えない文字は断る', not bad, str(bad))
    hc = opal_sphere_centers(a / 2, a1, a2, 4, 'AB')
    check('積み方: ABAB は 1 層おきに同じ位置', np.allclose(hc[0][:2], hc[2][:2]) and np.allclose(hc[1][:2], hc[3][:2])
          and not np.allclose(hc[0][:2], hc[1][:2]))
    lay = opal_disk_layers(a / 2, a1, a2, 4, 'S', dz_max_nm=5.0, stacking='AB')
    parts = fields_mod.particles_info(lay, 'S')
    check('積み方: ABAB でも球を 4 個に分けられる', len(parts) == 4, str(len(parts)))


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
    print('すべて OK')
