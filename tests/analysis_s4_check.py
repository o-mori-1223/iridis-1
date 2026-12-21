"""共鳴の解析の S4 を使う部分（RCWA2D/analysis/fields.py）の確認。WSL の ~/s4env で、リポジトリのルートから:
    python tests/analysis_s4_check.py          # 1 分ほど（8 並列）
    python tests/analysis_s4_check.py --slow   # 3' も（周期 900 nm・NumBasis 801。メモリと時間が要る）
1. 計画書の試算（結晶 Si の球 直径 150・周期 300 正方・ガラス基板・垂直・s 偏光・NumBasis 81・16 枚）: 配列中の
   磁気双極子 560 nm・電気双極子 490 nm のピーク、R0 の山 0.73（560 nm）。
2. 吸収の内訳の合計: 粒子での吸収 + ほかの層での吸収 + R_total + T_total = 1。
3. NumBasis 81 と 121 での磁気双極子のピーク（情報。2026-12-20 の実測で球の配列は次数の収束が遅い）。
3'. 周期を大きく・基板なしにすると、配列中の磁気双極子のピークが孤立した球の Mie に近づく。周期 600 nm 以下では
   回折の境目の近くの格子の共鳴と重なり、周期 450 nm では NumBasis 121 → 241 でピークが 610 → 570 nm と動いた
   （2026-12-20）ため、周期 900 nm・NumBasis 801（周期の 2 乗に合わせて増やす）で確かめる。
4. 場の断面: 形がそろっている・共鳴で粒子の中に場が集まる。
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from RCWA2D.analysis import fields, mie  # noqa: E402
from RCWA2D.analysis.mie import peaks  # noqa: E402
from RCWA2D.rcwa_s4_array2d_backend import sphere_disk_layers  # noqa: E402
from iridis_app.common import build_nk_fn_map  # noqa: E402

SI = 'cSi_Green2008'   # 結晶 Si（計画書の試算と同じ）


def check(name, cond, detail=''):
    print(('OK  ' if cond else 'NG  ') + name + (f'  ({detail})' if detail else ''), flush=True)
    assert cond, name


def spec_of(P, D, norder, n_slices=16, pols=(0.0,)):
    return {'a1_um': (P / 1000, 0.0), 'a2_um': (0.0, P / 1000), 'norder': norder,
            'layers': sphere_disk_layers(D / 2, SI, n_slices), 'theta_deg': 0.0, 'phi_deg': 0.0,
            'pols': list(pols), 'material': SI, 'exact': True}


def main():
    nk = build_nk_fn_map([SI])
    air = lambda w: 1.0 + 0j
    glass = lambda w: 1.46 + 0j

    # 1・2. 計画書の試算
    wls = np.arange(470.0, 601.0, 10.0)
    t0 = time.time()
    r = fields.solve_spectrum(spec_of(300.0, 150.0, 81), wls, nk, air, glass)
    print(f'  （{len(wls)} 波長 {time.time() - t0:.0f} 秒）')
    md, ed = peaks(wls, r['MD']), peaks(wls, r['ED'])
    i = int(np.nanargmax(r['R0']))
    print('  波長     R0    MD/最大  ED/最大  A粒子   R+T+A')
    for k, w in enumerate(wls):
        print(f'  {w:.0f}  {r["R0"][k]:.3f}  {r["MD"][k] / np.nanmax(r["MD"]):.3f}    {r["ED"][k] / np.nanmax(r["ED"]):.3f}'
              f'    {r["A_particle"][k]:.3f}  {r["R_total"][k] + r["T_total"][k] + r["A_particle"][k] + r["A_other"][k]:.4f}')
    check('試算: R0 の山が 560 nm 付近', abs(wls[i] - 560) <= 10, f'{wls[i]:.0f} nm, R0 = {r["R0"][i]:.2f}')
    check('試算: 配列中の磁気双極子のピークが 560 nm 付近', any(abs(p - 560) <= 10 for p in md), str(md))
    check('試算: 配列中の電気双極子のピークが 490 nm 付近', any(abs(p - 490) <= 10 for p in ed), str(ed))
    s = r['R_total'] + r['T_total'] + r['A_particle'] + r['A_other']
    check('吸収の内訳の合計 = 1', np.nanmax(np.abs(s - 1)) < 1e-6, f'最大のずれ {np.nanmax(np.abs(s - 1)):.1e}')
    check('吸収は粒子の層だけ（周りは空気）', np.nanmax(np.abs(r['A_other'])) < 1e-6)

    # 3. 次数による磁気双極子のピークの動き（情報として出す。収束が遅いので、ここでは判定しない）
    wls = np.arange(540.0, 621.0, 10.0)
    for nb in (81, 121):
        r = fields.solve_spectrum(spec_of(300.0, 150.0, nb), wls, nk, air, glass)
        print(f'  NumBasis {nb}: 磁気双極子のピーク {peaks(wls, r["MD"])} nm・R0 の最大 {np.nanmax(r["R0"]):.3f}')
    check('次数を変えても多重極が計算できる', bool(np.all(np.isfinite(r['MD']))))

    # 3'. 周期を大きく・基板なし → 孤立した球（--slow のときだけ。次数を周期の 2 乗に合わせて増やすので重い）
    if '--slow' in sys.argv:
        wls = np.arange(560.0, 661.0, 10.0)
        t0 = time.time()
        r = fields.solve_spectrum(spec_of(900.0, 150.0, 801, n_slices=8), wls, nk, air, air)
        print(f'  （周期 900 nm・NumBasis 801: {len(wls)} 波長 {time.time() - t0:.0f} 秒）')
        wl_f = np.arange(560.0, 660.5, 1.0)
        iso = mie.multipole_cross_sections(np.array([complex(nk[SI](w)) for w in wl_f]), 150.0, wl_f, 1.0)
        md_iso, md_arr = peaks(wl_f, iso['MD'])[-1], peaks(wls, r['MD'])
        check('大きい周期: 配列中の磁気双極子のピークが孤立した球に近い（±15 nm）',
              bool(md_arr) and min(abs(p - md_iso) for p in md_arr) <= 15, f'配列 {md_arr}・孤立 {md_iso:.0f} nm')

    # 4. 場の断面
    D = 150.0
    z_list = np.linspace(-60.0, D + 60.0, 13)
    t0 = time.time()
    m = fields.solve_field_maps(spec_of(300.0, D, 81), 560.0, z_list, nk, air, glass)
    print(f'  （断面 {len(z_list)} 高さ {time.time() - t0:.1f} 秒、格子 {m["xy"].shape[0]} 点）')
    E1 = np.linalg.norm(m['E1'], axis=-1)
    check('断面: 形がそろっている', m['E1'].shape == (len(z_list), len(m['s1']), 3) and m['Exy'].shape[:2] == m['xy'].shape[:2])
    check('断面: 粒子の中（中心）の |E| が一番上より大きい（共鳴で場が集まる）',
          E1[len(z_list) // 2].max() > E1[0].mean(), f'中心 {E1[len(z_list) // 2].max():.2f}・上 {E1[0].mean():.2f}')

    # 5. オパール（シリカ n = 1.45、直径 250 nm、最密、空気、ガラス基板）: Bragg 反射・層の数・吸収の内訳
    from RCWA2D.analysis import lattice
    from RCWA2D.rcwa_s4_array2d_backend import opal_disk_layers
    a = 250.0
    a1, a2 = np.array([a, 0.0]), np.array([a / 2, a * np.sqrt(3) / 2])
    sil = {'SIL': lambda w: 1.45 + 0j}
    b = lattice.bragg_opal(a, a / 2, 1.45, 1.0)
    wls = np.arange(480.0, 621.0, 10.0)

    def opal_spec(n_layers, stacking='ABC'):
        return {'a1_um': tuple(a1 / 1000), 'a2_um': tuple(a2 / 1000), 'norder': 49,
                'layers': opal_disk_layers(a / 2, a1, a2, n_layers, 'SIL', stacking=stacking), 'theta_deg': 0.0, 'phi_deg': 0.0,
                'pols': [0.0], 'material': 'SIL', 'exact': True}
    t0 = time.time()
    r6 = fields.solve_spectrum(opal_spec(6), wls, sil, air, lambda w: 1.5 + 0j)
    print(f'  （オパール 6 層: {len(wls)} 波長 {time.time() - t0:.0f} 秒）')
    i = int(np.nanargmax(r6['R0']))
    check('オパール: R0 の山が Bragg の式の波長（±10 nm）', abs(wls[i] - b) <= 10, f'山 {wls[i]:.0f} nm・式 {b:.0f} nm')
    s = r6['R_total'] + r6['T_total'] + r6['A_particle'] + r6['A_other']
    check('オパール: 反射＋透過＋吸収 = 1', np.nanmax(np.abs(s - 1)) < 1e-6, f'{np.nanmax(np.abs(s - 1)):.1e}')
    check('オパール: 球ごとの多重極（6 個）', r6['MD_each'].shape == (len(wls), 6))
    check('オパール: Bragg の波長では上の球ほど強く光る（下へ届かない）',
          r6['ED_each'][i, 0] > r6['ED_each'][i, -1], f"上 {r6['ED_each'][i, 0]:.0f}・下 {r6['ED_each'][i, -1]:.0f} nm²")
    r12 = fields.solve_spectrum(opal_spec(12), wls[i:i + 1], sil, air, lambda w: 1.5 + 0j)
    check('オパール: 層を増やすと Bragg の波長の反射が強くなる', r12['R0'][0] > r6['R0'][i],
          f"6 層 {r6['R0'][i]:.3f} → 12 層 {r12['R0'][0]:.3f}")
    rh = fields.solve_spectrum(opal_spec(6, 'AB'), wls, sil, air, lambda w: 1.5 + 0j)
    j = int(np.nanargmax(rh['R0']))
    check('ABAB（hcp）: 垂直の R0 の山も Bragg の式の波長（±10 nm）', abs(wls[j] - b) <= 10,
          f"山 {wls[j]:.0f} nm（R0 {rh['R0'][j]:.3f}）・ABC {r6['R0'][i]:.3f}")
    print('すべて OK')


if __name__ == '__main__':
    main()
