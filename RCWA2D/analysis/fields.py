"""S4 で解いた配列の中の場から、粒子の多重極・吸収の内訳・場の断面を取り出す。Streamlit 非依存。

座標: S4 の z は一番上の層（厚さ 0 の環境の層）の上面を 0 として下向きに増える（µm）。ここでは nm で扱う。
粒子の層（top-first の layers のうち、粒子の材料の円を持つ層）は粒子の上から順に並ぶ。

場は 1 つの高さごとに単位胞全体の格子でまとめて取り出す（GetFieldsOnGrid。1 点ずつの GetFields より
ずっと速い）。S4 の格子の値にはブロッホの位相 exp(i k∥·r) が掛かっていないので、ここで掛ける
（斜め入射で、粒子の中の位置による位相の違いを正しく扱うため）。

RCWA の場は面内をフーリエ級数で表すので、粒子の縁で波打つ（ギブス現象）。多重極は粒子全体の積分なので
比較的安定だが、断面図の縁の細かい模様は信用しない。球・半球は薄い円盤の積み重ね（階段近似）。

ワーカーで解く関数（analyze_wavelength・field_maps）は 1 つのタスク（タプル）を受け取る。材料の n,k は
呼び出し側で波長ごとの値にしておく（関数はプロセス間で渡せない）。
"""
import math

import numpy as np

from .multipole import cross_sections, multipoles

DZ_MAX_NM = 10.0          # 粒子の層の中で場を取り出す高さの間隔の上限
GRID_STEP_NM = 5.0        # 面内の格子の間隔の目安
GRID_MAX = 160


# ---------------------------------------------------------------- 粒子の形
def particles_info(layers, material):
    """layers（top-first、S4 に渡すもの）の中の、材料 material の粒子 → [粒子]（上から）。
    同じ中心 (cx, cy) の円が続けて並ぶ層を 1 つの粒子とみなす（オパールでは 1 つの層に別の球の断面が並ぶ）。
    粒子 = {'material', 'slices': [{'layer', 'z_top_nm', 'thickness_nm', 'radius_nm', 'bg_material'}, …],
    'center_nm': (cx, cy, z)（体積の重心。z は S4 の座標）, 'height_nm', 'volume_nm3', 'z_top_nm', 'z_bottom_nm'}。"""
    z, done, open_ = 0.0, [], {}
    for i, L in enumerate(layers):
        seen = set()
        for d in L.get('disks', []):
            if d['material'] != material or d['radius_nm'] <= 0:
                continue
            key = (round(d['cx_nm'], 6), round(d['cy_nm'], 6))
            if key in seen:
                raise ValueError('1 つの層の同じ位置に同じ材料の円が 2 つあります（扱えません）。')
            seen.add(key)
            p = open_.get(key)
            if p is None or p['slices'][-1]['layer'] != i - 1:
                if p is not None:
                    done.append(p)
                p = open_[key] = {'key': key, 'slices': []}
            p['slices'].append({'layer': i, 'z_top_nm': z, 'thickness_nm': float(L['thickness_nm']),
                                'radius_nm': float(d['radius_nm']), 'bg_material': L['bg_material']})
        z += float(L['thickness_nm'])
    done += list(open_.values())
    if not done:
        raise ValueError(f'材料 {material} の粒子が層構成にありません。')
    out = []
    for p in done:
        sl = p['slices']
        vols = np.array([np.pi * s['radius_nm'] ** 2 * s['thickness_nm'] for s in sl])
        zc = float(np.sum(vols * np.array([s['z_top_nm'] + 0.5 * s['thickness_nm'] for s in sl])) / np.sum(vols))
        top, bot = sl[0]['z_top_nm'], sl[-1]['z_top_nm'] + sl[-1]['thickness_nm']
        out.append({'material': material, 'slices': sl, 'center_nm': (float(p['key'][0]), float(p['key'][1]), zc),
                    'height_nm': bot - top, 'volume_nm3': float(np.sum(vols)), 'z_top_nm': top, 'z_bottom_nm': bot})
    return sorted(out, key=lambda q: q['center_nm'][2])


def particle_info(layers, material):
    """粒子が 1 つだけの構造の粒子（particles_info の 1 つ目）。2 つ以上なら ValueError。"""
    parts = particles_info(layers, material)
    if len(parts) > 1:
        raise ValueError(f'材料 {material} の粒子が {len(parts)} 個あります（1 個の構造だけ）。')
    return parts[0]


def total_thickness_nm(layers):
    return float(sum(L['thickness_nm'] for L in layers))


# ---------------------------------------------------------------- 格子
def grid_size(a1_nm, a2_nm, basis):
    """面内の格子の点の数（両方向で同じ）。使う回折次数をすべて表せて（2·max|g| + 1 より多く）、
    間隔が GRID_STEP_NM 程度になる数。"""
    gmax = max((max(abs(g1), abs(g2)) for g1, g2 in basis), default=1)
    n = max(2 * gmax + 3, int(math.ceil(max(np.linalg.norm(a1_nm), np.linalg.norm(a2_nm)) / GRID_STEP_NM)))
    n = min(max(n, 2 * gmax + 3), max(GRID_MAX, 2 * gmax + 3))
    return n + (n % 2)   # 偶数（中心を通る線が格子に乗るように）


def grid_points(a1_nm, a2_nm, n, center_xy=(0.0, 0.0)):
    """格子の点 (i, j)（r = (i/n)·a1 + (j/n)·a2）の、中心 center_xy に一番近い周期像の位置 → [n(j), n(i), 2]。"""
    a1, a2 = np.asarray(a1_nm, float), np.asarray(a2_nm, float)
    A = np.stack([a1, a2], axis=1)                       # 列が a1, a2
    i = np.arange(n)
    fu, fv = np.meshgrid(i / n, i / n)                   # [j, i]
    c = np.linalg.solve(A, np.asarray(center_xy, float))  # 中心の分数座標
    du, dv = fu - c[0], fv - c[1]
    du -= np.round(du)
    dv -= np.round(dv)
    best = None
    for su in (-1, 0, 1):                                # 斜めの格子でも一番近い像を選ぶ
        for sv in (-1, 0, 1):
            d = (du + su)[..., None] * a1 + (dv + sv)[..., None] * a2
            dist = np.sum(d * d, axis=-1)
            if best is None:
                best, bd = d, dist
            else:
                take = dist < bd
                best = np.where(take[..., None], d, best)
                bd = np.where(take, dist, bd)
    return best + np.asarray(center_xy, float)


def _grid_fields(sim, z_nm, n):
    E, H = sim.GetFieldsOnGrid(z_nm / 1000.0, (n, n))
    to = lambda F: (np.frombuffer(F, dtype=np.float64).view(np.complex128)).reshape(n, n, 3).copy()
    return to(E), to(H)


# ---------------------------------------------------------------- S4 の準備
def _const_fn(v):
    v = complex(v)
    return lambda wl: v


def _build_sim(spec, nk_map_wl, n_env, n_sub):
    """spec → (sim, layers, 材料名, n,k 関数の表, 環境・基板の関数)。"""
    from .. import s4lab as S4
    from ..rcwa_s4_array2d_backend import (_collect_material_names, build_array_geometry,
                                           simplify_full_cell_regions)
    a1, a2 = spec['a1_um'], spec['a2_um']
    layers = spec['layers']
    if abs(a1[1]) < 1e-15 and abs(a2[0]) < 1e-15:
        layers = simplify_full_cell_regions(layers, a1[0], a2[1], 90.0)
    names = _collect_material_names(layers)
    sim = S4.New(Lattice=(tuple(a1), tuple(a2)), NumBasis=int(spec['norder']))
    build_array_geometry(sim, layers, names)
    fn_map = {k: _const_fn(v) for k, v in nk_map_wl.items()}
    return sim, layers, names, fn_map, _const_fn(n_env), _const_fn(n_sub)


def _eps_of(name, nk_map_wl, n_env, n_sub):
    from ..rcwa_s4_array2d_backend import ENV_MATERIAL, SUBST_MATERIAL
    n = complex(n_env) if name == ENV_MATERIAL else complex(n_sub) if name == SUBST_MATERIAL else complex(nk_map_wl[name])
    return n * n


def _k_par_nm(wl_nm, n_env, theta_deg, phi_deg):
    k = 2.0 * np.pi / wl_nm * float(np.real(n_env)) * np.sin(np.radians(theta_deg))
    return k * np.array([np.cos(np.radians(phi_deg)), np.sin(np.radians(phi_deg))])


def _solve(sim, wl, spec, names, fn_map, env_fn, sub_fn, psi):
    from ..rcwa_s4_array2d_backend import _BasisCache, _solve_one_point
    return _solve_one_point(sim, wl, np.radians(spec['theta_deg']), np.radians(spec['phi_deg']), names, fn_map,
                            env_fn, sub_fn, _BasisCache(), psi)


def _layer_absorption(sim, layers, part_layers):
    """層ごとの電力の差 → (粒子の層での吸収, ほかの層での吸収)（入射の電力で割った値）。"""
    inc = sim.GetPowerFlux('__env_super__')[0].real
    net = []
    for i in range(len(layers)):
        f, b = sim.GetPowerFlux(f'L{i}')
        net.append((f + b).real / inc)
    f, b = sim.GetPowerFlux('__subst__')
    net.append((f + b).real / inc)
    a = [net[i] - net[i + 1] for i in range(len(layers))]
    a_part = float(sum(a[i] for i in part_layers))
    return a_part, float(sum(a) - a_part)


def _particle_points(spec, part, a1_nm, a2_nm, n):
    """粒子の中で場を取り出す点 → [(z_nm, 格子の点の番号 (j, i) のマスク, 位置 [点, 3]（重心から）, dV, 背景の材料)]。"""
    cx, cy, zc = part['center_nm']
    xy = grid_points(a1_nm, a2_nm, n, (cx, cy))
    area = abs(a1_nm[0] * a2_nm[1] - a1_nm[1] * a2_nm[0]) / (n * n)
    d2 = (xy[..., 0] - cx) ** 2 + (xy[..., 1] - cy) ** 2
    out = []
    for s in part['slices']:
        mask = d2 <= s['radius_nm'] ** 2
        if not mask.any():
            continue
        nz = max(1, int(math.ceil(s['thickness_nm'] / DZ_MAX_NM)))
        dz = s['thickness_nm'] / nz
        for k in range(nz):
            z = s['z_top_nm'] + (k + 0.5) * dz
            pts = np.column_stack([xy[mask][:, 0] - cx, xy[mask][:, 1] - cy, np.full(mask.sum(), z - zc)])
            out.append((z, mask, pts, area * dz, s['bg_material'], xy[mask]))
    return out


# ---------------------------------------------------------------- ワーカーのタスク
def analyze_wavelength(task):
    """1 波長: R0・R_total・T0・T_total・吸収の内訳・多重極の散乱断面積（偏光ごとに解いて平均）。
    粒子が複数（オパール）なら、多重極は粒子ごと（'ED_each' など、上から）と、その平均（'ED' など）。

    task = (wl_nm, spec, nk_map_wl, n_env, n_sub)。spec: {'a1_um', 'a2_um', 'norder', 'layers', 'theta_deg',
    'phi_deg', 'pols': [ψ, …]（0 = s、90 = p。複数なら平均）, 'material'（粒子の材料）, 'exact': bool}。
    多重極は S4 の座標（右手系、z は層の並びの向き）のまま計算する（散乱断面積は向きによらない）。"""
    wl, spec, nk_map_wl, n_env, n_sub = task
    sim, layers, names, fn_map, env_fn, sub_fn = _build_sim(spec, nk_map_wl, n_env, n_sub)
    parts = particles_info(layers, spec['material'])
    part_layers = sorted({s['layer'] for p in parts for s in p['slices']})
    a1_nm, a2_nm = np.array(spec['a1_um']) * 1000.0, np.array(spec['a2_um']) * 1000.0
    eps_p = _eps_of(spec['material'], nk_map_wl, n_env, n_sub)
    k_par = _k_par_nm(wl, n_env, spec['theta_deg'], spec['phi_deg'])
    acc = {}
    for psi in spec['pols']:
        r0, rt, t0, tt = _solve(sim, wl, spec, names, fn_map, env_fn, sub_fn, psi)
        n = grid_size(a1_nm, a2_nm, sim.GetBasisSet())
        cache = {}                       # 高さごとの場（オパールでは同じ高さに別の球の断面がある）
        per = []
        for part in parts:
            pts_all, P_all, dV_all = [], [], []
            for z, mask, pts, dV, bg, xy_abs in _particle_points(spec, part, a1_nm, a2_nm, n):
                zk = round(z, 6)
                if zk not in cache:
                    cache[zk] = _grid_fields(sim, z, n)[0]
                Ein = cache[zk][mask] * np.exp(1j * (xy_abs @ k_par))[:, None]
                pts_all.append(pts)
                P_all.append((eps_p - _eps_of(bg, nk_map_wl, n_env, n_sub)) * Ein)
                dV_all.append(np.full(len(pts), dV))
            mom = multipoles(np.vstack(pts_all), np.vstack(P_all), np.concatenate(dV_all), wl, n_env,
                             exact=spec.get('exact', True))
            per.append(cross_sections(mom, wl, n_env))
        a_part, a_other = _layer_absorption(sim, layers, part_layers)
        vals = dict(R0=r0, R_total=rt, T0=t0, T_total=tt, A_particle=a_part, A_other=a_other,
                    **{q: float(np.mean([c[q] for c in per])) for q in per[0]})
        for k, v in vals.items():
            acc[k] = acc.get(k, 0.0) + float(v) / len(spec['pols'])
        for q in per[0]:
            acc[q + '_each'] = acc.get(q + '_each', 0.0) + np.array([c[q] for c in per]) / len(spec['pols'])
    acc['n_grid'] = n
    return acc


def field_maps(task):
    """選んだ波長の場の断面: a1 方向・a2 方向の縦の断面（粒子の中心を通る）と、粒子の重心の高さの横の断面。

    task = (wl_nm, spec, nk_map_wl, n_env, n_sub, z_list_nm)。spec['pols'] は 1 つ（ψ）。
    戻り値: {'s1', 's2'（中心からの距離 [nm]）, 'z'（上向き、基板の表面 = 0 の高さ [nm]）, 'E1', 'H1', 'E2', 'H2'（[z, s, 3]、
    成分は (x, y, z) で z は上向き）, 'xy'（[n, n, 2] 横の断面の点の位置）, 'Exy', 'Hxy', 'z_xy', 'R0', 'n_env', 'part'}。"""
    wl, spec, nk_map_wl, n_env, n_sub, z_list = task
    sim, layers, names, fn_map, env_fn, sub_fn = _build_sim(spec, nk_map_wl, n_env, n_sub)
    parts = particles_info(layers, spec['material'])
    part = parts[0]                                # 一番上の粒子の中心を通る断面
    a1_nm, a2_nm = np.array(spec['a1_um']) * 1000.0, np.array(spec['a2_um']) * 1000.0
    r0, rt, t0, tt = _solve(sim, wl, spec, names, fn_map, env_fn, sub_fn, spec['pols'][0])
    n = grid_size(a1_nm, a2_nm, sim.GetBasisSet())
    cx, cy, zc = part['center_nm']
    xy = grid_points(a1_nm, a2_nm, n, (cx, cy))
    phase = np.exp(1j * (xy @ _k_par_nm(wl, n_env, spec['theta_deg'], spec['phi_deg'])))[..., None]
    # 中心を通る線: 中心に一番近い格子の点から、a1 方向（j 一定）と a2 方向（i 一定）
    d2 = (xy[..., 0] - cx) ** 2 + (xy[..., 1] - cy) ** 2
    j0, i0 = np.unravel_index(np.argmin(d2), d2.shape)
    order = lambda v: np.argsort(v)
    u1, u2 = a1_nm / np.linalg.norm(a1_nm), a2_nm / np.linalg.norm(a2_nm)
    s1 = (xy[j0, :, :] - (cx, cy)) @ u1
    s2 = (xy[:, i0, :] - (cx, cy)) @ u2
    o1, o2 = order(s1), order(s2)
    z_surface = total_thickness_nm(layers)
    flip = np.array([1.0, 1.0, -1.0])            # 表示は z を上向きに

    def fields_at(z):
        E, H = _grid_fields(sim, z, n)
        return E * phase * flip, H * phase * flip

    E1, H1, E2, H2 = [], [], [], []
    for z in z_list:
        E, H = fields_at(z)
        E1.append(E[j0, o1]); H1.append(H[j0, o1])
        E2.append(E[o2, i0]); H2.append(H[o2, i0])
    Exy, Hxy = fields_at(zc)
    return {'s1': s1[o1], 's2': s2[o2], 'z': z_surface - np.asarray(z_list, float),
            'E1': np.array(E1), 'H1': np.array(H1), 'E2': np.array(E2), 'H2': np.array(H2),
            'xy': xy - (cx, cy), 'Exy': Exy, 'Hxy': Hxy, 'z_xy': z_surface - zc, 'R0': float(r0),
            'n_env': float(np.real(n_env)), 'u1': u1, 'u2': u2,
            'part': [{'z_lo': z_surface - (s['z_top_nm'] + s['thickness_nm']), 'z_hi': z_surface - s['z_top_nm'],
                      'r': s['radius_nm']} for s in part['slices']],
            'outline1': _cut_outlines(parts, (cx, cy), u1, a1_nm, a2_nm, z_surface, (s1.min(), s1.max())),
            'outline2': _cut_outlines(parts, (cx, cy), u2, a1_nm, a2_nm, z_surface, (s2.min(), s2.max())),
            'circles_xy': _plane_circles(layers, spec['material'], zc, (cx, cy), a1_nm, a2_nm, xy - (cx, cy))}


def _images(a1_nm, a2_nm, m=2):
    return [i * np.asarray(a1_nm) + j * np.asarray(a2_nm) for i in range(-m, m + 1) for j in range(-m, m + 1)]


def _cut_outlines(parts, center, u, a1_nm, a2_nm, z_surface, s_range):
    """縦の断面（center を通り u の向き）が切る粒子の輪郭 → [[{'z_lo', 'z_hi', 's_lo', 's_hi'}（上から）], …]
    （粒子・周期像ごと。高さは基板の表面 = 0 の上向き）。"""
    c, u = np.asarray(center, float), np.asarray(u, float)
    out = []
    for p in parts:
        for img in _images(a1_nm, a2_nm):
            q = np.asarray(p['center_nm'][:2]) + img - c
            s0, dperp = float(q @ u), abs(float(q[0] * u[1] - q[1] * u[0]))
            rows = []
            for sl in p['slices']:
                if sl['radius_nm'] <= dperp:
                    continue
                h = float(np.sqrt(sl['radius_nm'] ** 2 - dperp ** 2))
                lo, hi = max(s0 - h, s_range[0]), min(s0 + h, s_range[1])
                if lo < hi:
                    rows.append({'z_lo': z_surface - (sl['z_top_nm'] + sl['thickness_nm']),
                                 'z_hi': z_surface - sl['z_top_nm'], 's_lo': lo, 's_hi': hi})
            if rows:
                out.append(rows)
    return out


def _plane_circles(layers, material, z_nm, center, a1_nm, a2_nm, xy_rel):
    """横の断面（S4 の高さ z_nm）にある粒子の円 → [(x, y, r)]（center から、表示の範囲にかかる周期像も）。"""
    z, L = 0.0, None
    for L_ in layers:
        if z <= z_nm < z + L_['thickness_nm']:
            L = L_
            break
        z += L_['thickness_nm']
    if L is None:
        return []
    x0, x1, y0, y1 = xy_rel[..., 0].min(), xy_rel[..., 0].max(), xy_rel[..., 1].min(), xy_rel[..., 1].max()
    out = []
    for d in L.get('disks', []):
        if d['material'] != material:
            continue
        for img in _images(a1_nm, a2_nm):
            x, y = d['cx_nm'] + img[0] - center[0], d['cy_nm'] + img[1] - center[1]
            r = d['radius_nm']
            if x + r > x0 and x - r < x1 and y + r > y0 and y - r < y1:
                out.append((float(x), float(y), float(r)))
    return out


# ---------------------------------------------------------------- 呼び出し側（並列）
def _samples(nk_fn_map, env_fn, sub_fn, wls):
    return ([{k: complex(f(float(w))) for k, f in nk_fn_map.items()} for w in wls],
            [complex(env_fn(float(w))) for w in wls], [complex(sub_fn(float(w))) for w in wls])


def solve_spectrum(spec, wls, nk_fn_map, env_fn, sub_fn, stop_event=None, progress_cb=None):
    """波長ごとに analyze_wavelength を並列に解く → {量: [波長]}（解かなかった波長は NaN）。"""
    from .. import s4_parallel
    nk_s, env_s, sub_s = _samples(nk_fn_map, env_fn, sub_fn, wls)
    tasks = [(float(w), spec, nk, ne, ns) for w, nk, ne, ns in zip(wls, nk_s, env_s, sub_s)]
    conc = s4_parallel.max_concurrency(len(spec['layers']) + 2, int(spec['norder']))
    res = s4_parallel._run(analyze_wavelength, tasks, progress_cb, stop_event, max_inflight=conc)
    keys = ('R0', 'R_total', 'T0', 'T_total', 'A_particle', 'A_other', 'ED', 'MD', 'EQ', 'MQ')
    out = {k: np.array([r[k] if r else np.nan for r in res]) for k in keys}
    n_part = next((len(r['ED_each']) for r in res if r), 1)
    for q in ('ED', 'MD', 'EQ', 'MQ'):          # [波長, 粒子（上から）]
        out[q + '_each'] = np.array([r[q + '_each'] if r else np.full(n_part, np.nan) for r in res])
    out['computed'] = np.array([r is not None for r in res])
    return out


def solve_field_maps(spec, wl, z_list_nm, nk_fn_map, env_fn, sub_fn):
    """field_maps をワーカーで解く（S4 のメモリを画面のプロセスと分けるため。ワーカーが 1 つなら直接解く）。"""
    from .. import s4_parallel
    nk_s, env_s, sub_s = _samples(nk_fn_map, env_fn, sub_fn, [wl])
    return s4_parallel._run(field_maps, [(float(wl), spec, nk_s[0], env_s[0], sub_s[0], list(z_list_nm))])[0]
