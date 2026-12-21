"""寸法（直径・周期・高さ）を振った反射の地図と、そこに重ねる共鳴の線。Streamlit 非依存。

S4 の計算は s4_parallel のワーカーで（構造 × 波長の塊）を並列に解く。重ねる線は追加の S4 計算なしで出す:
孤立した同じ体積の球の磁気・電気双極子の共鳴波長（mie.py）と、回折の境目（lattice.py）。
"""
import numpy as np

from .lattice import rayleigh_anomalies
from .mie import equivalent_sphere_diameter, multipole_cross_sections, peaks


def solve_structures(structs, wls, theta_rad, phi_rad, norder, nk_fn_map, env_fn, sub_fn, pol_deg,
                     stop_event=None, progress_cb=None):
    """structs: [{'layers', 'pitch_x_um', 'pitch_y_um', 'gamma_deg'}, …] → {'R0', 'R_total'}（各 [構造, 波長]、
    解かなかった点は NaN）。pol_deg = None は偏光していない光（s と p の平均）。"""
    from .. import s4_parallel
    wls = np.asarray(wls, float)
    nk = s4_parallel._sample_map(nk_fn_map, wls)
    env, sub = s4_parallel._sample(env_fn, wls), s4_parallel._sample(sub_fn, wls)
    n_lay = max(len(s['layers']) for s in structs)
    conc = s4_parallel.max_concurrency(n_lay + 2, norder)
    plan = [(k, sl) for k in range(len(structs))
            for _, sl in s4_parallel._chunks(1, len(wls), s4_parallel.n_workers(), fine=True)]
    tasks = [(wls[sl], float(theta_rad), float(phi_rad), s['pitch_x_um'], s['pitch_y_um'], int(norder), s['layers'],
              {m: v[sl] for m, v in nk.items()}, env[sl], sub[sl], s['gamma_deg'],
              None if pol_deg is None else float(pol_deg))
             for k, sl in plan for s in [structs[k]]]
    parts = s4_parallel._run(s4_parallel._solve_2d_chunk, tasks, progress_cb, stop_event, max_inflight=conc)
    out = {q: np.full((len(structs), len(wls)), np.nan) for q in ('R0', 'R_total')}
    for (k, sl), part in zip(plan, parts):
        if part is not None:
            out['R0'][k, sl], out['R_total'][k, sl] = part[0], part[1]
    return out


def dipole_lines(values, kind, radius_of, height_of, nk_fn, n_env, wls):
    """振った値ごとの、同じ体積の孤立した球の磁気双極子・電気双極子の共鳴波長（範囲内で一番長波長の山）。
    radius_of(v)・height_of(v) は値 → 半径・高さ。→ {'MD': [値ごとの λ or None], 'ED': […]}。"""
    wl = np.arange(min(wls), max(wls) + 0.5, 2.0)
    n_sph = np.array([complex(nk_fn(w)) for w in wl])
    out = {'MD': [], 'ED': []}
    for v in values:
        d = equivalent_sphere_diameter(kind, radius_of(v), height_of(v))
        C = multipole_cross_sections(n_sph, d, wl, n_env)
        for key in ('MD', 'ED'):
            p = peaks(wl, C[key])
            out[key].append(p[-1] if p else None)
    return out


def anomaly_lines(values, lattice_of, n_env, n_sub_fn, theta_deg, phi_deg, wls):
    """振った値（周期など）ごとの、空気（環境）側・基板側の一番長い回折の境目の波長。
    lattice_of(v) → (a1_nm, a2_nm)。→ {'env': [λ or None], 'sub': […]}。"""
    out = {'env': [], 'sub': []}
    for v in values:
        a1, a2 = lattice_of(v)
        for side, n_side in (('env', n_env), ('sub', n_sub_fn)):
            ra = rayleigh_anomalies(a1, a2, n_env, n_side, theta_deg, phi_deg, (min(wls), max(wls)), max_order=2)
            out[side].append(ra[0]['wl'] if ra else None)
    return out


def resonance_lines(infos, wls, theta_deg, phi_deg, n_env, n_sub_fn):
    """振った値ごとの、地図に重ねる線の波長（範囲に無ければ None）:
    'MD'・'ED'（孤立した同じ体積の球の、一番長波長の山）、'bragg'（オパールの (111) の Bragg 反射）、
    'env'・'sub'（空気側・基板側の一番長い回折の境目）。
    infos: [{'a1', 'a2'（nm）, 'd_eq'（同じ体積の球の直径）, 'n_sphere'・'n_bg'（波長 → 屈折率の関数）,
             'opal': (a_nm, radius_nm) or None}, …]。"""
    from .lattice import bragg_opal
    wl = np.arange(min(wls), max(wls) + 0.5, 2.0)
    lo, hi = min(wls), max(wls)
    out = {k: [] for k in ('MD', 'ED', 'bragg', 'env', 'sub')}
    for info in infos:
        n_sph = np.array([complex(info['n_sphere'](w)) for w in wl])
        n_bg = np.array([float(np.real(complex(info['n_bg'](w)))) for w in wl])
        C = multipole_cross_sections(n_sph, info['d_eq'], wl, n_bg)
        for key in ('MD', 'ED'):
            p = peaks(wl, C[key])
            out[key].append(p[-1] if p else None)
        b = None
        if info.get('opal'):
            a, r = info['opal']
            b = bragg_opal(a, r, info['n_sphere'], info['n_bg'], n_env, theta_deg)
        out['bragg'].append(b if b is not None and lo <= b <= hi else None)
        for side, n_side in (('env', n_env), ('sub', n_sub_fn)):
            ra = rayleigh_anomalies(info['a1'], info['a2'], n_env, n_side, theta_deg, phi_deg, (lo, hi), max_order=2)
            out[side].append(ra[0]['wl'] if ra else None)
    return out
