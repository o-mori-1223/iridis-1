"""計算結果・解析記録 → 発色の評価に渡す「設計」（RCWA2D/color_eval.py の dict）。Streamlit に依存しない。

角度掃引では、色見本と同じ 0°・30°・60° のスペクトル（掃引とは別に計算したもの）を使う。無ければ掃引の角度の
うち 0°・30°・60° に当たるもの。単一角度ではその角度だけ（角度安定性は出ない）。
"""
import numpy as np

from RCWA2D.color_eval import EVAL_THETAS

from .column_calc import component_1d
from .records import from_jsonable_array

COMPONENT_1D = {'single': '指定次数', 'diff': '回折光 (m≠0)', 'total': '全次数の合計'}
COMPONENT_2D = {'R0': 'R0（0 次・鏡面）', 'R_total': 'R_total（全伝搬次数）', 'T0': 'T0（0 次の透過）',
                'T_total': 'T_total（全次数の透過）'}


def _arr(x):
    return np.asarray(from_jsonable_array(x), float)


def _eval_rows(thetas):
    """thetas のうち 0°・30°・60° に当たる行の番号と角度。"""
    th = np.asarray(thetas, float).reshape(-1)
    return [(int(np.argmin(np.abs(th - t))), t) for t in EVAL_THETAS if np.min(np.abs(th - t)) < 0.01]


def _from_sp(pairs, Rs, Rp):
    """pairs: [(行, 角度)] → {(角度, 'avg'/'s'/'p'): R}。"""
    out = {}
    for i, t in pairs:
        s, p = Rs[i], Rp[i]
        out[(float(t), 'avg')] = 0.5 * (s + p)
        out[(float(t), 's')] = s
        out[(float(t), 'p')] = p
    return out


def linear_pol_name(pol_deg):
    """直線偏光で計算したときの偏光の名前（ψ=0° は s、±90° は p）。"""
    if pol_deg is None:
        return 'avg'
    if pol_deg == 0:
        return 's'
    if abs(pol_deg) == 90:
        return 'p'
    return f'ψ={pol_deg:g}°'


def make_design(name, wl, spectra, *, structure='', materials='', dims='', source='', component='', notes=None,
                robust=None):
    return {'name': name, 'structure': structure, 'materials': materials, 'dims': dims, 'source': source,
            'component': component, 'wl': np.asarray(wl, float).reshape(-1), 'spectra': spectra,
            'notes': list(notes or []), 'robust': robust}


# ---------------------------------------------------------------- 1D

def spectra_1d_sweep(r, suffix):
    """1D 角度掃引の結果（計算画面の result・解析記録の result は同じ形）と光成分 suffix → スペクトル。"""
    sw = r.get('swatch') or {}
    if r.get('show_swatches') and len(sw.get(f'Rp_{suffix}', [])):
        pairs = _eval_rows(r['swatch_thetas'])
        return _from_sp(pairs, _arr(sw[f'Rs_{suffix}']), _arr(sw[f'Rp_{suffix}']))
    key = {'single': '{}2d', 'diff': '{}_diff_2d', 'total': '{}_total_2d'}[suffix]
    return _from_sp(_eval_rows(_arr(r['angle_ar'])), _arr(r[key.format('Rs')]), _arr(r[key.format('Rp')]))


def spectra_1d_single(theta, Rs, Rp):
    return _from_sp([(0, theta)], np.atleast_2d(_arr(Rs)), np.atleast_2d(_arr(Rp)))


def _single_1d_from_record(r, suffix):
    norder, m = int(r['norder']), int(r.get('repr_order', 0))
    Rs, Rp = (component_1d(_arr(r[k]), norder, suffix, m) for k in ('irs', 'irp'))
    return spectra_1d_single(float(r['inc_angle']), Rs, Rp)


# ---------------------------------------------------------------- 2D

def spectra_2d(src, thetas, qkey, pol_deg, only_eval):
    """2D の結果（計算画面の result / swatch_result、解析記録の result / swatch）→ スペクトル。
    偏光なしで計算したもの（by_pol あり）は 平均・s・p、直線偏光はその偏光だけ。
    only_eval=True なら 0°・30°・60° の行だけ（角度掃引）、False なら全部の角度（単一角度）。"""
    th = np.asarray(thetas, float).reshape(-1)
    pairs = _eval_rows(th) if only_eval else [(i, float(t)) for i, t in enumerate(th)]

    def rows(z):
        return np.atleast_2d(_arr(z))
    if 'by_pol' in src:
        return _from_sp(pairs, rows(src['by_pol']['s'][qkey]), rows(src['by_pol']['p'][qkey]))
    Z, name = rows(src[qkey]), linear_pol_name(pol_deg)
    return {(float(t), name): Z[i] for i, t in pairs}


def design_2d_calc(cs, qkey, name, structure):
    """2D の計算画面（calc_state）から。"""
    sweep = cs['angle_mode'] == '角度掃引'
    sw = cs.get('swatch_result')
    if sweep and sw is not None:
        spectra = spectra_2d(sw, EVAL_THETAS, qkey, cs.get('pol_deg'), True)
    else:
        spectra = spectra_2d(cs['result'], cs['theta_deg_ar'], qkey, cs.get('pol_deg'), sweep)
    return make_design(name, cs['wl_ar'], spectra, structure=structure, source='計算結果',
                       component=COMPONENT_2D.get(qkey, qkey))


# ---------------------------------------------------------------- 解析記録

def _saved_robust(r, component):
    """記録に入っている寸法のばらつき（計算画面で計算してから保存したもの）。無ければ None。"""
    rob = (r.get('color_robust') or {}).get(component)
    if not rob:
        return None
    cases = [dict(c, spectra={k: _arr(v) for k, v in c['spectra'].items()}) for c in rob.get('cases', [])]
    return dict(rob, cases=cases, saved=True)


def design_from_record(row, component):
    """解析記録の 1 行 → 設計。component は 2D なら 'R0' など、1D なら 'single'/'diff'/'total'。"""
    r = row['result']
    wl = _arr(r['wl_nm'])
    summ = row.get('summary') or {}
    meta = dict(structure=summ.get('text', ''), materials='、'.join(row.get('materials') or []),
                source=f"解析記録 {str(row.get('id', ''))[:8]}", robust=_saved_robust(r, component))
    if row['mode'] == '2d':
        sw = r.get('swatch')
        if sw is not None:
            spectra = spectra_2d(sw, sw['theta_deg'], component, r.get('pol_deg'), True)
        else:
            th = r['theta_deg']
            spectra = spectra_2d(r, th, component, r.get('pol_deg'), len(np.atleast_1d(th)) > 1)
        return make_design(row.get('title', ''), wl, spectra, component=COMPONENT_2D.get(component, component), **meta)
    spectra = (_single_1d_from_record(r, component) if r['mode'] == 'single' else spectra_1d_sweep(r, component))
    return make_design(row.get('title', ''), wl, spectra, component=COMPONENT_1D.get(component, component), **meta)
