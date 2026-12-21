"""寸法のばらつきに対する色の頑健さ: 構造の寸法を ±Δ nm ずらして計算し直したスペクトル。Streamlit に依存しない。

ずらす元は計算した時点の条件（解析記録の params と同じ形）。計算画面でも解析記録の画面でも ctx_from_params で
組み直すので、計算した後に画面を変えても、計算した構造をずらす。
ずらし方（どれも構造の指定を変えてから、いつもと同じ手順で S4 の層を組み直す）:
  2D  周期          周期 x・y（六方格子は a）を ±Δ
      粒子の直径    円盤・球・半球・横倒しシリンダーの直径を ±Δ（半径 ±Δ/2）。隣と重なる側は計算しない
      高さ・膜厚    平坦膜と円盤の厚さを、層ごとに ±Δ（ペア繰り返しの A・B も 1 層ずつ）。球などの高さは直径で決まる
  1D  周期          列の幅を同じ比率で伸び縮みさせて、周期を ±Δ（列の幅の割合は変えない）
      膜厚          膜の厚さ（単層・ペアの A と B・台形層）と基板上げを、層ごとに ±Δ
計算は設計の評価に使った角度（ふつう 0°）・同じ波長・同じ次数・同じ光の成分で、偏光なしなら s と p の両方。
結果は RCWA2D/color_eval.py の robust_eval が、元の色との ΔE₀₀ にまとめる。
"""
import copy

import numpy as np

from RCWA2D import s4_parallel
from RCWA2D.structure_builder import columns_to_layers, expand_graded_columns

from .array2d_model import build_layers, hcylinder_overlaps, lattice_vectors_nm, nearest_neighbor_dist_nm
from .column_calc import calc_1d, component_1d

KINDS_2D = {'pitch': '周期', 'lateral': '粒子の直径', 'height': '高さ・膜厚'}
KINDS_1D = {'pitch': '周期', 'height': '膜厚・基板上げ'}
_MIN_NM = 0.5


# ---------------------------------------------------------------- 構造をずらす

def _subs(lyr):
    """層の中の実体（ペア繰り返しは A と B）。"""
    return [lyr['a'], lyr['b']] if lyr['type'] == 'pair' else [lyr]


def perturb_2d(array_layers, kind, d):
    """2D の層の指定をずらした写しと、変えた数。kind='pitch' は層を変えない（周期は呼び出し側で）。"""
    out, n = copy.deepcopy(array_layers), 0
    if kind == 'pitch':
        return out, 0
    for lyr in out:
        for sub in _subs(lyr):
            t = sub['type']
            if kind == 'lateral' and t in ('disk', 'sphere', 'hemisphere', 'hcylinder', 'opal'):
                sub['radius_nm'] = max(_MIN_NM, float(sub['radius_nm']) + d / 2.0)
                n += 1
            elif kind == 'height' and t in ('film', 'disk'):
                sub['thickness_nm'] = max(_MIN_NM, float(sub['thickness_nm']) + d)
                n += 1
    return out, n


def overlaps_2d(array_layers, a1, a2):
    """粒子が隣の周期の粒子と重なるか（円盤・球・半球は直径と最近接距離、横倒しシリンダーは外形の長方形）。"""
    nn = nearest_neighbor_dist_nm(a1, a2)
    for lyr in array_layers:
        for sub in _subs(lyr):
            if sub['type'] in ('disk', 'sphere', 'hemisphere', 'opal') and 2 * float(sub['radius_nm']) > nn + 1e-6:
                return True
            if sub['type'] == 'hcylinder' and hcylinder_overlaps(sub, a1, a2):
                return True
    return False


def perturb_1d(columns, kind, d):
    out, n = copy.deepcopy(columns), 0
    if kind == 'pitch':
        P = sum(float(c['width']) for c in out)
        f = (P + d) / P if P > 0 else 1.0
        for c in out:
            c['width'] = float(c['width']) * f
        return out, len(out)
    for c in out:
        if float(c.get('subst_raise', 0.0)) > 0:
            c['subst_raise'] = max(_MIN_NM, float(c['subst_raise']) + d)
            n += 1
        for fl in c.get('film_layers', []):
            keys = ('th_a', 'th_b') if fl.get('type') == 'pair' else ('thickness',)
            for k in keys:
                fl[k] = max(_MIN_NM, float(fl[k]) + d)
                n += 1
    return out, n


# ---------------------------------------------------------------- 計算し直す

def _cases(kinds, delta):
    return [(k, s) for k in kinds for s in (+1, -1)]


def run_2d(ctx, kinds, delta, progress_cb=None):
    """ctx: {'array_layers', 'step_regions', 'step_film', 'lens', 'pitch_x_nm', 'pitch_y_nm', 'gamma_deg', 'phi_rad',
    'norder', 'nk_env_fn', 'nk_subst_fn', 'pol_deg'(None = 偏光なし), 'wl', 'theta_deg', 'qkey'}
    → color_eval.robust_eval に渡す dict。"""
    pols = [('s', 0.0), ('p', 90.0)] if ctx['pol_deg'] is None else [(None, float(ctx['pol_deg']))]
    cases, skipped = [], []
    todo = _cases(kinds, delta)
    total = len(todo) * len(pols) * len(ctx['wl'])
    done = [0]
    for kind, sign in todo:
        d = sign * float(delta)
        px, py = float(ctx['pitch_x_nm']), float(ctx['pitch_y_nm'])
        if kind == 'pitch':
            px, py = px + d, py + d
        al, n = perturb_2d(ctx['array_layers'], kind, d)
        label = f"{KINDS_2D[kind]} {d:+g} nm"
        a1, a2 = lattice_vectors_nm(px, py, ctx['gamma_deg'])
        if kind != 'pitch' and n == 0:
            skipped.append(f'{label}: 変える寸法が無い')
            done[0] += len(pols) * len(ctx['wl'])
            continue
        if overlaps_2d(al, a1, a2):
            skipped.append(f'{label}: 隣の粒子と重なるので計算しない')
            done[0] += len(pols) * len(ctx['wl'])
            continue
        layers, nk = build_layers(al, ctx['step_regions'], ctx['step_film'], lens=ctx['lens'], lattice=(a1, a2))
        spectra = {}
        for name, psi in pols:
            base = done[0]

            def cb(k, tot, base=base):
                if progress_cb:
                    progress_cb(base + k, total)
            r = s4_parallel.solve_2d(np.asarray(ctx['wl'], float), np.radians([float(ctx['theta_deg'])]),
                                     ctx['phi_rad'], px / 1000.0, py / 1000.0, int(ctx['norder']), layers, nk,
                                     ctx['nk_env_fn'], ctx['nk_subst_fn'], gamma_deg=ctx['gamma_deg'], pol_deg=psi,
                                     progress_cb=cb)
            done[0] = base + len(ctx['wl'])
            spectra[name if name else _lin_name(psi)] = np.asarray(r[ctx['qkey']], float).reshape(-1)
        cases.append({'kind': kind, 'label': label, 'delta_nm': d, 'spectra': spectra})
    return {'delta_nm': float(delta), 'theta_deg': float(ctx['theta_deg']), 'cases': cases, 'skipped': skipped}


def _lin_name(psi):
    from .color_eval_sources import linear_pol_name
    return linear_pol_name(psi)


def run_1d(ctx, kinds, delta, progress_cb=None):
    """ctx: {'columns', 'graded_n_slices'(None なら展開しない), 'norder', 'nk_fn_map', 'n_env', 'nk_subst_fn', 'wl',
    'theta_deg', 'suffix', 'repr_order'}。"""
    cases, skipped = [], []
    todo = _cases(kinds, delta)
    total = len(todo) * len(ctx['wl'])
    for i, (kind, sign) in enumerate(todo):
        d = sign * float(delta)
        cols, n = perturb_1d(ctx['columns'], kind, d)
        label = f"{KINDS_1D[kind]} {d:+g} nm"
        if n == 0:
            skipped.append(f'{label}: 変える寸法が無い')
            continue
        src = expand_graded_columns(cols, int(ctx['graded_n_slices'])) if ctx.get('graded_n_slices') else cols
        layers = columns_to_layers(src)
        pitch_um = sum(float(c['width']) for c in cols) / 1000.0
        th = float(ctx['theta_deg'])

        def cb(k, tot, base=i * len(ctx['wl'])):
            if progress_cb:
                progress_cb(base + min(k, len(ctx['wl'])), total)
        irp, _, irs, _ = calc_1d(ctx['wl'], [th], pitch_um, int(ctx['norder']), layers, ctx['nk_fn_map'],
                                 ctx['n_env'], ctx['nk_subst_fn'], progress_cb=cb)[th]
        comp = [component_1d(ir, int(ctx['norder']), ctx['suffix'], ctx['repr_order']) for ir in (irs, irp)]
        cases.append({'kind': kind, 'label': label, 'delta_nm': d, 'spectra': {'s': comp[0], 'p': comp[1]}})
    return {'delta_nm': float(delta), 'theta_deg': float(ctx['theta_deg']), 'cases': cases, 'skipped': skipped}


# ---------------------------------------------------------------- 解析記録から

def _spec(v):
    """保存した材質の指定（名前・数値・{'re', 'im'}）→ resolve_nk_fn に渡せる形。"""
    if isinstance(v, (str, int, float)):
        return v
    from .records_restore import _complex
    return _complex(v)


def ctx_from_params(mode, params, result, component, repr_order=None):
    """計算した時点の条件（解析記録の params と同じ形）と結果から、寸法のばらつきの計算を組み直す。
    計算画面（計算したときに写した条件）と解析記録の画面の両方から使う。いまの画面の値は使わないので、
    計算した後に画面を変えても、計算した構造をずらす。
    result に要るもの: 2D は wl_nm・angle_mode・theta_deg・pol_deg、1D は wl_nm・mode・inc_angle・show_swatches・
    angle_ar・repr_order。repr_order を渡すと 1D の指定次数をそれにする（単一角度は画面の次数で色を出すため）。
    戻り値は (kinds, run)。run(kinds, delta, progress_cb) → robust_eval に渡す dict。
    組み直せないとき（周期領域・条件が残っていない）は ValueError（理由）。"""
    from RCWA2D.material_spec import resolve_nk_fn

    from .column_calc import film_material_names
    from .common import build_nk_fn_map, make_nk_fn
    from .records import from_jsonable_array
    p, r = params or {}, result or {}
    if not p or '_error' in p:
        raise ValueError('計算条件が残っていません。')
    wl = from_jsonable_array(r['wl_nm']).astype(float).reshape(-1)
    if mode == '2d':
        if p.get('supercell'):
            raise ValueError('周期領域（並べて切り抜く構造）では使えません。')
        sb = p.get('sidebar') or {}
        lens = p.get('lens')
        sweep = r.get('angle_mode') == '角度掃引'
        ctx = dict(array_layers=copy.deepcopy(p.get('array_layers') or []), step_regions=p.get('step_regions'),
                   step_film=p.get('step_film') or [], lens=None if lens is None else tuple(lens),
                   pitch_x_nm=float(sb['pitch_x_nm']), pitch_y_nm=float(sb['pitch_y_nm']),
                   gamma_deg=float(sb.get('gamma_deg', 90.0)), phi_rad=float(np.radians(sb.get('phi_deg', 0.0))),
                   norder=int(sb['norder']), nk_env_fn=resolve_nk_fn(_spec(sb.get('env_spec', 1.0))),
                   nk_subst_fn=resolve_nk_fn(_spec(sb.get('subst_spec', 'SiO2'))),
                   pol_deg=r.get('pol_deg', 0.0), wl=wl, qkey=component,
                   theta_deg=0.0 if sweep else float(np.atleast_1d(from_jsonable_array(r['theta_deg']))[0]))
        return KINDS_2D, lambda kinds, delta, cb=None: run_2d(ctx, kinds, delta, cb)
    cols = copy.deepcopy(p.get('columns') or [])
    if p.get('custom_subst_nk'):
        nk_subst_fn = make_nk_fn([complex(float(p.get('subst_n_custom') or 3.0),
                                          float(p.get('subst_k_custom') or 0.0))])[0]
    else:
        nk_subst_fn = make_nk_fn([p['substrate']])[0]
    if r['mode'] == 'single':
        theta = float(r['inc_angle'])
    else:
        theta = 0.0 if r.get('show_swatches') else float(from_jsonable_array(r['angle_ar']).reshape(-1)[0])
    ctx = dict(columns=cols, graded_n_slices=p.get('graded_n_slices'), norder=int(p['norder']),
               nk_fn_map=build_nk_fn_map(film_material_names(cols)), n_env=float(p.get('n_env', 1.0)),
               nk_subst_fn=nk_subst_fn, wl=wl, theta_deg=theta, suffix=component,
               repr_order=int(repr_order if repr_order is not None else r.get('repr_order', p.get('repr_order', 0))))
    return KINDS_1D, lambda kinds, delta, cb=None: run_1d(ctx, kinds, delta, cb)


def ctx_from_record(row, component):
    """解析記録の 1 行から（ctx_from_params）。保存したときの nk ファイルがこの PC に無ければ ValueError。"""
    from .records_restore import nk_differences
    _, missing = nk_differences(row.get('nk_snapshot'))
    if missing:
        raise ValueError(f"保存したときの nk ファイルがこの PC にありません: {', '.join(missing)}")
    return ctx_from_params(row['mode'], row.get('params'), row.get('result'), component)


BUSY_TEXT = '計算・収束確認・逆設計の実行中は使えません（メモリ）。'


def panel_spec(mode, id_, build, busy=False, note=None):
    """発色の評価のパネル（color_eval_ui.render_panel）の robust 引数を作る。
    build() → (kinds, run)（ctx_from_params など）。組み直せなければ、その理由を出してボタンを止める。
    busy なら S4 の計算が裏で動いているので止める。note は使えるときに添える注意書き。"""
    kinds, run, disabled = (KINDS_2D if mode == '2d' else KINDS_1D), None, None
    try:
        kinds, run = build()
    except (KeyError, TypeError, ValueError) as e:
        disabled = str(e) if isinstance(e, ValueError) else f'計算条件から組み直せません（{type(e).__name__}: {e}）。'
    if disabled is None and busy:
        disabled = BUSY_TEXT
    return {'kinds': kinds, 'id': id_, 'disabled': disabled, 'note': None if disabled else note, 'run': run}


def saved_for(ce_robust, prefix):
    """session_state['ce_robust'] のうち id が prefix で始まるもの → {残りの部分: 結果}（解析記録に入れる）。"""
    return {k[len(prefix):]: v for k, v in (ce_robust or {}).items() if k.startswith(prefix)}
