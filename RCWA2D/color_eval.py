"""発色の評価指標と判定（反射スペクトル → 数値）。Streamlit に依存しない。

色見本（RCWA2D/color_display_template.html）と同じ道筋で色を求め、そこから指標を並べる:
  R(λ) → 380〜780 nm・5 nm に線形補間（範囲の外は端の値） → XYZ（CIE 1931 2°・D65、R=1 で Y=100）
  → L*a*b*（白色点 95.047 / 100 / 108.883） → L*C*h
指標:
  色の三属性    L*, a*, b*, C*, h, Y（視感反射率）、xy、sRGB（8 bit）と色域外かどうか
  目標色との差  ΔE₀₀（CIEDE2000、kL = kC = kH = 1）
  角度安定性    同じ設計・同じ偏光で、0° の色との ΔE₀₀・Δh（−180〜180°）・ΔL*・ΔC*、その最大値
  色純度        刺激純度（xy 色度図で 白色点→色度点 ÷ 白色点→スペクトル軌跡）、主波長・補色主波長
  スペクトル形状 ピーク波長・ピーク反射率・半値幅 FWHM・サブピーク比
  広い色域      Display P3・Adobe RGB の色域に入るか（sRGB の外でも、その機器なら切り捨てずに見せられるか）
  s と p の差   同じ角度の s 偏光と p 偏光の色の ΔE₀₀（偏光によって色がどれだけ割れるか）
  頑健さ        寸法を ±Δ nm ずらして計算し直した色と、元の色との ΔE₀₀（iridis_app/color_robust.py が計算）

設計 1 つは dict で表す（iridis_app/color_eval_sources.py が計算結果・解析記録から作る）:
  {'name', 'structure', 'materials', 'dims', 'source', 'component',
   'wl': 波長 [nm], 'spectra': {(入射角 [°], 偏光): 反射率}, 'notes': [注意書き],
   'robust': 寸法をずらして計算し直したスペクトル（任意。robust_eval を参照）}
偏光は 'avg'（偏光なし = (s+p)/2）、's'、'p'、または直線偏光で計算したときの名前（'ψ=45°' など）。
"""
import copy

import colour
import numpy as np
import pandas as pd

from . import color_metrics as cm
from .inverse.targets import PRESET_COLORS

POL_ORDER = ('avg', 's', 'p')
POL_LABEL = {'avg': '平均（偏光なし）', 's': 's 偏光', 'p': 'p 偏光'}
EVAL_THETAS = (0.0, 30.0, 60.0)    # 色見本と同じ角度。角度安定性はこの中で見る
GAMUT_TOL = 1e-4                    # 線形 sRGB がこれより外（< −tol か > 1+tol）なら色域外（テンプレートと同じ）
CHROMA_FOR_HUE = 2.0                # C* がこれ未満では色相がほぼ意味を持たない（無彩色）
TARGET_NAMES = ('青', '緑', '黄', '赤')

# sRGB（色見本のテンプレートと同じ 4 桁の行列）
_M_SRGB = np.array([[3.2406, -1.5372, -0.4986], [-0.9689, 1.8758, 0.0415], [0.0557, -0.2040, 1.0570]])

DEFAULT_SETTINGS = {
    'target': '青',
    'targets': {n: {'mode': 'hex', 'hex': PRESET_COLORS[n], 'lab': None} for n in TARGET_NAMES},
    # 青: 目標色 #1f5fd0（h ≈ 290°）を中心に ±30°。sRGB の純粋な青（306°）・450〜470 nm の青（299〜317°）を含み、
    # 490 nm 付近の水色（≈ 197°）は含まない
    # 黄: 目標色 #f0c419（h ≈ 89°）と sRGB の純粋な黄（103°）を含み、560 nm の山の黄緑（≈ 113°）と
    # 590 nm の山の橙（70〜78°）は含まない
    'hue': {'青': [260.0, 320.0], '緑': [None, None], '黄': [80.0, 105.0], '赤': [None, None]},
    'hue_on': True, 'chroma_on': True, 'chroma_min': 40.0, 'de60_on': True, 'de60_max': 5.0,
    # 0° の L* の下限（色ごと）。黄は暗いとオリーブ色に見える（570 nm の細い山だけだと L* ≈ 54）ので高くする
    'light_on': True, 'light': {'青': 30.0, '緑': 30.0, '黄': 60.0, '赤': 30.0}, 'judge_pol': 'avg',
    'robust_on': False, 'robust_max': 3.0,
    'peak_height': 0.02, 'peak_prominence': 0.02, 'peak_distance_nm': 20.0,
}


# ---------------------------------------------------------------- 色

def lab_to_lch(lab):
    lab = np.asarray(lab, float)
    return np.hypot(lab[..., 1], lab[..., 2]), np.degrees(np.arctan2(lab[..., 2], lab[..., 1])) % 360.0


def wrap180(d):
    """角度の差を −180〜180° に折り返す。"""
    return (np.asarray(d, float) + 180.0) % 360.0 - 180.0


def linear_srgb(xyz):
    return (np.asarray(xyz, float) / 100.0) @ _M_SRGB.T


# 広い色域（どちらも白色点は D65 なので、XYZ → 線形 RGB は行列 1 つ）
WIDE_GAMUTS = {'p3': ('Display P3', colour.RGB_COLOURSPACES['Display P3'].matrix_XYZ_to_RGB),
               'adobe': ('Adobe RGB', colour.RGB_COLOURSPACES['Adobe RGB (1998)'].matrix_XYZ_to_RGB)}


def in_gamut(xyz, key):
    """XYZ が色空間 key（'srgb'・'p3'・'adobe'）の色域に入るか（線形 RGB が 0〜1、許容 GAMUT_TOL）。"""
    lin = linear_srgb(xyz) if key == 'srgb' else (np.asarray(xyz, float) / 100.0) @ WIDE_GAMUTS[key][1].T
    return bool(np.all(lin >= -GAMUT_TOL) and np.all(lin <= 1 + GAMUT_TOL))


def srgb8(xyz):
    """XYZ → 8 bit の sRGB（色見本と同じ: 0〜1 に切り捨て、ガンマ、四捨五入）。"""
    c = np.clip(linear_srgb(xyz), 0.0, 1.0)
    g = np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.power(c, 1 / 2.4) - 0.055)
    return np.floor(g * 255 + 0.5).astype(int)   # JavaScript の Math.round と同じ（0.5 は切り上げ）


def hex_of(rgb):
    return '#{:02x}{:02x}{:02x}'.format(*(int(v) for v in rgb))


def lab_to_xyz(lab):
    """L*a*b* → XYZ（xyz_to_lab の逆）。"""
    lab = np.asarray(lab, float)
    fy = (lab[..., 0] + 16.0) / 116.0
    f = np.stack([fy + lab[..., 1] / 500.0, fy, fy - lab[..., 2] / 200.0], axis=-1)
    d = 6.0 / 29.0
    t = np.where(f > d, f ** 3, 3 * d * d * (f - 4.0 / 29.0))
    return t * cm.WHITE_XYZ


def _finite(wl, R):
    wl, R = np.asarray(wl, float), np.asarray(R, float).reshape(-1)
    m = np.isfinite(R)
    return wl[m], R[m]


def color_point(wl, R):
    """1 本のスペクトルの色。有効な点が 2 つ未満なら None。"""
    w, r = _finite(wl, R)
    if w.size < 2:
        return None
    xyz = cm.spectrum_to_xyz(cm.to_cie_grid(w, np.clip(r, 0.0, 1.0)))
    lab = cm.xyz_to_lab(xyz)
    C, h = lab_to_lch(lab)
    s = xyz.sum()
    lin = linear_srgb(xyz)
    excess = float(max(0.0, -lin.min(), lin.max() - 1.0))
    rgb = srgb8(xyz)
    return {'X': xyz[0], 'Y': xyz[1], 'Z': xyz[2],
            'x': xyz[0] / s if s > 0 else np.nan, 'y': xyz[1] / s if s > 0 else np.nan,
            'L': lab[0], 'a': lab[1], 'b': lab[2], 'C': float(C), 'h': float(h),
            'sR': int(rgb[0]), 'sG': int(rgb[1]), 'sB': int(rgb[2]), 'hex': hex_of(rgb),
            'out_of_gamut': excess > GAMUT_TOL, 'gamut_excess': excess,
            'in_p3': in_gamut(xyz, 'p3'), 'in_adobe': in_gamut(xyz, 'adobe')}


def coverage(wl):
    """(指標を出すか, 注意書き)。可視域を 200 nm 以上覆っていなければ出さない。"""
    w = np.asarray(wl, float)
    lo, hi = float(w.min()), float(w.max())
    if min(hi, 780.0) - max(lo, 380.0) < 200.0:
        return False, f'計算した波長（{lo:g}〜{hi:g} nm）が可視域（380〜780 nm）を十分に覆っていないので、色の指標は出しません。'
    if lo > 380.0 + 1e-6 or hi < 780.0 - 1e-6:
        return True, (f'計算した波長は {lo:g}〜{hi:g} nm です。足りない部分は端の反射率で延ばして色を計算しています'
                      '（色見本と同じ）。')
    return True, None


# ---------------------------------------------------------------- 色純度・主波長

def _locus():
    cmfs = colour.MSDS_CMFS['CIE 1931 2 Degree Standard Observer']
    v = np.asarray(cmfs.values, float)
    return np.asarray(cmfs.wavelengths, float), v[:, :2] / v.sum(axis=1)[:, None]


_LOCUS_WL, _LOCUS_XY = _locus()
WHITE_XY = cm.WHITE_XYZ[:2] / cm.WHITE_XYZ.sum()


def _ray_hit(d):
    """白色点から向き d に伸ばした半直線と、スペクトル軌跡＋紫の線（閉じた境界）との最初の交点:
    (t, 区間の番号, 区間内の位置 s)。区間の番号が最後なら紫の線。"""
    A = _LOCUS_XY
    B = np.vstack([A[1:], A[:1]])          # 最後の区間 = 紫の線（780 nm 側の端 → 360 nm 側の端）
    e = B - A
    q = A - WHITE_XY
    det = -d[0] * e[:, 1] + e[:, 0] * d[1]
    with np.errstate(divide='ignore', invalid='ignore'):
        t = (-q[:, 0] * e[:, 1] + e[:, 0] * q[:, 1]) / det
        s = (d[0] * q[:, 1] - d[1] * q[:, 0]) / det
    ok = (np.abs(det) > 1e-15) & (t > 1e-12) & (s >= -1e-12) & (s <= 1 + 1e-12)
    if not ok.any():
        return None
    i = int(np.argmin(np.where(ok, t, np.inf)))
    return float(t[i]), i, float(np.clip(s[i], 0.0, 1.0))


def chromaticity_outline():
    """xy 色度図の枠: スペクトル軌跡（360〜780 nm）と、sRGB・Display P3・Adobe RGB の三角形・白色点。"""
    tri = {name: np.asarray(colour.RGB_COLOURSPACES[cs].primaries, float)
           for name, cs in (('sRGB', 'sRGB'), ('Display P3', 'Display P3'), ('Adobe RGB', 'Adobe RGB (1998)'))}
    return {'locus_wl': _LOCUS_WL, 'locus_xy': _LOCUS_XY, 'gamuts': tri, 'white': WHITE_XY}


def _wl_at(i, s):
    return float(_LOCUS_WL[i] + s * (_LOCUS_WL[i + 1] - _LOCUS_WL[i]))


def purity_dominant(x, y):
    """(刺激純度, 主波長 [nm], 補色主波長 [nm])。色度点が紫の線の側なら主波長は NaN で補色主波長を返す。
    白色点とほぼ同じ色（無彩色）は (0, NaN, NaN)。"""
    d = np.array([x, y], float) - WHITE_XY
    if not np.all(np.isfinite(d)) or np.hypot(*d) < 1e-6:
        return 0.0, np.nan, np.nan
    hit = _ray_hit(d)
    if hit is None:
        return np.nan, np.nan, np.nan
    t, i, s = hit
    purity = 1.0 / t
    if i < len(_LOCUS_WL) - 1:
        return purity, _wl_at(i, s), np.nan
    back = _ray_hit(-d)                      # 紫の線の側: 反対向きにスペクトル軌跡と交わる波長が補色主波長
    comp = _wl_at(back[1], back[2]) if back is not None and back[1] < len(_LOCUS_WL) - 1 else np.nan
    return purity, np.nan, comp


# ---------------------------------------------------------------- スペクトルの形

def spectral_shape(wl, R, height=0.02, prominence=0.02, distance_nm=20.0):
    """380〜780 nm の範囲で、計算した波長の点のまま（補間せず）ピークを探す。
    FWHM はメインピーク（最大反射率）の半分の高さでの幅（隣の点の間は線形補間）。半分まで下がる前に
    範囲の端に届いたら NaN（fwhm_edge=True）。サブピーク比 = 2 番目に高いピーク ÷ メインピーク。"""
    from scipy.signal import find_peaks
    w, r = _finite(wl, R)
    m = (w >= 380.0 - 1e-9) & (w <= 780.0 + 1e-9)
    w, r = w[m], r[m]
    out = {'peak_wl_nm': np.nan, 'peak_R': np.nan, 'fwhm_nm': np.nan, 'fwhm_edge': False, 'subpeak_ratio': np.nan,
           'n_peaks': 0, 'peak_at_edge': False, 'wl_step_nm': np.nan}
    if w.size < 3:
        return out
    step = float(np.median(np.diff(w)))
    i = int(np.argmax(r))
    pk = float(r[i])
    out.update(peak_wl_nm=float(w[i]), peak_R=pk, wl_step_nm=step, peak_at_edge=i in (0, w.size - 1))
    half = pk / 2.0
    j = i
    while j > 0 and r[j - 1] >= half:
        j -= 1
    left = np.nan if j == 0 else w[j - 1] + (half - r[j - 1]) * (w[j] - w[j - 1]) / (r[j] - r[j - 1])
    k = i
    while k < w.size - 1 and r[k + 1] >= half:
        k += 1
    right = np.nan if k == w.size - 1 else w[k] + (r[k] - half) * (w[k + 1] - w[k]) / (r[k] - r[k + 1])
    out['fwhm_nm'] = float(right - left)
    out['fwhm_edge'] = bool(np.isnan(left) or np.isnan(right))
    # 端も山として見つけられるよう両側に 0 を足す
    idx, _ = find_peaks(np.concatenate([[0.0], r, [0.0]]), height=height, prominence=prominence,
                        distance=max(1, int(round(distance_nm / step))))
    idx = idx - 1
    out['n_peaks'] = int(idx.size)
    others = [float(r[n]) for n in idx if n != i]
    out['subpeak_ratio'] = (max(others) / pk if others else 0.0) if pk > 0 else np.nan
    return out


# ---------------------------------------------------------------- 設計 1 つの評価

def target_lab(settings, name=None):
    """目標色の L*a*b*（未設定なら None）。"""
    t = settings['targets'].get(name or settings['target'])
    if not t:
        return None
    if t.get('mode') == 'lab' and t.get('lab') is not None:
        return np.asarray(t['lab'], float)
    return cm.hex_to_lab(t['hex']) if t.get('hex') else None


def _pol_key(p):
    return (POL_ORDER.index(p) if p in POL_ORDER else len(POL_ORDER), str(p))


def evaluate(design, settings):
    """設計 → 1 行 1 条件（角度 × 偏光）の指標の一覧（list of dict）。"""
    wl = np.asarray(design['wl'], float)
    tlab = target_lab(settings)
    rows = []
    for (th, pol), R in design['spectra'].items():
        c = color_point(wl, R)
        if c is None:
            continue
        lab = np.array([c['L'], c['a'], c['b']])
        pur, dom, comp = purity_dominant(c['x'], c['y'])
        c.update(theta_deg=float(th), pol=pol, excitation_purity=pur, dominant_wl_nm=dom, complementary_wl_nm=comp,
                 dE00_target=float(cm.delta_e2000(lab, tlab)) if tlab is not None else np.nan,
                 **spectral_shape(wl, R, settings['peak_height'], settings['peak_prominence'],
                                  settings['peak_distance_nm']))
        rows.append(c)
    rows.sort(key=lambda r: (_pol_key(r['pol']), r['theta_deg']))
    for pol in dict.fromkeys(r['pol'] for r in rows):
        same = [r for r in rows if r['pol'] == pol]
        base = next((r for r in same if abs(r['theta_deg']) < 0.5), None)
        for r in same:
            if base is None:
                r.update(dE00_from_0=np.nan, dh_from_0=np.nan, dL_from_0=np.nan, dC_from_0=np.nan)
                continue
            r.update(dE00_from_0=float(cm.delta_e2000([base['L'], base['a'], base['b']], [r['L'], r['a'], r['b']])),
                     dh_from_0=float(wrap180(r['h'] - base['h'])), dL_from_0=r['L'] - base['L'],
                     dC_from_0=r['C'] - base['C'])
        mx = np.nan if base is None or len(same) < 2 else max(r['dE00_from_0'] for r in same)
        for r in same:
            r['max_dE00'] = mx
    # s と p の色の差（同じ角度の行すべてに同じ値）
    for th in dict.fromkeys(r['theta_deg'] for r in rows):
        rs, rp = _row(rows, 's', th), _row(rows, 'p', th)
        v = float(cm.delta_e2000(_lab(rs), _lab(rp))) if rs is not None and rp is not None else np.nan
        for r in rows:
            if abs(r['theta_deg'] - th) < 0.5:
                r['dE00_s_p'] = v
    return rows


def _lab(r):
    return [r['L'], r['a'], r['b']]


def robust_eval(design, rows, settings):
    """寸法をずらして計算し直したスペクトル design['robust'] → 元の色（同じ角度・判定に使う偏光）との差。
    design['robust'] = {'delta_nm', 'theta_deg', 'cases': [{'kind', 'label', 'delta_nm', 'spectra': {偏光: R}}],
                        'skipped': [計算しなかった理由]}。偏光なしの判定には s と p の平均を使う。"""
    rb = design.get('robust')
    if not rb:
        return None
    pol = judge_pol(rows, settings['judge_pol'])
    base = _row(rows, pol, rb['theta_deg'])
    cases = []
    for c in rb['cases']:
        sp = c['spectra']
        if pol == 'avg' and 's' in sp and 'p' in sp:
            R = 0.5 * (np.asarray(sp['s'], float) + np.asarray(sp['p'], float))
        elif pol in sp:
            R = sp[pol]
        else:
            continue
        col = color_point(design['wl'], R)
        if col is None:
            continue
        ok = base is not None
        cases.append({'kind': c['kind'], 'label': c['label'], 'delta_nm': c['delta_nm'], 'hex': col['hex'],
                      'L': col['L'], 'C': col['C'], 'h': col['h'],
                      'dE00': float(cm.delta_e2000(_lab(base), _lab(col))) if ok else np.nan,
                      'dh': float(wrap180(col['h'] - base['h'])) if ok else np.nan,
                      'dL': col['L'] - base['L'] if ok else np.nan, 'dC': col['C'] - base['C'] if ok else np.nan})
    des = [c['dE00'] for c in cases if np.isfinite(c['dE00'])]
    return {'pol': pol, 'theta_deg': rb['theta_deg'], 'delta_nm': rb['delta_nm'], 'cases': cases,
            'skipped': list(rb.get('skipped') or []), 'max_dE00': max(des) if des else np.nan,
            'saved': bool(rb.get('saved'))}


def _row(rows, pol, theta):
    return next((r for r in rows if r['pol'] == pol and abs(r['theta_deg'] - theta) < 0.5), None)


def judge_pol(rows, wanted):
    """判定に使う偏光（直線偏光で計算した設計なら、その偏光）。"""
    pols = list(dict.fromkeys(r['pol'] for r in rows))
    if wanted in pols:
        return wanted
    return 'avg' if 'avg' in pols else (pols[0] if pols else wanted)


def hue_in_range(h, lo, hi):
    """lo > hi なら 0° をまたぐ範囲（350〜20° など）。"""
    return bool(lo <= h <= hi if lo <= hi else (h >= lo or h <= hi))


def light_min(settings, name=None):
    """狙う色（name、省略すれば settings['target']）の 0° の L* の下限。"""
    name = name or settings['target']
    return float((settings.get('light') or {}).get(name, DEFAULT_SETTINGS['light'].get(name, 30.0)))


def fill_settings(settings):
    """古い設定（色が増える前のもの）に、足りない色・キーを既定値で補う（その場で書き換えて返す）。"""
    for k, v in DEFAULT_SETTINGS.items():
        if k not in settings:
            settings[k] = copy.deepcopy(v)
        elif isinstance(v, dict) and isinstance(settings[k], dict):
            for n, dv in v.items():
                settings[k].setdefault(n, copy.deepcopy(dv))
    return settings


def judge(rows, settings, robust=None):
    """しきい値による判定。{'verdict', 'pol', 'checks': [(条件, True/False/None, 説明)], 'reasons'}。
    robust は robust_eval の結果（寸法のばらつきの条件に使う）。
    verdict は 不合格（どれかを満たさない）／判定できない（満たさないものは無いが、確かめられない条件がある）／
    合格／条件なし。"""
    pol = judge_pol(rows, settings['judge_pol'])
    r0, r60 = _row(rows, pol, 0.0), _row(rows, pol, 60.0)
    checks = []
    if settings['hue_on']:
        lo, hi = settings['hue'].get(settings['target'], [None, None])
        name = f"0° の色相 h（{settings['target']}）"
        if r0 is None:
            checks.append((name, None, '0° を計算していない'))
        elif lo is None or hi is None:
            checks.append((name, None, f"{settings['target']}の色相の範囲が未入力"))
        else:
            ok = hue_in_range(r0['h'], lo, hi)
            note = '（C* が小さく、色相はほぼ無意味）' if r0['C'] < CHROMA_FOR_HUE else ''
            checks.append((name, ok, f"h = {r0['h']:.1f}°（{lo:g}〜{hi:g}°）{note}"))
    for on, key, name, th in (('chroma_on', 'C', '0° の彩度 C*', settings['chroma_min']),
                              ('light_on', 'L', '0° の明度 L*', light_min(settings))):
        if not settings[on]:
            continue
        if r0 is None:
            checks.append((name, None, '0° を計算していない'))
        else:
            v = r0[key]
            checks.append((name, bool(v >= th), f"{key}* = {v:.1f}（{th:g} 以上）"))
    if settings['de60_on']:
        name = 'ΔE₀₀(0°→60°)'
        if r0 is None or r60 is None:
            checks.append((name, None, '0° と 60° の両方を計算していない（角度掃引で計算すると出る）'))
        else:
            v, th = r60['dE00_from_0'], settings['de60_max']
            checks.append((name, bool(v <= th), f"ΔE₀₀ = {v:.2f}（{th:g} 以下）"))
    if settings.get('robust_on'):
        name = '寸法のばらつき ΔE₀₀'
        if robust is None or not np.isfinite(robust['max_dE00']):
            checks.append((name, None, '寸法をずらした計算をしていない（計算画面の「寸法のばらつき」で計算する）'))
        else:
            v, th = robust['max_dE00'], settings['robust_max']
            checks.append((name, bool(v <= th), f"±{robust['delta_nm']:g} nm で最大 ΔE₀₀ = {v:.2f}（{th:g} 以下）"))
    # 並びを依頼書の順（色相・彩度・角度・明度）にそろえ、寸法のばらつきを最後に
    order = {'0° の色相': 0, '0° の彩度': 1, 'ΔE₀₀(0°': 2, '0° の明度': 3, '寸法の': 4}
    checks.sort(key=lambda c: next((v for k, v in order.items() if c[0].startswith(k)), 9))
    if not checks:
        verdict = '条件なし'
    elif any(c[1] is False for c in checks):
        verdict = '不合格'
    elif any(c[1] is None for c in checks):
        verdict = '判定できない'
    else:
        verdict = '合格'
    reasons = [f"{c[0]}: {c[2]}" for c in checks if c[1] is not True]
    return {'verdict': verdict, 'pol': pol, 'checks': checks, 'reasons': reasons}


def evaluate_design(design, settings):
    """{'rows', 'judge', 'coverage_ok', 'notes'}。可視域を覆っていなければ rows は空。"""
    ok, note = coverage(design['wl'])
    notes = list(design.get('notes') or []) + ([note] if note else [])
    if not ok:
        return {'rows': [], 'judge': None, 'robust': None, 'coverage_ok': False, 'notes': notes}
    step = float(np.median(np.diff(np.asarray(design['wl'], float)))) if len(design['wl']) > 1 else np.nan
    if step > 10.0 + 1e-9:
        notes.append(f'波長の刻みが {step:g} nm と粗いので、色（特に鮮やかな色）とピークの幅は目安です。'
                     '5 nm 程度の刻みで計算すると正確になります。')
    rows = evaluate(design, settings)
    rob = robust_eval(design, rows, settings)
    return {'rows': rows, 'judge': judge(rows, settings, rob), 'robust': rob, 'coverage_ok': True, 'notes': notes}


# ---------------------------------------------------------------- 表・CSV

LONG_COLUMNS = ['design', 'structure', 'materials', 'dims', 'source', 'component', 'wl_step_nm', 'theta_deg', 'pol',
                'X', 'Y', 'Z', 'x', 'y', 'L', 'a', 'b', 'C', 'h', 'sR', 'sG', 'sB', 'hex', 'out_of_gamut',
                'gamut_excess', 'in_p3', 'in_adobe', 'target_name', 'dE00_target', 'dE00_from_0', 'dh_from_0',
                'dL_from_0', 'dC_from_0', 'max_dE00', 'dE00_s_p', 'excitation_purity', 'dominant_wl_nm',
                'complementary_wl_nm', 'peak_wl_nm', 'peak_R', 'fwhm_nm', 'subpeak_ratio', 'n_peaks',
                'robust_delta_nm', 'robust_dE00_max', 'verdict', 'judged_pol', 'reasons']
# 寸法のばらつきの CSV（1 行 = 1 設計 × 1 つのずらし方）
ROBUST_COLUMNS = ['design', 'source', 'theta_deg', 'pol', 'case', 'kind', 'delta_nm', 'hex', 'L', 'C', 'h',
                  'dE00', 'dh', 'dL', 'dC']


def long_table(items, settings):
    """[(design, evaluate_design の結果)] → CSV 用の縦長の表（1 行 = 1 設計 × 1 角度 × 1 偏光）。"""
    recs = []
    for d, ev in items:
        j = ev['judge'] or {'verdict': '', 'pol': '', 'reasons': []}
        rob = ev.get('robust')
        for r in ev['rows']:
            recs.append({**{k: d.get(k, '') for k in ('structure', 'materials', 'dims', 'source', 'component')},
                         'design': d['name'], **r, 'target_name': settings['target'], 'verdict': j['verdict'],
                         'judged_pol': j['pol'], 'reasons': ' / '.join(j['reasons']),
                         'robust_delta_nm': rob['delta_nm'] if rob else np.nan,
                         'robust_dE00_max': rob['max_dE00'] if rob else np.nan})
    return pd.DataFrame(recs, columns=LONG_COLUMNS)


def robust_table(items):
    """[(design, evaluate_design の結果)] → 寸法のばらつきの表（計算した設計だけ）。"""
    recs = [{'design': d['name'], 'source': d.get('source', ''), 'theta_deg': ev['robust']['theta_deg'],
             'pol': ev['robust']['pol'], 'case': c['label'], **{k: c[k] for k in ROBUST_COLUMNS[5:]}}
            for d, ev in items if ev.get('robust') for c in ev['robust']['cases']]
    return pd.DataFrame(recs, columns=ROBUST_COLUMNS)


def summary_row(design, ev, settings):
    """比較の表の 1 行（判定に使う偏光の値）。"""
    j = ev['judge'] or {'verdict': '—', 'pol': settings['judge_pol'], 'reasons': []}
    rows = ev['rows']
    r0, r30, r60 = (_row(rows, j['pol'], t) for t in EVAL_THETAS)

    def g(r, k):
        return r[k] if r is not None else np.nan
    return {'設計': design['name'], '出どころ': design.get('source', ''), '成分': design.get('component', ''),
            '偏光': POL_LABEL.get(j['pol'], j['pol']), '色 0°': g(r0, 'hex') if r0 else '',
            'L* 0°': g(r0, 'L'), 'C* 0°': g(r0, 'C'), 'h 0°': g(r0, 'h'), 'Y 0°': g(r0, 'Y'),
            f"ΔE₀₀ 目標（{settings['target']}）": g(r0, 'dE00_target'),
            'ΔE₀₀ 0→30°': g(r30, 'dE00_from_0'), 'ΔE₀₀ 0→60°': g(r60, 'dE00_from_0'), 'max ΔE₀₀': g(r0, 'max_dE00'),
            'Δh 0→60°': g(r60, 'dh_from_0'), 'ΔL* 0→60°': g(r60, 'dL_from_0'), 'ΔC* 0→60°': g(r60, 'dC_from_0'),
            'ΔE₀₀ s↔p 60°': g(r60, 'dE00_s_p'),
            'ばらつき ΔE₀₀ max': ev['robust']['max_dE00'] if ev.get('robust') else np.nan,
            '刺激純度': g(r0, 'excitation_purity'), '主波長': g(r0, 'dominant_wl_nm'),
            '補色主波長': g(r0, 'complementary_wl_nm'), 'ピーク [nm]': g(r0, 'peak_wl_nm'), 'ピーク R': g(r0, 'peak_R'),
            'FWHM [nm]': g(r0, 'fwhm_nm'), 'サブピーク比': g(r0, 'subpeak_ratio'),
            '色域外': bool(r0['out_of_gamut']) if r0 else False,
            'P3 内': bool(r0['in_p3']) if r0 else False, 'Adobe RGB 内': bool(r0['in_adobe']) if r0 else False, '判定': j['verdict'], '理由': ' / '.join(j['reasons'])}
