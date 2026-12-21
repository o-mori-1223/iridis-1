"""2D の「🔬 共鳴の解析」タブ: 粒子の配列・フォトニック結晶（球を最密に積んだもの）の反射のピークが、粒子のどの共鳴
（電気・磁気の双極子と四重極）から来ているか、Bragg 反射（フォトニック結晶）・回折の境目が効いているか、吸収はどこか、
寸法をどう変えれば色が動くかを見る。

対象は「🧱 構造」で作った今の構造のうち、粒子（円柱・球・半球・フォトニック結晶）の層が 1 つだけのもの（平坦膜は一緒に
あってよい。基板段差・レンズ状の凹凸・周期領域は対象外）。計算は RCWA2D/analysis/（Streamlit 非依存）。
  スペクトルと多重極: 孤立した同じ体積の球の Mie・回折の境目・Bragg の式はすぐに出す。配列中の多重極（フォトニック結晶は
                    球ごと）・吸収の内訳はボタンで計算
  角度: 入射角 × 波長の R0 の地図に、Bragg–Snell の線・回折の境目・孤立した球の共鳴を重ねる（角度で動くか）
  層の数（フォトニック結晶）: 球の層を増やしたときの R0（1 層から出るのは粒子の共鳴、育って鋭くなるのは Bragg 反射）
  場の断面: 選んだ波長の |E|・|H| の縦（a1 方向・a2 方向）と横の断面、電場の向き
  寸法の地図: 直径・周期・高さ（フォトニック結晶は直径・球の屈折率・すき間の屈折率）を振った R0 の地図に線を重ねる
  収束の確認: NumBasis（と球の分割数・フォトニック結晶の Δz）を上げてもう一度解き、値が動かないかを見る
計算は 1 つずつ裏のスレッドで動かし（session_state['res_job']）、止められる。本計算・収束確認・逆設計とは同時に
動かさない（メモリ）。結果は構造ごと（fingerprint）に控え、構造が変わったら古いことを示す。
"""
import copy
import json
import threading
import time

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from RCWA2D import color_metrics as cm
from RCWA2D import s4_parallel
from RCWA2D.analysis import fields, lattice, mie, sweep
from RCWA2D.analysis.mie import MULTIPOLE_KEYS, peaks
from RCWA2D.material_spec import custom_material_name, resolve_nk_fn
from RCWA2D.structure_builder import ENV_MATERIAL, SUBST_MATERIAL

from .array2d_model import (PARTICLE_TYPES, build_layers, expand_layer_spec, lattice_vectors_nm, medium_of,
                            nearest_neighbor_dist_nm, particle_height_nm)
from .log import get_logger

TAB_RESONANCE = '🔬 共鳴の解析'
JOB_KEY = 'res_job'
RESULTS_KEY = 'res_results'
_log = get_logger('iridis.resonance')
_KIND_LABEL = {'disk': '円柱', 'sphere': '球', 'hemisphere': '半球', 'opal': 'フォトニック結晶'}
_MP_LABEL = {'ED': '電気双極子', 'MD': '磁気双極子', 'EQ': '電気四重極', 'MQ': '磁気四重極'}
_MP_COLOR = {'ED': '#1f63b8', 'MD': '#d63a12', 'EQ': '#2a9d5c', 'MQ': '#8e44ad'}
_BRAGG_COLOR = '#0a8f5a'
_HEAT = [[0.0, '#ffffff'], [0.5, '#e85c2e'], [1.0, '#461406']]
_POLL = 0.6
_PLOT = dict(plot_bgcolor='white', margin=dict(l=60, r=20, t=50, b=50))


# ---------------------------------------------------------------- 対象の粒子
def find_particle(array_layers, lens=None, step_regions=None, sc=None):
    """解析できる粒子 → ({'index': array_layers の番号, 'sub': 層の仕様}, None)。できなければ (None, 理由)。"""
    if lens is not None:
        return None, 'レンズ状の凹凸がある構造は扱えません。'
    if step_regions:
        return None, '基板段差がある構造は扱えません。'
    if sc:
        return None, '周期領域（円柱の並べ方）を使う構造は扱えません。'
    parts = [(i, lyr, sub) for i, lyr in enumerate(array_layers) for sub in expand_layer_spec(lyr)
             if sub['type'] in PARTICLE_TYPES]
    if not parts:
        return None, '粒子（円柱・球・半球・フォトニック結晶）の層がありません。'
    if len(parts) > 1:
        return None, f'粒子の層が {len(parts)} つあります（ペアの繰り返しを含む）。粒子の層が 1 つの構造だけ解析できます。'
    i, lyr, sub = parts[0]
    if lyr['type'] == 'pair':
        return None, 'ペアの繰り返しの中の粒子は扱えません。'
    if sub['type'] not in _KIND_LABEL:
        return None, '横倒しのシリンダーは扱えません（球・円柱・半球・フォトニック結晶だけ）。'
    return {'index': i, 'sub': sub}, None


def _eq_diameter(sub):
    if sub['type'] == 'opal':
        return 2.0 * float(sub['radius_nm'])
    return mie.equivalent_sphere_diameter(sub['type'], sub['radius_nm'], sub.get('thickness_nm'))


def _fingerprint(ctx):
    return json.dumps([ctx['array_layers'], ctx['a1'].tolist(), ctx['a2'].tolist(), ctx['env_label'],
                       ctx['subst_label']], sort_keys=True, default=str)


def _nk_of(name, nk_fn_map, env_fn, sub_fn):
    """材料名 → n,k の関数（「環境と同じ」「基板と同じ」は環境・基板の関数）。"""
    if name == ENV_MATERIAL:
        return env_fn
    if name == SUBST_MATERIAL:
        return sub_fn
    return nk_fn_map.get(name) or resolve_nk_fn(name)


def _bg_fn(sub, a_nm, nk_fn_map, env_fn, sub_fn):
    """孤立した球の周りの媒質: 粒子の上端まで埋める媒質があればその材料、無ければ環境。"""
    sub = dict(sub, a_nm=a_nm) if sub['type'] == 'opal' else sub
    med = medium_of(sub)
    if med is None or med[1] < particle_height_nm(sub) - 1e-6:
        return env_fn
    return _nk_of(med[0], nk_fn_map, env_fn, sub_fn)


def _context(p, a1, a2, array_layers, target):
    """解析に使う条件をまとめる（材料の n,k 関数・環境と基板・格子・粒子）。"""
    layers, nk_fn_map = build_layers(array_layers, lattice=(a1, a2))
    sub = target['sub']
    mats = {d['material'] for L in layers for d in L.get('disks', []) if d['radius_nm'] > 0}
    if len(mats) != 1:
        raise ValueError('粒子の材料を 1 つに決められません。')
    material = mats.pop()
    a1, a2 = np.asarray(a1, float), np.asarray(a2, float)
    opal = sub['type'] == 'opal'
    ctx = dict(p=p, a1=a1, a2=a2, array_layers=array_layers, target=target, sub=sub, layers=layers,
               nk_fn_map=nk_fn_map, material=material, env_fn=p['nk_env_fn'], sub_fn=p['nk_subst_fn'],
               env_label=str(p.get('env_spec', '')), subst_label=str(p.get('subst_label', '')),
               pols=[0.0, 90.0] if p['pol_deg'] is None else [float(p['pol_deg'])], opal=opal,
               bg_fn=_bg_fn(sub, float(np.linalg.norm(a1)), nk_fn_map, p['nk_env_fn'], p['nk_subst_fn']),
               sphere_fn=_nk_of(material, nk_fn_map, p['nk_env_fn'], p['nk_subst_fn']))
    ctx['key'] = _fingerprint(ctx)
    return ctx


def _n_env(ctx, wl=550.0):
    return float(np.real(complex(ctx['env_fn'](wl))))


def _spec(ctx, layers, norder, theta_deg, pols=None, a1=None, a2=None):
    a1 = ctx['a1'] if a1 is None else np.asarray(a1, float)
    a2 = ctx['a2'] if a2 is None else np.asarray(a2, float)
    return {'a1_um': tuple(a1 / 1000.0), 'a2_um': tuple(a2 / 1000.0), 'norder': int(norder), 'layers': layers,
            'theta_deg': float(theta_deg), 'phi_deg': float(ctx['p']['phi_deg']), 'pols': list(pols or ctx['pols']),
            'material': ctx['material'], 'exact': True}


# ---------------------------------------------------------------- 式で出す線（S4 なし）
def isolated_curves(ctx, wls):
    """同じ体積の孤立した球の多重極ごとの散乱断面積 [nm²]（周りは粒子を埋める媒質か環境）。"""
    wls = np.asarray(wls, float)
    n_sph = np.array([complex(ctx['sphere_fn'](w)) for w in wls])
    n_bg = np.array([float(np.real(complex(ctx['bg_fn'](w)))) for w in wls])
    return mie.multipole_cross_sections(n_sph, _eq_diameter(ctx['sub']), wls, n_bg)


def bragg(ctx, theta_deg, a1=None, radius=None):
    """フォトニック結晶の (111) の Bragg 反射の波長（フォトニック結晶でなければ None）。"""
    if not ctx['opal']:
        return None
    a = float(np.linalg.norm(ctx['a1'] if a1 is None else a1))
    r = float(ctx['sub']['radius_nm'] if radius is None else radius)
    return lattice.bragg_opal(a, r, ctx['sphere_fn'], ctx['bg_fn'], _n_env(ctx), theta_deg)


def anomalies(ctx, theta_deg, wl_range, a1=None, a2=None):
    """空気（環境）側・基板側の回折の境目 → [{'side', 'wl', 'orders'}]。"""
    a1 = ctx['a1'] if a1 is None else a1
    a2 = ctx['a2'] if a2 is None else a2
    out = []
    for side, n_side in (('env', _n_env(ctx)), ('sub', lambda w: complex(ctx['sub_fn'](w)))):
        for ra in lattice.rayleigh_anomalies(a1, a2, _n_env(ctx), n_side, theta_deg, ctx['p']['phi_deg'], wl_range):
            out.append(dict(ra, side=side))
    return out


def anomaly_caption(p, a1, a2, theta_deg, array_layers=None):
    """計算結果のタブに出す、回折の境目（とフォトニック結晶なら Bragg 反射）の一行（S4 計算なし）。"""
    n_env = float(np.real(complex(p['nk_env_fn'](550.0))))
    parts = []
    for name, n_side in (('空気（環境）側', n_env), ('基板側', lambda w: complex(p['nk_subst_fn'](w)))):
        ra = lattice.rayleigh_anomalies(a1, a2, n_env, n_side, theta_deg, p['phi_deg'],
                                        (p['wl_min_nm'], p['wl_max_nm']), max_order=1)
        parts.append(f"{name} {ra[0]['wl']:.0f} nm" if ra else f'{name} なし')
    text = (f"回折の境目（θ = {theta_deg:g}°、これより短い波長で 1 次の回折光が出る）: " + '・'.join(parts))
    target = find_particle(array_layers)[0] if array_layers else None
    if target is not None and target['sub']['type'] == 'opal':
        try:
            ctx = _context(p, a1, a2, array_layers, target)
            b = bragg(ctx, theta_deg)
            text += f"。フォトニック結晶の Bragg 反射（式）: {b:.0f} nm" if b else ''
        except ValueError:
            pass
    return text + '　→ 詳しくは「🔬 共鳴の解析」'


def _add_lines(fig, ra, bragg_wl=None, row=None, col=None):
    kw = dict(row=row, col=col) if row else {}
    for r in ra:
        dash, color = ('dash', '#666') if r['side'] == 'env' else ('dot', '#999')
        fig.add_vline(x=r['wl'], line=dict(color=color, width=1, dash=dash), **kw)
    if bragg_wl:
        fig.add_vline(x=bragg_wl, line=dict(color=_BRAGG_COLOR, width=2, dash='dashdot'),
                      annotation_text='Bragg', annotation_position='top', **kw)
    return fig


# ---------------------------------------------------------------- 裏の計算
def _job():
    return st.session_state.get(JOB_KEY)


def job_running():
    j = _job()
    return j is not None and j['thread'] is not None and j['thread'].is_alive()


def _start(kind, label, fn, meta):
    stop = threading.Event()
    job = {'kind': kind, 'label': label, 'thread': None, 'stop': stop, 'done': 0.0, 'total': 1.0, 'result': None,
           'error': None, 't0': time.time(), 'meta': meta, 'collected': False}

    def run():
        try:
            _log.info('共鳴の解析: %s 開始', label)
            job['result'] = fn(stop, lambda d, t: job.update(done=float(d), total=float(t)))
            _log.info('共鳴の解析: %s 終了 %.0f 秒', label, time.time() - job['t0'])
        except Exception as e:   # スレッドの例外は伝わらないので控えて画面に出す
            _log.exception('共鳴の解析: %s エラー', label)
            job['error'] = str(e)

    th = threading.Thread(target=run, daemon=True)
    job['thread'] = th
    st.session_state[JOB_KEY] = job
    th.start()


def _collect():
    """終わった計算の結果を、種類ごとの控え（res_results）に移す。"""
    j = _job()
    if j is None or j['collected'] or job_running():
        return
    j['collected'] = True
    if j['result'] is not None:
        st.session_state.setdefault(RESULTS_KEY, {})[j['kind']] = {**j['meta'], **j['result'],
                                                                   'stopped': j['stop'].is_set(),
                                                                   'seconds': time.time() - j['t0']}


def _render_job_status(kind):
    j = _job()
    if j is None or j['kind'] != kind:
        return
    if j['error']:
        st.error(f"計算中にエラーが起きました: {j['error']}")
    if job_running():
        c1, c2 = st.columns([4, 1])
        frac = j['done'] / j['total'] if j['total'] else 0.0
        el = time.time() - j['t0']
        eta = f"・残り約 {el / frac * (1 - frac):.0f} 秒" if frac > 0.02 else ''
        c1.progress(min(frac, 1.0), text=f"{j['label']}: {frac * 100:.0f}%（経過 {el:.0f} 秒{eta}）")
        if c2.button('⏹ 停止', key=f'res_stop_{kind}', width='stretch'):
            j['stop'].set()
        time.sleep(_POLL)
        st.rerun()


def _result(kind, ctx):
    r = (st.session_state.get(RESULTS_KEY) or {}).get(kind)
    if r is not None and r.get('key') != ctx['key']:
        st.warning('この結果は、今とは違う構造・格子・媒質で計算したものです。計算し直してください。')
    return r


def _busy_note(busy_other):
    if busy_other:
        st.info('本計算・収束確認・逆設計の実行中は計算できません（メモリ）。')


def _odd(n):
    n = int(n)
    return n + 1 - n % 2


def _fits(layers, norder):
    if s4_parallel.fits_in_memory(len(layers) + 2, norder):
        return True
    st.error(f'NumBasis {norder}・S4 の層 {len(layers) + 2} では空きメモリに収まりません。NumBasis を減らしてください。')
    return False


def _go_button(label, key, busy_other):
    return st.button(label, type='primary', disabled=busy_other or job_running(), key=key)


# ---------------------------------------------------------------- スペクトルと多重極
def _spectrum_settings(ctx, prefix):
    p = ctx['p']
    c1, c2, c3, c4 = st.columns(4)
    lo = c1.number_input('波長 min [nm]', 200.0, 2000.0, float(p['wl_min_nm']), 10.0, key=f'{prefix}_wlmin')
    hi = c2.number_input('波長 max [nm]', 200.0, 2000.0, float(p['wl_max_nm']), 10.0, key=f'{prefix}_wlmax')
    step = c3.selectbox('波長の刻み [nm]', [5.0, 10.0, 20.0], index=1, key=f'{prefix}_wlstep')
    theta = c4.number_input('入射角 θ [deg]', 0.0, 89.0, float(p['theta_deg']), 1.0, key=f'{prefix}_theta',
                            help='サイドバーの入射角（角度掃引なら最初の角度）。φ・偏光はサイドバーの設定。')
    wls = np.arange(min(lo, hi), max(lo, hi) + 0.5 * step, step)
    return wls, float(theta)


def _peak_table(wls, arr, iso_wl, iso, bragg_wl=None, r0=None):
    rows = []
    for k in MULTIPOLE_KEYS:
        ip = peaks(iso_wl, iso[k])
        ap = peaks(wls, arr[k]) if arr is not None else []
        rows.append({'': _MP_LABEL[k], '孤立した球 [nm]': ', '.join(f'{v:.0f}' for v in ip) or '—',
                     '配列中 [nm]': ', '.join(f'{v:.0f}' for v in ap) or ('—' if arr is not None else '（未計算）'),
                     'ずれ [nm]': (f'{ap[-1] - ip[-1]:+.0f}' if ip and ap else '—')})
    if bragg_wl:
        rp = peaks(wls, r0) if r0 is not None else []
        near = min(rp, key=lambda v: abs(v - bragg_wl)) if rp else None
        rows.append({'': 'Bragg 反射（R0 の山）', '孤立した球 [nm]': f'式 {bragg_wl:.0f}',
                     '配列中 [nm]': f'{near:.0f}' if near else ('—' if r0 is not None else '（未計算）'),
                     'ずれ [nm]': f'{near - bragg_wl:+.0f}' if near else '—'})
    return rows


def spectrum_figures(wls, res, iso_wl, iso, ra, show_q=True, calc_r0=None, bragg_wl=None, mp=None, mp_label=''):
    """スペクトルの図（反射・透過・吸収と、多重極）。res は配列の計算結果（None なら孤立した球だけ）。
    mp は表示する配列中の多重極 {ED, MD, …}（None なら res の値＝全粒子の平均）。"""
    figs = []
    if res is not None or calc_r0 is not None:
        f1 = go.Figure()
        if res is not None:
            for key, name, color, dash in (('R0', '鏡面反射 R0', '#141210', None),
                                           ('R_total', '反射の合計（回折を含む）', '#9c958f', None),
                                           ('T_total', '透過の合計', '#1f63b8', 'dash'),
                                           ('A_particle', '吸収（粒子の層）', '#d63a12', 'dot'),
                                           ('A_other', '吸収（ほかの層）', '#e8a33d', 'dot')):
                y = np.asarray(res[key], float)
                if key == 'A_other' and np.nanmax(np.abs(y)) < 1e-4:
                    continue
                f1.add_trace(go.Scatter(x=wls, y=y, name=name, line=dict(color=color, width=2, dash=dash)))
        elif calc_r0 is not None:
            f1.add_trace(go.Scatter(x=calc_r0[0], y=calc_r0[1], name='鏡面反射 R0（📈 計算結果）',
                                    line=dict(color='#141210', width=2)))
        f1.update_layout(title='反射・透過・吸収', xaxis_title='波長 [nm]', yaxis_title='R・T・A',
                         yaxis_range=[0, 1.02], height=360, legend=dict(orientation='h', y=-0.25), **_PLOT)
        figs.append(_add_lines(f1, ra, bragg_wl))
    f2 = go.Figure()
    keys = MULTIPOLE_KEYS if show_q else ('ED', 'MD')
    iso_max = max(float(np.nanmax(iso[k])) for k in keys) or 1.0
    for k in keys:
        f2.add_trace(go.Scatter(x=iso_wl, y=np.asarray(iso[k]) / iso_max, name=f'{_MP_LABEL[k]}（孤立）',
                                line=dict(color=_MP_COLOR[k], width=1.5, dash='dash')))
    src = mp if mp is not None else res
    if src is not None:
        arr_max = max(float(np.nanmax(src[k])) for k in keys) or 1.0
        for k in keys:
            f2.add_trace(go.Scatter(x=wls, y=np.asarray(src[k], float) / arr_max, name=f'{_MP_LABEL[k]}（{mp_label or "配列中"}）',
                                    line=dict(color=_MP_COLOR[k], width=2.5)))
    f2.update_layout(title='どの共鳴か: 孤立した同じ体積の球（破線）と配列中の粒子（実線）', xaxis_title='波長 [nm]',
                     yaxis_title='散乱への寄与（それぞれ最大を 1）', yaxis_range=[0, 1.05], height=380,
                     legend=dict(orientation='h', y=-0.25), **_PLOT)
    figs.append(_add_lines(f2, ra, bragg_wl))
    return figs


def _calc_r0(calc, theta_deg):
    """📈 計算結果のうち、θ に一番近い角度の R0 →（波長, R0）。"""
    if not calc or calc.get('result') is None or calc.get('wl_ar') is None:
        return None
    th = np.atleast_1d(np.asarray(calc['theta_deg_ar'], float))
    i = int(np.argmin(np.abs(th - theta_deg)))
    if abs(th[i] - theta_deg) > 0.5:
        return None
    R0 = np.atleast_2d(np.asarray(calc['result']['R0'], float))
    return (np.asarray(calc['wl_ar'], float), R0[min(i, len(R0) - 1)]) if R0.shape[-1] == len(calc['wl_ar']) else None


def _mp_choice(res, key):
    """フォトニック結晶の多重極: 全部の球の平均か、上から何層目の球か → ({ED, MD, …}, 名前)。"""
    each = res.get('ED_each')
    n = 0 if each is None else np.asarray(each).shape[-1]
    if n <= 1:
        return None, ''
    opts = ['全部の球の平均'] + [f'上から {k + 1} 層目の球' for k in range(n)]
    pick = st.selectbox('多重極を見る球', range(len(opts)), format_func=opts.__getitem__, key=key,
                        help='フォトニック結晶の中の球は、層によって受ける光が違う（上の層ほど強く、ストップバンドの中では下の層に'
                             'ほとんど届かない）。')
    if pick == 0:
        return None, '平均'
    return {q: np.asarray(res[q + '_each'], float)[:, pick - 1] for q in MULTIPOLE_KEYS}, f'{pick} 層目'


def _render_spectrum(ctx, busy_other, calc):
    st.caption('反射のピークが、粒子のどの共鳴から来ているか（フォトニック結晶では Bragg 反射か）を見る。',
               help='破線は、同じ体積の球を周りの媒質（粒子を埋める媒質があればそれ、無ければ環境）の中に 1 つだけ置いた'
                    'ときの Mie 理論（すぐ出る）。実線は、S4 で解いた配列の中の粒子の電場から求めた多重極（ボタンで計算）。'
                    '縦の破線・点線は空気（環境）側・基板側の回折の境目、緑の一点鎖線はフォトニック結晶の Bragg 反射の式'
                    '（λ = 2·d₁₁₁·√(n_eff² − sin²θ)、n_eff² は体積の割合で平均した ε）。\n\n'
                    '配列中の多重極は、粒子の中の電流 J = −iω ε0 (ε_粒子 − ε_周り) E を体積で積分して求める（長波長近似を'
                    '外した式、トロイダル双極子を含む）。基板に載った粒子・円柱や半球・フォトニック結晶の中の球では、孤立した球は「目安」。')
    wls, theta = _spectrum_settings(ctx, 'res_sp')
    c1, c2 = st.columns([1, 1])
    norder = _odd(c1.number_input('NumBasis', 9, s4_parallel.numbasis_max(), int(ctx['p']['norder']), 2, key='res_sp_nb',
                                  help='サイドバーの値が既定。収束は「収束の確認」で確かめる。'))
    show_q = c2.checkbox('四重極も表示', True, key='res_sp_q')
    n_pol = len(ctx['pols'])
    note = '（フォトニック結晶は球の層の数だけ高さごとに場を取り出すので時間がかかる）' if ctx['opal'] else ''
    if _go_button(f'▶ 配列中の多重極を計算（{len(wls)} 波長 × {"s・p" if n_pol == 2 else "1 偏光"}）{note}', 'res_sp_go',
                  busy_other):
        if _fits(ctx['layers'], norder):
            spec = _spec(ctx, ctx['layers'], norder, theta)
            meta = dict(key=ctx['key'], wl=wls, theta=theta, norder=norder, pols=ctx['pols'],
                        eq_d=_eq_diameter(ctx['sub']), material=ctx['material'], bragg=bragg(ctx, theta))
            _start('spectrum', '多重極の計算',
                   lambda stop, cb: {k: np.asarray(v) for k, v in fields.solve_spectrum(
                       spec, wls, ctx['nk_fn_map'], ctx['env_fn'], ctx['sub_fn'], stop, cb).items()}, meta)
            st.rerun()
    _busy_note(busy_other)
    _render_job_status('spectrum')
    res = _result('spectrum', ctx)
    if res is not None:
        wls, theta = np.asarray(res['wl'], float), res['theta']
        st.caption(f"計算: NumBasis {res['norder']}・θ = {theta:g}°・{len(wls)} 波長・{res['seconds']:.0f} 秒"
                   + ('（途中で停止）' if res.get('stopped') else ''))
    iso_wl = np.arange(wls[0], wls[-1] + 0.5, 2.0)
    iso = isolated_curves(ctx, iso_wl)
    ra = anomalies(ctx, theta, (wls[0], wls[-1]))
    b = bragg(ctx, theta)
    mp, mp_label = _mp_choice(res, 'res_sp_each') if res is not None else (None, '')
    figs = spectrum_figures(wls, res, iso_wl, iso, ra, show_q, None if res is not None else _calc_r0(calc, theta),
                            b, mp, mp_label)
    for f in figs:
        st.plotly_chart(f, width='stretch')
    st.dataframe(_peak_table(wls, mp if mp is not None else res, iso_wl, iso, b,
                             None if res is None else res['R0']), hide_index=True, width='stretch')
    n_bg = float(np.real(complex(ctx['bg_fn'](550.0))))
    st.caption(f"粒子: {ctx['material']} の{_KIND_LABEL[ctx['sub']['type']]}（同じ体積の球の直径 {_eq_diameter(ctx['sub']):.0f} nm）・"
               f"孤立した球の周りの屈折率 {n_bg:.3g}（550 nm）。回折の境目: "
               + ('・'.join(f"{'空気' if r['side'] == 'env' else '基板'}側 {r['wl']:.0f} nm" for r in ra) or 'この範囲になし'))
    if res is not None:
        s = np.asarray(res['R_total']) + np.asarray(res['T_total']) + np.asarray(res['A_particle']) + np.asarray(res['A_other'])
        if np.nanmax(np.abs(s - 1)) > 1e-3:
            st.warning(f'反射＋透過＋吸収が 1 から最大 {np.nanmax(np.abs(s - 1)):.3f} ずれています（計算の不具合のしるし）。')


# ---------------------------------------------------------------- 角度
def angle_lines(ctx, thetas, wl_range):
    """角度ごとの Bragg（フォトニック結晶）・回折の境目（空気側・基板側の一番長いもの）と、孤立した球の MD・ED（角度によらない）。"""
    out = {'bragg': [], 'env': [], 'sub': []}
    for th in thetas:
        b = bragg(ctx, th)
        out['bragg'].append(b if b and wl_range[0] <= b <= wl_range[1] else None)
        for side in ('env', 'sub'):
            r = [x for x in anomalies(ctx, th, wl_range) if x['side'] == side]
            out[side].append(r[0]['wl'] if r else None)
    iso_wl = np.arange(wl_range[0], wl_range[1] + 0.5, 2.0)
    iso = isolated_curves(ctx, iso_wl)
    for k in ('MD', 'ED'):
        pk = peaks(iso_wl, iso[k])
        out[k] = pk[-1] if pk else None
    return out


_LINE_STYLE = {'MD': ('磁気双極子（孤立した球）', '#ff7a55', 'dash'), 'ED': ('電気双極子（孤立した球）', '#6ea8f0', 'dash'),
               'bragg': ('Bragg 反射（式）', '#35e09a', 'dashdot'),
               'env': ('回折の境目（空気側）', '#ffffff', 'dot'), 'sub': ('回折の境目（基板側）', '#cccccc', 'dot')}


def angle_figure(res):
    th, wls, R0 = np.asarray(res['thetas'], float), np.asarray(res['wl'], float), np.asarray(res['R0'], float)
    fig = go.Figure(go.Heatmap(x=wls, y=th, z=R0, colorscale='Viridis', zmin=0, zmax=max(0.05, float(np.nanmax(R0))),
                               colorbar=dict(title='R0'), hovertemplate='%{x:.0f} nm・θ %{y:.0f}°: R0 %{z:.3f}<extra></extra>'))
    lines = res.get('lines') or {}
    for k in ('bragg', 'env', 'sub'):
        pts = [(x, t) for x, t in zip(lines.get(k) or [], th) if x is not None]
        if pts:
            name, color, dash = _LINE_STYLE[k]
            fig.add_trace(go.Scatter(x=[a for a, _ in pts], y=[b for _, b in pts], mode='lines', name=name,
                                     line=dict(color=color, width=2, dash=dash)))
    for k in ('MD', 'ED'):
        if lines.get(k):
            name, color, dash = _LINE_STYLE[k]
            fig.add_trace(go.Scatter(x=[lines[k]] * 2, y=[th[0], th[-1]], mode='lines', name=name,
                                     line=dict(color=color, width=2, dash=dash)))
    fig.update_layout(title=f"R0 の角度と波長の地図（NumBasis {res['norder']}）", xaxis_title='波長 [nm]',
                      yaxis_title='入射角 θ [deg]', height=480, legend=dict(orientation='h', y=-0.2),
                      plot_bgcolor='white', margin=dict(l=60, r=20, t=50, b=60))
    fig.update_xaxes(range=[wls[0], wls[-1]])
    return fig


def _render_angle(ctx, busy_other):
    st.caption('入射角を変えたとき、反射の山が動くかを見る。',
               help='Bragg 反射は角度とともに短波長側へ動き（Bragg–Snell の式、緑の線）、回折の境目に沿う格子の共鳴も'
                    '大きく動く。粒子 1 個の共鳴（Mie）は角度でほとんど動かない（縦の破線）。構造色が見る向きで変わるか'
                    'どうかの見当になる。偏光・φ はサイドバーの設定。')
    p = ctx['p']
    c1, c2, c3, c4 = st.columns(4)
    th_max = c1.number_input('θ の最大 [deg]', 5.0, 85.0, 60.0, 5.0, key='res_a_thmax')
    th_step = c2.selectbox('θ の刻み [deg]', [2.5, 5.0, 10.0], index=1, key='res_a_thstep')
    step = c3.selectbox('波長の刻み [nm]', [5.0, 10.0, 20.0], index=1, key='res_a_step')
    norder = _odd(c4.number_input('NumBasis', 9, s4_parallel.numbasis_max(), min(81, int(p['norder'])), 2, key='res_a_nb'))
    lo, hi = float(p['wl_min_nm']), float(p['wl_max_nm'])
    wls = np.arange(lo, hi + 0.5 * step, step)
    thetas = np.arange(0.0, th_max + 0.5 * th_step, th_step)
    n_pol = 2 if p['pol_deg'] is None else 1
    st.caption(f'S4 を {len(thetas)} 角度 × {len(wls)} 波長' + (' × s・p' if n_pol == 2 else '') +
               f' = {len(thetas) * len(wls) * n_pol} 回解く（波長はサイドバーの範囲）。')
    if _go_button('▶ 角度の地図を計算', 'res_a_go', busy_other):
        if _fits(ctx['layers'], norder):
            meta = dict(key=ctx['key'], thetas=thetas, wl=wls, norder=norder,
                        lines=angle_lines(ctx, thetas, (wls[0], wls[-1])))

            def run(stop, cb):
                r = s4_parallel.solve_2d(wls, np.radians(thetas), np.radians(p['phi_deg']), p['pitch_x_nm'] / 1000.0,
                                         p['pitch_y_nm'] / 1000.0, norder, ctx['layers'], ctx['nk_fn_map'], ctx['env_fn'],
                                         ctx['sub_fn'], gamma_deg=p['gamma_deg'], stop_event=stop, progress_cb=cb,
                                         pol_deg=p['pol_deg'])
                return {'R0': np.asarray(r['R0'], float), 'R_total': np.asarray(r['R_total'], float)}
            _start('angle', '角度の地図の計算', run, meta)
            st.rerun()
    _busy_note(busy_other)
    _render_job_status('angle')
    res = _result('angle', ctx)
    if res is not None:
        st.plotly_chart(angle_figure(res), width='stretch')
        st.caption(f"{res['seconds']:.0f} 秒" + ('（途中で停止。空いているところは未計算）' if res.get('stopped') else ''))


# ---------------------------------------------------------------- 層の数（フォトニック結晶）
def layers_figure(res):
    wls = np.asarray(res['wl'], float)
    fig = go.Figure()
    Ns = list(res['n_list'])
    colors = [f'hsl({int(220 - 200 * i / max(1, len(Ns) - 1))},70%,45%)' for i in range(len(Ns))]
    for N, row, c in zip(Ns, np.asarray(res['R0'], float), colors):
        fig.add_trace(go.Scatter(x=wls, y=row, name=f'{N} 層', line=dict(color=c, width=2)))
    lines = res.get('lines') or {}
    for k in ('MD', 'ED'):
        if lines.get(k):
            fig.add_vline(x=lines[k], line=dict(color=_MP_COLOR[k], width=1.5, dash='dash'),
                          annotation_text=f'{_MP_LABEL[k]}（孤立）', annotation_position='top')
    if lines.get('bragg'):
        fig.add_vline(x=lines['bragg'], line=dict(color=_BRAGG_COLOR, width=2, dash='dashdot'),
                      annotation_text='Bragg', annotation_position='top')
    fig.update_layout(title=f"球の層の数と R0（θ = {res['theta']:g}°・NumBasis {res['norder']}）", xaxis_title='波長 [nm]',
                      yaxis_title='R0', yaxis_range=[0, 1.02], height=420, legend=dict(orientation='h', y=-0.22), **_PLOT)
    return fig


def _render_layers(ctx, busy_other):
    st.caption('フォトニック結晶の球の層の数を変えたときの反射を並べる。',
               help='1 層（球を平らに並べただけ）から出ている山は、粒子 1 個の共鳴（と配列の効果）。層を増やすと育って'
                    '鋭くなり、Bragg の線（緑）の近くに来る山は、積み重ねの周期による Bragg 反射（ストップバンド）。'
                    '積み方の 1 周期は ABAB なら 2 層、ABCABC なら 3 層。')
    p, sub = ctx['p'], ctx['sub']
    c1, c2, c3, c4 = st.columns(4)
    txt = c1.text_input('層の数（カンマ区切り）', '1, 2, 3, 6, 12', key='res_n_list')
    step = c2.selectbox('波長の刻み [nm]', [5.0, 10.0, 20.0], index=1, key='res_n_step')
    norder = _odd(c3.number_input('NumBasis', 9, s4_parallel.numbasis_max(), min(81, int(p['norder'])), 2, key='res_n_nb'))
    theta = c4.number_input('入射角 θ [deg]', 0.0, 89.0, float(p['theta_deg']), 1.0, key='res_n_theta')
    try:
        n_list = sorted({int(v) for v in txt.replace('、', ',').split(',') if v.strip()})
    except ValueError:
        st.error('層の数は整数をカンマで区切って入れてください。')
        return
    n_list = [n for n in n_list if 1 <= n <= 60]
    wls = np.arange(float(p['wl_min_nm']), float(p['wl_max_nm']) + 0.5 * step, step)
    if _go_button(f'▶ 層の数ごとに計算（{len(n_list)} 構造 × {len(wls)} 波長）', 'res_n_go', busy_other) and n_list:
        structs = []
        for N in n_list:
            al = copy.deepcopy(ctx['array_layers'])
            al[ctx['target']['index']]['n_layers'] = N
            lay, _ = build_layers(al, lattice=(ctx['a1'], ctx['a2']))
            structs.append({'layers': lay, 'pitch_x_um': p['pitch_x_nm'] / 1000, 'pitch_y_um': p['pitch_y_nm'] / 1000,
                            'gamma_deg': p['gamma_deg']})
        if _fits(max((s['layers'] for s in structs), key=len), norder):
            lines = angle_lines(ctx, [float(theta)], (wls[0], wls[-1]))
            meta = dict(key=ctx['key'], n_list=n_list, wl=wls, norder=norder, theta=float(theta),
                        lines={'MD': lines['MD'], 'ED': lines['ED'], 'bragg': lines['bragg'][0]})
            _start('layers', '層の数ごとの計算',
                   lambda stop, cb: sweep.solve_structures(structs, wls, np.radians(theta), np.radians(p['phi_deg']), norder,
                                                           ctx['nk_fn_map'], ctx['env_fn'], ctx['sub_fn'], p['pol_deg'],
                                                           stop, cb), meta)
            st.rerun()
    _busy_note(busy_other)
    _render_job_status('layers')
    res = _result('layers', ctx)
    if res is not None:
        st.plotly_chart(layers_figure(res), width='stretch')
        R0 = np.asarray(res['R0'], float)
        rows = []
        for N, row in zip(res['n_list'], R0):
            if np.all(np.isnan(row)):
                continue
            i = int(np.nanargmax(row))
            half = row >= row[i] / 2
            j0, j1 = i, i
            while j0 > 0 and half[j0 - 1]:
                j0 -= 1
            while j1 < len(row) - 1 and half[j1 + 1]:
                j1 += 1
            rows.append({'層の数': N, '一番高い山 [nm]': float(res['wl'][i]), 'R0': round(float(row[i]), 3),
                         '半値幅 [nm]': float(res['wl'][j1] - res['wl'][j0])})
        st.dataframe(rows, hide_index=True, width='stretch')
        st.caption(f"{res['seconds']:.0f} 秒" + ('（途中で停止）' if res.get('stopped') else ''))


# ---------------------------------------------------------------- 場の断面
def _arrow_traces(x, z, U, W, step, length):
    """矢印（線分＋先の点）。U, W は [z, x] の向きの成分（実数）。"""
    xs, zs, tx, tz = [], [], [], []
    for a in range(0, len(z), step):
        for b in range(0, len(x), step):
            u, w = U[a, b], W[a, b]
            n = np.hypot(u, w)
            if n < 1e-9:
                continue
            x2, z2 = x[b] + u / n * length, z[a] + w / n * length
            xs += [x[b], x2, None]
            zs += [z[a], z2, None]
            tx.append(x2)
            tz.append(z2)
    return [go.Scatter(x=xs, y=zs, mode='lines', line=dict(color='#111', width=1.2), hoverinfo='skip', showlegend=False),
            go.Scatter(x=tx, y=tz, mode='markers', marker=dict(color='#111', size=4), hoverinfo='skip', showlegend=False)]


def _phase_max(E):
    """電場が一番強くなる時刻の実部（Re(E·e^{iφ})、φ は全体で 1 つ）。"""
    s = np.sum(E * E)
    return np.real(E * np.exp(-0.5j * np.angle(s)))


def _outline_traces(outlines, part):
    """縦の断面の粒子の輪郭（階段近似）。outlines は fields._cut_outlines の値（古い結果は part から作る）。"""
    if outlines is None:
        outlines = [[{'z_lo': s['z_lo'], 'z_hi': s['z_hi'], 's_lo': -s['r'], 's_hi': s['r']} for s in part]]
    xs, zs = [], []
    for rows in outlines:
        right = [(r['s_hi'], z) for r in rows for z in (r['z_hi'], r['z_lo'])]
        left = [(r['s_lo'], z) for r in reversed(rows) for z in (r['z_lo'], r['z_hi'])]
        pts = right + left + right[:1]
        xs += [q[0] for q in pts] + [None]
        zs += [q[1] for q in pts] + [None]
    return go.Scatter(x=xs, y=zs, mode='lines', line=dict(color='white', width=1.5), hoverinfo='skip', showlegend=False)


def field_figures(m, quantity, wl):
    """場の断面の図（縦の断面 2 枚と横の断面 1 枚）。"""
    use_e = quantity == 'E'
    norm = 1.0 if use_e else m['n_env']
    lab = '|E| / |E₀|' if use_e else '|H| / |H₀|'
    vert = []
    for key, s_key, u_key, title in (('1', 's1', 'u1', 'a1 方向の断面'), ('2', 's2', 'u2', 'a2 方向の断面')):
        F = np.asarray(m[('E' if use_e else 'H') + key])
        mag = np.linalg.norm(F, axis=-1) / norm
        vert.append((title, np.asarray(m[s_key]), mag, F if use_e else None, np.asarray(m[u_key]), m.get('outline' + key)))
    Fxy = np.asarray(m['Exy'] if use_e else m['Hxy'])
    mag_xy = np.linalg.norm(Fxy, axis=-1) / norm
    vmax = float(np.nanpercentile(np.concatenate([v[2].ravel() for v in vert] + [mag_xy.ravel()]), 99.5)) or 1.0
    z = np.asarray(m['z'])
    figs = []
    for title, s, mag, F, u, outl in vert:
        f = go.Figure(go.Heatmap(x=s, y=z, z=mag, colorscale=_HEAT, zmin=0, zmax=vmax, colorbar=dict(title=lab)))
        f.add_trace(_outline_traces(outl, m['part']))
        f.add_hline(y=0.0, line=dict(color='white', width=1.5, dash='dash'))
        if F is not None:
            Re = _phase_max(F)
            for tr in _arrow_traces(s, z, Re @ np.append(u, 0.0), Re[..., 2], max(1, len(s) // 10), 0.04 * (s[-1] - s[0])):
                f.add_trace(tr)
        f.update_layout(title=f'{title}（{wl:.0f} nm）', xaxis_title='中心からの距離 [nm]', yaxis_title='高さ [nm]（基板の表面 = 0）',
                        height=420, **_PLOT)
        f.update_yaxes(scaleanchor='x', scaleratio=1)
        figs.append(f)
    xy = np.asarray(m['xy'])
    f = go.Figure(go.Scatter(x=xy[..., 0].ravel(), y=xy[..., 1].ravel(), mode='markers',
                             marker=dict(color=mag_xy.ravel(), colorscale=_HEAT, cmin=0, cmax=vmax, size=7, symbol='square',
                                         colorbar=dict(title=lab)),
                             hovertemplate='x %{x:.0f} nm, y %{y:.0f} nm: %{marker.color:.2f}<extra></extra>', showlegend=False))
    circles = m.get('circles_xy')
    if circles is None:
        circles = [(0.0, 0.0, max(sl['r'] for sl in m['part']))]
    t = np.linspace(0, 2 * np.pi, 80)
    cx_, cy_ = [], []
    for x0, y0, r in circles:
        cx_ += list(x0 + r * np.cos(t)) + [None]
        cy_ += list(y0 + r * np.sin(t)) + [None]
    f.add_trace(go.Scatter(x=cx_, y=cy_, mode='lines', line=dict(color='white', width=2), hoverinfo='skip', showlegend=False))
    if use_e:
        Re = _phase_max(Fxy)
        step = max(1, xy.shape[0] // 12)
        L = 0.04 * float(np.ptp(xy[..., 0]))
        xs, ys = [], []
        for a in range(0, xy.shape[0], step):
            for b in range(0, xy.shape[1], step):
                u, w = Re[a, b, 0], Re[a, b, 1]
                n = np.hypot(u, w)
                if n > 1e-9:
                    xs += [xy[a, b, 0], xy[a, b, 0] + u / n * L, None]
                    ys += [xy[a, b, 1], xy[a, b, 1] + w / n * L, None]
        f.add_trace(go.Scatter(x=xs, y=ys, mode='lines', line=dict(color='#111', width=1.2), hoverinfo='skip', showlegend=False))
    f.update_layout(title=f"横の断面（一番上の粒子の重心の高さ {m['z_xy']:.0f} nm）", xaxis_title='x [nm]', yaxis_title='y [nm]',
                    height=420, **_PLOT)
    f.update_xaxes(range=[float(xy[..., 0].min()), float(xy[..., 0].max())])
    f.update_yaxes(range=[float(xy[..., 1].min()), float(xy[..., 1].max())], scaleanchor='x', scaleratio=1)
    figs.append(f)
    return figs


def _render_fields(ctx, busy_other):
    st.caption('選んだ波長で、粒子のまわりの電場・磁場の強さと電場の向きを見る。',
               help='縦の断面は一番上の粒子の中心を通る a1 方向・a2 方向（フォトニック結晶では、ずれた層の球はその断面で切った'
                    '形で出る）。横の断面は一番上の粒子の重心の高さ。矢印は断面内の電場の向き（電場が一番強くなる時刻）。'
                    '磁気双極子では電場が粒子の中で輪を描き、電気双極子では一方向に貫く。Bragg 反射の波長では、場は上の'
                    '層だけに入って下へ届かない。\n\nRCWA は面内をフーリエ級数で表すので、粒子の縁で場が波打つ'
                    '（ギブス現象）。縁の細かい模様は信用しないこと。')
    sp = (st.session_state.get(RESULTS_KEY) or {}).get('spectrum')
    default = 550.0
    choices = {}
    if sp is not None and sp.get('key') == ctx['key']:
        for k in ('MD', 'ED'):
            pk = peaks(sp['wl'], sp[k])
            if pk:
                choices[f"{_MP_LABEL[k]}のピーク（{pk[-1]:.0f} nm）"] = pk[-1]
        if sp.get('bragg'):
            choices[f"Bragg 反射の式（{sp['bragg']:.0f} nm）"] = round(float(sp['bragg']))
        default = next(iter(choices.values()), default)
    c1, c2, c3, c4 = st.columns(4)
    if choices:
        pick = c1.selectbox('波長', list(choices) + ['指定する'], key='res_f_pick')
        wl = choices.get(pick) or c1.number_input('波長 [nm]', 200.0, 2000.0, float(default), 1.0, key='res_f_wl')
    else:
        wl = c1.number_input('波長 [nm]', 200.0, 2000.0, default, 1.0, key='res_f_wl',
                             help='「スペクトルと多重極」で多重極を計算すると、そのピークから選べる。')
    pols = {'s 偏光（ψ = 0°）': 0.0, 'p 偏光（ψ = 90°）': 90.0}
    if ctx['p']['pol_deg'] is not None:
        pols = {f"サイドバーの偏光（ψ = {ctx['p']['pol_deg']:g}°）": float(ctx['p']['pol_deg'])}
    psi = pols[c2.selectbox('偏光', list(pols), key='res_f_pol')]
    quantity = c3.radio('量', ['E', 'H'], format_func={'E': '|E|（電場）', 'H': '|H|（磁場）'}.get, horizontal=True,
                        key='res_f_q')
    total = fields.total_thickness_nm(ctx['layers'])
    nz = c4.number_input('高さの点の数', 10, 200, int(min(120, max(36, total / 15))), 2, key='res_f_nz')
    theta = float(st.session_state.get('res_sp_theta', ctx['p']['theta_deg']))
    norder = _odd(st.session_state.get('res_sp_nb', ctx['p']['norder']))
    margin = min(max(0.4 * particle_height_nm(dict(ctx['sub'], a_nm=float(np.linalg.norm(ctx['a1'])))), 40.0), 200.0)
    z_list = np.linspace(-margin, total + margin, int(nz))     # S4 の z（上から下へ）
    if _go_button(f'▶ 場の断面を計算（{wl:.0f} nm・NumBasis {norder}・θ = {theta:g}°）', 'res_f_go', busy_other):
        if _fits(ctx['layers'], norder):
            spec = _spec(ctx, ctx['layers'], norder, theta, pols=[psi])
            meta = dict(key=ctx['key'], wl=float(wl), psi=psi, norder=norder, theta=theta)
            _start('fields', '場の断面の計算',
                   lambda stop, cb: fields.solve_field_maps(spec, float(wl), z_list, ctx['nk_fn_map'], ctx['env_fn'],
                                                            ctx['sub_fn']), meta)
            st.rerun()
    _busy_note(busy_other)
    _render_job_status('fields')
    m = _result('fields', ctx)
    if m is not None:
        st.caption(f"{m['wl']:.0f} nm・ψ = {m['psi']:g}°・NumBasis {m['norder']}・θ = {m['theta']:g}°・"
                   f"R0 = {m['R0']:.3f}・{m['seconds']:.0f} 秒。白い線は粒子（階段近似）、白い破線は基板の表面。")
        f1, f2, f3 = field_figures(m, quantity, m['wl'])
        a, b = st.columns(2)
        a.plotly_chart(f1, width='stretch')
        b.plotly_chart(f2, width='stretch')
        st.plotly_chart(f3, width='stretch')


# ---------------------------------------------------------------- 寸法の地図
_PARAMS = {'D': ('直径', '直径 [nm]'), 'P': ('周期', '周期 [nm]'), 'H': ('高さ', '高さ [nm]'),
           'NS': ('球の屈折率', '球の屈折率 n'), 'NG': ('すき間の屈折率', 'すき間の屈折率 n')}


def _variants(ctx, param, values):
    """振った値ごとの構造 → [{'v', 'struct'（重なるなら None）, 'nk_fn_map', 'info'（線の計算用）}]。"""
    p, sub0 = ctx['p'], ctx['sub']
    opal = ctx['opal']
    out = []
    for v in values:
        al = copy.deepcopy(ctx['array_layers'])
        sub = al[ctx['target']['index']]
        px, py = p['pitch_x_nm'], p['pitch_y_nm']
        if param == 'D':
            if opal:     # 最密なら格子定数も一緒に（直径 = a）、そうでなければ a との比を保つ
                a0 = float(np.linalg.norm(ctx['a1']))
                scale = v / (2 * sub0['radius_nm'])
                px = py = a0 * scale
                sub['radius_nm'] = v / 2.0
            else:
                sub['radius_nm'] = v / 2.0
        elif param == 'H':
            sub['thickness_nm'] = v
        elif param == 'P':
            px, py = v, v * p['pitch_y_nm'] / p['pitch_x_nm']
        elif param == 'NS':
            sub['material'] = custom_material_name(v, 0.0)
        elif param == 'NG':
            sub['medium'] = {'source': 'custom', 'n': float(v), 'k': 0.0, 'height_mode': 'top', 'height_nm': None}
            sub['bg_material'] = ENV_MATERIAL
        a1, a2 = lattice_vectors_nm(px, py, p['gamma_deg'])
        nn = nearest_neighbor_dist_nm(a1, a2)
        if (2 * sub['radius_nm'] > nn * (1 + 1e-9)) if opal else (2 * sub['radius_nm'] >= nn):
            out.append({'v': v, 'struct': None})
            continue
        if opal:
            sub['a_nm'] = float(np.linalg.norm(a1))
        layers, fmap = build_layers(al, lattice=(a1, a2))
        mat = sub['material']
        info = {'a1': a1, 'a2': a2, 'd_eq': _eq_diameter(sub), 'n_sphere': _nk_of(mat, fmap, ctx['env_fn'], ctx['sub_fn']),
                'n_bg': _bg_fn(sub, float(np.linalg.norm(a1)), fmap, ctx['env_fn'], ctx['sub_fn']),
                'opal': (float(np.linalg.norm(a1)), float(sub['radius_nm'])) if opal else None}
        out.append({'v': v, 'struct': {'layers': layers, 'pitch_x_um': px / 1000, 'pitch_y_um': py / 1000,
                                       'gamma_deg': p['gamma_deg']}, 'nk_fn_map': fmap, 'info': info})
    return out


def _colors(wls, R0):
    out = []
    for row in R0:
        if np.any(np.isnan(row)) or wls[0] > 380 or wls[-1] < 780:
            out.append(None)
        else:
            out.append(cm.xyz_to_hex(cm.spectrum_to_xyz(cm.to_cie_grid(wls, row))))
    return out


def map_figure(res):
    values, wls, R0 = np.asarray(res['values'], float), np.asarray(res['wl'], float), np.asarray(res['R0'], float)
    fig = make_subplots(rows=1, cols=2, column_widths=[0.9, 0.1], shared_yaxes=True, horizontal_spacing=0.02)
    fig.add_trace(go.Heatmap(x=wls, y=values, z=R0, colorscale='Viridis', zmin=0, zmax=max(0.05, float(np.nanmax(R0))),
                             colorbar=dict(title='R0', x=0.86), hovertemplate='%{x:.0f} nm・%{y:.3g}: R0 %{z:.3f}<extra></extra>'),
                  row=1, col=1)
    for k, (name, color, dash) in _LINE_STYLE.items():
        ys = res.get('lines', {}).get(k)
        if ys is None:
            continue
        pts = [(x, v) for x, v in zip(ys, values) if x is not None]
        if pts:
            fig.add_trace(go.Scatter(x=[a for a, _ in pts], y=[b for _, b in pts], name=name, mode='lines',
                                     line=dict(color=color, width=2, dash=dash)), row=1, col=1)
    cols = res.get('colors') or []
    fig.add_trace(go.Scatter(x=[0] * len(values), y=values, mode='markers', showlegend=False, hoverinfo='skip',
                             marker=dict(symbol='square', size=16, color=[c or 'rgba(0,0,0,0)' for c in cols],
                                         line=dict(color='#999', width=1))), row=1, col=2)
    fig.update_xaxes(title_text='波長 [nm]', range=[wls[0], wls[-1]], row=1, col=1)
    fig.update_xaxes(visible=False, row=1, col=2)
    fig.update_yaxes(title_text=_PARAMS[res['param']][1], row=1, col=1)
    fig.update_layout(title=f"R0 の地図（θ = {res['theta']:g}°・NumBasis {res['norder']}）。右は色見本", height=520,
                      legend=dict(orientation='h', y=-0.18), plot_bgcolor='white', margin=dict(l=60, r=20, t=50, b=60))
    return fig


def _render_map(ctx, busy_other):
    st.caption('寸法や屈折率を振ったときの R0 の地図に、共鳴・Bragg 反射・回折の境目の線を重ねる。',
               help='線: 孤立した同じ体積の球の磁気双極子・電気双極子の共鳴波長、フォトニック結晶の Bragg 反射の式（緑）、空気側・'
                    '基板側の回折の境目。地図の山がどの線に沿って動くかで、色を決めているものが分かる。右の色見本は、その行の'
                    ' R0 から計算した色（波長 380〜780 nm を含むときだけ）。\n\nフォトニック結晶の「直径」は、最密なら格子定数も'
                    '一緒に変える。「球の屈折率」「すき間の屈折率」は分散の無い一定の値に置き換える。')
    sub, p = ctx['sub'], ctx['p']
    if ctx['opal']:
        params = ['D', 'NS', 'NG']
    else:
        params = ['D', 'P'] + (['H'] if sub['type'] == 'disk' else [])
    c1, c2, c3, c4 = st.columns(4)
    param = c1.radio('振るもの', params, format_func=lambda k: _PARAMS[k][0], horizontal=True, key='res_m_param')
    n_bg = float(np.real(complex(ctx['bg_fn'](550.0))))
    n_sph = float(np.real(complex(ctx['sphere_fn'](550.0))))
    cur = {'D': 2 * sub['radius_nm'], 'P': p['pitch_x_nm'], 'H': sub.get('thickness_nm', 0.0), 'NS': n_sph, 'NG': n_bg}[param]
    if param in ('NS', 'NG'):
        lo = c2.number_input('最小', 1.0, 6.0, float(max(1.0, round(cur - 0.3, 2))), 0.05, key=f'res_m_lo_{param}')
        hi = c3.number_input('最大', 1.0, 6.0, float(round(cur + 0.5, 2)), 0.05, key=f'res_m_hi_{param}')
    else:
        lo = c2.number_input('最小 [nm]', 1.0, 5000.0, float(round(0.6 * cur)), 10.0, key=f'res_m_lo_{param}')
        hi = c3.number_input('最大 [nm]', 1.0, 5000.0, float(round(1.4 * cur)), 10.0, key=f'res_m_hi_{param}')
    n_val = c4.number_input('点の数', 2, 60, 13, 1, key='res_m_n')
    c5, c6, c7 = st.columns(3)
    step = c5.selectbox('波長の刻み [nm]', [5.0, 10.0, 20.0], index=1, key='res_m_step')
    norder = _odd(c6.number_input('NumBasis', 9, s4_parallel.numbasis_max(), min(81, int(p['norder'])) if p['norder'] else 81,
                                  2, key='res_m_nb', help='既定は 81 とサイドバーの値の小さい方（点の数が多いため）。'))
    theta = c7.number_input('入射角 θ [deg]', 0.0, 89.0, float(p['theta_deg']), 1.0, key='res_m_theta')
    wls = np.arange(380.0, 780.5, step)
    values = np.linspace(min(lo, hi), max(lo, hi), int(n_val))
    n_pol = len(ctx['pols'])
    st.caption(f"S4 を {len(values)} 構造 × {len(wls)} 波長" + (' × s・p' if n_pol == 2 else '') +
               f" = {len(values) * len(wls) * n_pol} 回解く（{s4_parallel.n_workers()} 並列）。")
    if _go_button('▶ 地図を計算', 'res_m_go', busy_other):
        var = _variants(ctx, param, values)
        ok = [x for x in var if x['struct'] is not None]
        if not ok:
            st.error('どの値でも粒子が隣の粒子と重なります。範囲を見直してください。')
        elif _fits(max((x['struct']['layers'] for x in ok), key=len), norder):
            raw = sweep.resonance_lines([x['info'] for x in ok], wls, float(theta), p['phi_deg'], _n_env(ctx),
                                        lambda w: complex(ctx['sub_fn'](w)))
            idx = {x['v']: i for i, x in enumerate(ok)}
            lines = {k: [raw[k][idx[v]] if v in idx else None for v in values] for k in raw}
            if not ctx['opal']:
                lines.pop('bragg')
            fmap = {}
            for x in ok:
                fmap.update(x['nk_fn_map'])
            meta = dict(key=ctx['key'], param=param, values=values, wl=wls, norder=norder, theta=float(theta), lines=lines)

            def run(stop, cb):
                r = sweep.solve_structures([x['struct'] for x in ok], wls, np.radians(theta), np.radians(p['phi_deg']),
                                           norder, fmap, ctx['env_fn'], ctx['sub_fn'], p['pol_deg'], stop, cb)
                R0 = np.full((len(values), len(wls)), np.nan)
                for k, x in enumerate(ok):
                    R0[list(values).index(x['v'])] = r['R0'][k]
                return {'R0': R0, 'colors': _colors(wls, R0),
                        'skipped': [float(x['v']) for x in var if x['struct'] is None]}
            _start('map', '寸法の地図の計算', run, meta)
            st.rerun()
    _busy_note(busy_other)
    _render_job_status('map')
    res = _result('map', ctx)
    if res is not None:
        if res.get('skipped'):
            st.caption(f"粒子が隣と重なるので計算していない値: {', '.join(f'{v:.3g}' for v in res['skipped'])}")
        st.plotly_chart(map_figure(res), width='stretch')
        st.caption(f"{res['seconds']:.0f} 秒" + ('（途中で停止。空いている行は未計算）' if res.get('stopped') else ''))


# ---------------------------------------------------------------- 収束の確認
def _render_convergence(ctx, busy_other, refined_layers):
    fine = 'フォトニック結晶の Δz を半分に' if ctx['opal'] else '球・半球の分割数を 2 倍に'
    st.caption(f'「スペクトルと多重極」の計算を、NumBasis を上げて（と{fine}して）解き直し、値が動かないかを見る。',
               help='RCWA は粒子の縁を有限個の回折次数で表すので、次数を上げると値が動くことがある（2026-12-20 の実測で、'
                    'Si の球の配列の 600 nm の R0 が NumBasis 49・81・121 で 0.019・0.047・0.092。一方、シリカ・n = 2.5 の'
                    'フォトニック結晶は 49 と 81・121 でほぼ同じ）。報告に使う値は、ここで動かないことを確かめてから。')
    sp = (st.session_state.get(RESULTS_KEY) or {}).get('spectrum')
    if sp is None or sp.get('key') != ctx['key']:
        st.info('先に「スペクトルと多重極」で配列中の多重極を計算してください（その波長と条件で解き直す）。')
        return
    nb0 = int(sp['norder'])
    c1, c2 = st.columns(2)
    nb1 = _odd(c1.number_input('上げた NumBasis', 9, s4_parallel.numbasis_max(),
                               _odd(min(int(nb0 * 1.6), s4_parallel.numbasis_max())), 2, key='res_c_nb'))
    do_sl = c2.checkbox(f'{fine}した計算も', refined_layers is not None, disabled=refined_layers is None, key='res_c_sl')
    wls = np.asarray(sp['wl'], float)
    if _go_button(f'▶ 解き直す（NumBasis {nb0} → {nb1}' + ('・' + fine if do_sl and refined_layers else '') + '）',
                  'res_c_go', busy_other):
        runs = [(f'NumBasis {nb1}', ctx['layers'], nb1)]
        if do_sl and refined_layers is not None:
            runs.append((f'NumBasis {nb0}・{fine}', refined_layers, nb0))
        if all(_fits(lay, nb) for _, lay, nb in runs):
            def run(stop, cb):
                out = {}
                for i, (label, lay, nb) in enumerate(runs):
                    if stop.is_set():
                        break
                    spec = _spec(ctx, lay, nb, sp['theta'])
                    r = fields.solve_spectrum(spec, wls, ctx['nk_fn_map'], ctx['env_fn'], ctx['sub_fn'], stop,
                                              lambda d, t, i=i: cb(i + d / t, len(runs)))
                    out[label] = {k: np.asarray(v) for k, v in r.items()}
                return {'runs': out}
            _start('conv', '収束の確認', run, dict(key=ctx['key'], base=nb0))
            st.rerun()
    _busy_note(busy_other)
    _render_job_status('conv')
    cv = _result('conv', ctx)
    if cv is None:
        return
    rows, fig = [], go.Figure()
    series = {f'NumBasis {nb0}（元の計算）': sp} | cv['runs']
    for label, r in series.items():
        md, ed = peaks(wls, r['MD']), peaks(wls, r['ED'])
        rows.append({'設定': label, '磁気双極子のピーク [nm]': ', '.join(f'{v:.0f}' for v in md) or '—',
                     '電気双極子のピーク [nm]': ', '.join(f'{v:.0f}' for v in ed) or '—',
                     'R0 の最大': round(float(np.nanmax(r['R0'])), 3),
                     '元との R0 の差の最大': round(float(np.nanmax(np.abs(np.asarray(r['R0']) - np.asarray(sp['R0'])))), 3)})
        fig.add_trace(go.Scatter(x=wls, y=r['R0'], name=f'R0 {label}', mode='lines+markers'))
    st.dataframe(rows, hide_index=True, width='stretch')
    worst = max(r['元との R0 の差の最大'] for r in rows[1:]) if len(rows) > 1 else 0.0
    (st.success if worst <= 0.01 else st.warning)(
        f"元の計算との R0 の差は最大 {worst:.3f}。" + ('動いていないので、収束しています。' if worst <= 0.01 else
                                                 '大きく動くので、まだ収束していません。NumBasis をさらに上げて確かめてください。'))
    fig.update_layout(title='R0 と設定', xaxis_title='波長 [nm]', yaxis_title='R0', height=360,
                      legend=dict(orientation='h', y=-0.25), **_PLOT)
    st.plotly_chart(fig, width='stretch')


# ---------------------------------------------------------------- タブ本体・記録
def render_resonance_tab(p, a1, a2, array_layers, lens, step_regions, sc, refined_array_layers, busy_other, calc):
    """「🔬 共鳴の解析」タブ。refined_array_layers は球の分割数を 2 倍（フォトニック結晶は Δz を半分）にした array_layers
    （無ければ None）、busy_other は本計算・収束確認・逆設計が動いているか、calc は本計算の状態（calc_state）。"""
    _collect()
    target, why = find_particle(array_layers, lens, step_regions, sc)
    if target is None:
        st.info(f'共鳴の解析は、粒子（円柱・球・半球・フォトニック結晶）の層が 1 つの構造で使えます。{why}')
        return
    try:
        ctx = _context(p, a1, a2, array_layers, target)
    except ValueError as e:
        st.error(str(e))
        return
    refined = None
    if refined_array_layers is not None and ctx['sub']['type'] in ('sphere', 'hemisphere', 'opal'):
        refined = build_layers(refined_array_layers, lattice=(a1, a2))[0]
    names = ['スペクトルと多重極', '角度'] + (['層の数'] if ctx['opal'] else []) + ['場の断面', '寸法の地図', '収束の確認']
    tabs = dict(zip(names, st.tabs([f'{"①②③④⑤⑥"[i]} {n}' for i, n in enumerate(names)])))
    with tabs['スペクトルと多重極']:
        _render_spectrum(ctx, busy_other, calc)
    with tabs['角度']:
        _render_angle(ctx, busy_other)
    if ctx['opal']:
        with tabs['層の数']:
            _render_layers(ctx, busy_other)
    with tabs['場の断面']:
        _render_fields(ctx, busy_other)
    with tabs['寸法の地図']:
        _render_map(ctx, busy_other)
    with tabs['収束の確認']:
        _render_convergence(ctx, busy_other, refined)


_SAVE_KEYS = {
    'spectrum': ('wl', 'theta', 'norder', 'pols', 'eq_d', 'material', 'bragg', 'R0', 'R_total', 'T_total', 'A_particle',
                 'A_other', *MULTIPOLE_KEYS, *(q + '_each' for q in MULTIPOLE_KEYS)),
    'map': ('param', 'values', 'wl', 'norder', 'theta', 'lines', 'R0', 'colors'),
    'angle': ('thetas', 'wl', 'norder', 'lines', 'R0'),
    'layers': ('n_list', 'wl', 'norder', 'theta', 'lines', 'R0'),
}


def saved_payload(p, a1, a2, array_layers):
    """解析記録に入れる、今の構造で計算した共鳴の解析の結果（断面は大きいので入れない）。無ければ None。"""
    res = st.session_state.get(RESULTS_KEY) or {}
    target, _ = find_particle(array_layers)
    if target is None:
        return None
    try:
        key = _context(p, a1, a2, array_layers, target)['key']
    except ValueError:
        return None
    return pack_saved(res, key)


def pack_saved(res, key):
    """res_results のうち構造 key で計算したもの → 記録に入れる dict（無ければ None）。"""
    out = {}
    for kind, keys in _SAVE_KEYS.items():
        r = res.get(kind)
        if r is not None and r.get('key') == key:
            out[kind] = {k: r[k] for k in keys if k in r}
    cv = res.get('conv')
    if cv is not None and cv.get('key') == key:
        out['conv'] = {'base': cv['base'],
                       'runs': {lab: {k: r[k] for k in ('R0', 'MD', 'ED')} for lab, r in cv['runs'].items()}}
    return out or None


def render_saved(saved, nk_fn=None, n_env=1.0):
    """解析記録の画面に、保存した共鳴の解析を出す。nk_fn があれば孤立した球も重ねる（周りは n_env）。"""
    from .records import from_jsonable_array
    arr = from_jsonable_array
    st.markdown('**🔬 共鳴の解析**')
    sp = saved.get('spectrum')
    if sp:
        wls = arr(sp['wl'])
        res = {k: arr(sp[k]) for k in ('R0', 'R_total', 'T_total', 'A_particle', 'A_other', *MULTIPOLE_KEYS)}
        iso_wl = np.arange(wls[0], wls[-1] + 0.5, 2.0)
        if nk_fn is not None:
            iso = mie.multipole_cross_sections(np.array([complex(nk_fn(w)) for w in iso_wl]), sp['eq_d'], iso_wl, n_env)
        else:
            iso = {k: np.full(iso_wl.shape, np.nan) for k in MULTIPOLE_KEYS}
        st.caption(f"NumBasis {sp['norder']}・θ = {sp['theta']:g}°・{sp['material']}（同じ体積の球の直径 {sp['eq_d']:.0f} nm）")
        for f in spectrum_figures(wls, res, iso_wl, iso, [], bragg_wl=sp.get('bragg')):
            st.plotly_chart(f, width='stretch')
    if saved.get('angle'):
        a = saved['angle']
        st.plotly_chart(angle_figure({**a, 'thetas': arr(a['thetas']), 'wl': arr(a['wl']), 'R0': arr(a['R0'])}),
                        width='stretch')
    if saved.get('layers'):
        a = saved['layers']
        st.plotly_chart(layers_figure({**a, 'wl': arr(a['wl']), 'R0': arr(a['R0'])}), width='stretch')
    mp = saved.get('map')
    if mp:
        st.plotly_chart(map_figure({**mp, 'values': arr(mp['values']), 'wl': arr(mp['wl']), 'R0': arr(mp['R0'])}),
                        width='stretch')
