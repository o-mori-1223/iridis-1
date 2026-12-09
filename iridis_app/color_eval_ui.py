"""「🎨 発色の評価」のパネル: 色見本の下に、角度 × 偏光ごとの L*C*h・ΔE₀₀・角度による変化・色純度・スペクトルの形と、
しきい値による判定を出す。設計を「比較リスト」にためて 1 つの表で並べ替え、CSV に書き出す。
計算は RCWA2D/color_eval.py、計算結果・解析記録からの取り出しは iridis_app/color_eval_sources.py。

設定（目標色・判定の条件・ピークの検出）は session_state['ce_settings'] に持ち、1D・2D・解析記録の画面で共通。
ウィジェットは画面に出ていないと値が消えるので、値は毎回 ce_settings に書き戻し、出すときは value= で渡す。
"""
import copy
import datetime

import numpy as np
import pandas as pd
import streamlit as st

from RCWA2D import color_eval as ce
from RCWA2D import color_metrics as cm

_SETTINGS = 'ce_settings'
_COMPARE = 'ce_compare'
_JUDGE_POL = {'avg': '平均（偏光なし）', 's': 's 偏光', 'p': 'p 偏光'}
_MARK = {True: '✅', False: '❌', None: '➖'}


def settings():
    ss = st.session_state
    if _SETTINGS not in ss:
        ss[_SETTINGS] = copy.deepcopy(ce.DEFAULT_SETTINGS)
    return ce.fill_settings(ss[_SETTINGS])   # アプリを開いたまま更新したとき、増えた色（黄など）を補う


def _k(name):
    """ウィジェットの key。「初期値に戻す」で版を上げると、ウィジェットが作り直されて value= が効く。"""
    return f"_ce{st.session_state.get('ce_ver', 0)}_{name}"


def _reset():
    st.session_state[_SETTINGS] = copy.deepcopy(ce.DEFAULT_SETTINGS)
    st.session_state['ce_ver'] = st.session_state.get('ce_ver', 0) + 1


def _render_target(s):
    name = st.segmented_control('狙う色', list(ce.TARGET_NAMES), default=s['target'], required=True,
                                key=_k('target'), help='判定と「目標色との ΔE₀₀」に使う色。青・緑・黄・赤ごとに目標色・色相の範囲・'
                                                       '明度 L* の下限を持つ。')
    s['target'] = name = name or s['target']
    t = s['targets'][name]
    mode = st.radio('目標色の入力', ['hex', 'lab'], index=0 if t['mode'] == 'hex' else 1, horizontal=True,
                    format_func={'hex': 'sRGB（色を選ぶ）', 'lab': 'L*a*b* を入力'}.get, key=_k(f'tmode_{name}'))
    t['mode'] = mode
    if mode == 'hex':
        t['hex'] = st.color_picker(f'{name}の目標色', t['hex'], key=_k(f'thex_{name}'))
    else:
        lab0 = t['lab'] if t['lab'] is not None else [round(float(v), 2) for v in cm.hex_to_lab(t['hex'])]
        c1, c2, c3 = st.columns(3)
        L = c1.number_input('L*', 0.0, 100.0, float(lab0[0]), 0.5, key=_k(f'tL_{name}'))
        a = c2.number_input('a*', -150.0, 150.0, float(lab0[1]), 0.5, key=_k(f'ta_{name}'))
        b = c3.number_input('b*', -150.0, 150.0, float(lab0[2]), 0.5, key=_k(f'tb_{name}'))
        t['lab'] = [L, a, b]
    lab = ce.target_lab(s)
    C, h = ce.lab_to_lch(lab)
    xyz = ce.lab_to_xyz(lab)
    rgb = ce.srgb8(xyz)
    st.caption(f'L* {lab[0]:.1f}・a* {lab[1]:.1f}・b* {lab[2]:.1f}・C* {C:.1f}・h {h:.1f}°　sRGB {ce.hex_of(rgb)}'
               + ('' if ce.in_gamut(xyz, 'srgb') else '（色域外）'))
    lo, hi = s['hue'][name]
    st.markdown(f'**{name}の色相 h の範囲 [°]**（空欄なら色相の条件は判定できない）')
    c1, c2 = st.columns(2)
    lo = c1.number_input('下限', 0.0, 360.0, lo, 1.0, key=_k(f'hlo_{name}'), placeholder='未入力')
    hi = c2.number_input('上限', 0.0, 360.0, hi, 1.0, key=_k(f'hhi_{name}'), placeholder='未入力',
                         help='下限 > 上限なら 0° をまたぐ範囲（赤の 350〜20° など）。')
    s['hue'][name] = [lo, hi]


def _render_criteria(s):
    st.markdown('**判定の条件**（チェックを外した条件は使わない）')
    name = s['target']
    rows = (('hue_on', None, None, '0° の色相 h が目標色の範囲内'),
            ('chroma_on', 'chroma_min', (0.0, 150.0, 1.0), '0° の C* の下限'),
            ('de60_on', 'de60_max', (0.0, 100.0, 0.5), 'ΔE₀₀(0°→60°) の上限'),
            ('light_on', 'light', (0.0, 100.0, 1.0), f'0° の L* の下限（{name}）'),
            ('robust_on', 'robust_max', (0.0, 100.0, 0.5), '寸法のばらつき ΔE₀₀ の上限'))
    for on, val, rng, label in rows:
        c1, c2 = st.columns([3, 2])
        s[on] = c1.checkbox(label, s[on], key=_k(on),
                            help='明度の下限は狙う色ごとに持つ（黄は暗いとオリーブ色に見えるので 60、ほかは 30）。'
                                 if val == 'light' else None)
        if val == 'light':   # 色ごとの値（色相の範囲と同じ）
            s['light'][name] = c2.number_input(label, rng[0], rng[1], ce.light_min(s), rng[2], key=_k(f'light_{name}'),
                                               label_visibility='collapsed', disabled=not s[on])
        elif val:
            s[val] = c2.number_input(label, rng[0], rng[1], float(s[val]), rng[2], key=_k(val),
                                     label_visibility='collapsed', disabled=not s[on])
    s['judge_pol'] = st.radio('判定に使う偏光', list(_JUDGE_POL), index=list(_JUDGE_POL).index(s['judge_pol']),
                              format_func=_JUDGE_POL.get, horizontal=True, key=_k('judge_pol'),
                              help='C* の条件は依頼どおり「偏光なし（s と p の平均）」が初期値。直線偏光で計算した 2D の'
                                   '結果は、その偏光で判定する。')
    st.markdown('**ピークの検出**')
    c1, c2, c3 = st.columns(3)
    s['peak_height'] = c1.number_input('最小の高さ R', 0.0, 1.0, float(s['peak_height']), 0.01, key=_k('ph'))
    s['peak_prominence'] = c2.number_input('最小のプロミネンス', 0.0, 1.0, float(s['peak_prominence']), 0.01,
                                           key=_k('pp'), help='周りの谷からの高さ。小さな凹凸をピークと数えないため。')
    s['peak_distance_nm'] = c3.number_input('最小の間隔 [nm]', 0.0, 400.0, float(s['peak_distance_nm']), 5.0,
                                            key=_k('pd'))


def render_settings():
    s = settings()
    with st.expander('⚙ 評価の設定（目標色・判定の条件・ピークの検出）'):
        c1, c2 = st.columns(2)
        with c1:
            _render_target(s)
        with c2:
            _render_criteria(s)
        st.button('初期値に戻す', key=_k('reset'), on_click=_reset)
    return s


# ---------------------------------------------------------------- 表

def _fmt(v, f):
    return '—' if v is None or (isinstance(v, float) and np.isnan(v)) else f.format(v)


def _color_cell(hexes):
    def style(col):
        return [f'background-color: {h}; color: {"#000" if _light(h) else "#fff"}' if h else '' for h in hexes]
    return style


def _light(h):
    r, g, b = (int(h[i:i + 2], 16) for i in (1, 3, 5))
    return 0.299 * r + 0.587 * g + 0.114 * b > 140


def _styled(df, color_col, fmts):
    hexes = list(df[color_col])
    sty = df.style.apply(_color_cell(hexes), subset=[color_col])
    return sty.format({c: (lambda v, f=f: _fmt(v, f)) for c, f in fmts.items() if c in df.columns})


def _pol_name(p):
    return ce.POL_LABEL.get(p, p)


def _main_table(rows, target):
    df = pd.DataFrame([{
        '角度': f"{r['theta_deg']:g}°", '偏光': _pol_name(r['pol']), '色': r['hex'],
        'L*': r['L'], 'a*': r['a'], 'b*': r['b'], 'C*': r['C'], 'h [°]': r['h'], 'Y [%]': r['Y'],
        f'ΔE₀₀ 目標（{target}）': r['dE00_target'], 'ΔE₀₀ 0°から': r['dE00_from_0'], 'Δh 0°から': r['dh_from_0'],
        'ΔL* 0°から': r['dL_from_0'], 'ΔC* 0°から': r['dC_from_0'], 'ΔE₀₀ s↔p': r['dE00_s_p'],
        'sRGB (0〜255)': f"{r['sR']}, {r['sG']}, {r['sB']}", '色域': gamut_text(r)} for r in rows])
    f1, fs = '{:.1f}', '{:+.1f}'
    return _styled(df, '色', {'L*': f1, 'a*': f1, 'b*': f1, 'C*': f1, 'h [°]': f1, 'Y [%]': '{:.2f}',
                             f'ΔE₀₀ 目標（{target}）': '{:.2f}', 'ΔE₀₀ 0°から': '{:.2f}', 'Δh 0°から': fs,
                             'ΔL* 0°から': fs, 'ΔC* 0°から': fs, 'ΔE₀₀ s↔p': '{:.2f}'})


def gamut_text(r):
    """どの色域に入るか（sRGB に入れば広い色域にも入る）。"""
    if not r['out_of_gamut']:
        return 'sRGB 内'
    wide = [n for k, n in (('in_p3', 'P3'), ('in_adobe', 'Adobe RGB')) if r[k]]
    return f"sRGB 外（{'・'.join(wide)} 内）" if wide else 'sRGB 外（P3・Adobe RGB にも入らない）'


def _shape_table(rows):
    df = pd.DataFrame([{
        '角度': f"{r['theta_deg']:g}°", '偏光': _pol_name(r['pol']), '色': r['hex'],
        '刺激純度': r['excitation_purity'], '主波長 [nm]': r['dominant_wl_nm'], '補色主波長 [nm]': r['complementary_wl_nm'],
        'x': r['x'], 'y': r['y'], 'ピーク [nm]': r['peak_wl_nm'], 'ピーク R': r['peak_R'],
        'FWHM [nm]': r['fwhm_nm'], 'サブピーク比': r['subpeak_ratio'], 'ピークの数': r['n_peaks'],
        '注意': '、'.join(n for n, c in (('メインピークが範囲の端', r['peak_at_edge']),
                                        ('半値まで下がる前に範囲の端', r['fwhm_edge'])) if c)} for r in rows])
    return _styled(df, '色', {'刺激純度': '{:.3f}', '主波長 [nm]': '{:.1f}', '補色主波長 [nm]': '{:.1f}', 'x': '{:.4f}',
                             'y': '{:.4f}', 'ピーク [nm]': '{:g}', 'ピーク R': '{:.3f}', 'FWHM [nm]': '{:.1f}',
                             'サブピーク比': '{:.3f}'})


def _render_verdict(j, target):
    head = f"**{j['verdict']}**（狙う色: {target}、{_pol_name(j['pol'])}で判定）"
    body = '\n'.join(f"- {_MARK[ok]} {name}: {text}" for name, ok, text in j['checks'])
    fn = {'合格': st.success, '不合格': st.error}.get(j['verdict'], st.info)   # 判定できない・条件なしは情報の枠
    fn(head + ('\n' + body if body else '　判定の条件がすべてオフです。'))


def _csv(df):
    return df.to_csv(index=False).encode('utf-8-sig')   # Excel で開いても文字化けしない


def _stamp():
    return datetime.datetime.now().strftime('%Y%m%d%H%M%S')


# ---------------------------------------------------------------- パネル

def render_panel(design, key, robust=None):
    """色見本の下に出す「発色の評価」。key は画面ごとに違う文字列（ウィジェットの key に使う）。
    robust は寸法のばらつきの計算: {'kinds': {種類: 名前}, 'run': fn(kinds, delta, progress_cb) → 結果,
    'id': この計算結果に固有の文字列, 'disabled': 使えない理由（None なら使える）}。None なら計算できない画面。"""
    st.markdown('#### 🎨 発色の評価')
    s = render_settings()
    if robust is not None:   # この画面で計算したものがあれば、記録に入っていたものより優先する
        fresh = st.session_state.get('ce_robust', {}).get(robust['id'])
        if fresh is not None:
            design = dict(design, robust=fresh)
    ev = ce.evaluate_design(design, s)
    for n in ev['notes']:
        st.caption(n)
    if ev['coverage_ok'] and ev['rows']:
        _render_verdict(ev['judge'], s['target'])
        st.caption(f"光の成分: {design['component']}。h は C* が {ce.CHROMA_FOR_HUE:g} 未満だとほぼ意味を持たない"
                   '（無彩色）。Δh は −180〜180° に折り返した符号付きの値（+ は反時計回り: 青 → 紫 → 赤 の向き）。'
                   'ΔE₀₀ s↔p は同じ角度の s 偏光と p 偏光の色の差（偏光によって色がどれだけ割れるか）。')
        t1, t2, t3, t4 = st.tabs(['色の三属性・角度による変化', '色純度・スペクトルの形', 'xy 色度図', '寸法のばらつき'])
        with t1:
            st.dataframe(_main_table(ev['rows'], s['target']), hide_index=True)
            st.caption('色域: sRGB に入らない色は、色見本では切り捨てて表示している。Display P3（最近のスマートフォンや'
                       'ノート PC の画面）・Adobe RGB（印刷用の広い色域）に入れば、その機器なら切り捨てずに見せられる。')
        with t2:
            st.dataframe(_shape_table(ev['rows']), hide_index=True)
            st.caption('刺激純度: xy 色度図で、白色点（D65）から色度点までの距離 ÷ 白色点からスペクトル軌跡（紫の線を含む）'
                       'までの距離。色度点が紫の線の側なら主波長の代わりに補色主波長を出す。ピークは計算した波長の点のまま'
                       '（380〜780 nm）探す。')
        with t3:
            st.plotly_chart(chromaticity_fig([(design, ev)], s), key=f'ce_xy_{key}')
            st.caption('判定に使う偏光の、0° の色（大きい点）から 30°・60° への動き（矢印）。図の右上のカメラのボタンで'
                       'PNG に保存できる。')
        with t4:
            _render_robust(design, ev, robust, key)
        c1, c2, c3 = st.columns([3, 2, 2], vertical_alignment='bottom')
        name = c1.text_input('比較リストに入れる名前', design['name'], key=f'ce_name_{key}')
        if c2.button('➕ 比較リストに追加', key=f'ce_add_{key}', width='stretch'):
            add_to_compare(dict(design, name=name or design['name']))
            st.toast(f'「{name}」を比較リストに追加しました')
        c3.download_button('この設計の指標 CSV', _csv(ce.long_table([(dict(design, name=name), ev)], s)),
                           f'color_eval_{_stamp()}.csv', 'text/csv', key=f'ce_csv_{key}', width='stretch')
    elif ev['coverage_ok']:
        st.info('評価できるスペクトルがありません（計算が途中で止まっている可能性があります）。')
    render_compare_list(key)


# ---------------------------------------------------------------- 寸法のばらつき

def _robust_table(rob):
    df = pd.DataFrame([{'ずらし方': c['label'], '色': c['hex'], 'ΔE₀₀（元の色から）': c['dE00'], 'Δh': c['dh'],
                        'ΔL*': c['dL'], 'ΔC*': c['dC'], 'L*': c['L'], 'C*': c['C'], 'h [°]': c['h']}
                       for c in rob['cases']])
    fs = '{:+.1f}'
    return _styled(df, '色', {'ΔE₀₀（元の色から）': '{:.2f}', 'Δh': fs, 'ΔL*': fs, 'ΔC*': fs, 'L*': '{:.1f}',
                             'C*': '{:.1f}', 'h [°]': '{:.1f}'})


def _render_robust(design, ev, robust, key):
    rob = ev.get('robust')
    st.caption('寸法を ±Δ nm ずらして計算し直し、元の色（評価に使った角度・判定に使う偏光）との ΔE₀₀ を出す。'
               '作ったときに寸法が少しずれても、狙いの色から外れにくい設計かが分かる。')
    if rob is not None:
        st.markdown(f"**最大 ΔE₀₀ = {rob['max_dE00']:.2f}**（±{rob['delta_nm']:g} nm、{rob['theta_deg']:g}°、"
                    f"{_pol_name(rob['pol'])}）" + ('　— 記録に保存されていた結果' if rob.get('saved') else ''))
        st.dataframe(_robust_table(rob), hide_index=True)
        for n in rob['skipped']:
            st.caption(f'計算しなかったもの: {n}')
    if robust is None:
        if rob is None:
            st.info('寸法をずらした計算は、1D・2D の計算画面と解析記録の画面でできる。')
        return
    c1, c2, c3 = st.columns([2, 3, 2], vertical_alignment='bottom')
    delta = c1.number_input('ずらす量 Δ [nm]', 0.5, 100.0, 5.0, 0.5, key=f'ce_rb_d_{key}')
    kinds = c2.multiselect('ずらす寸法', list(robust['kinds']), default=list(robust['kinds']),
                           format_func=robust['kinds'].get, key=f'ce_rb_k_{key}')
    n = 2 * len(kinds)
    clicked = c3.button(f'▶ 計算する（{n} 回）', key=f'ce_rb_go_{key}', disabled=bool(robust.get('disabled')) or not kinds,
                   help=robust.get('disabled') or '同じ波長・次数・偏光で、ずらし方ごとに 1 回ずつ計算する。', width='stretch')
    if robust.get('disabled'):
        st.caption(robust['disabled'])
    elif robust.get('note'):
        st.caption(robust['note'])
    if clicked:
        bar = st.progress(0.0, text='寸法をずらして計算中')

        def cb(done, total):
            bar.progress(min(1.0, done / total) if total else 0.0, text=f'寸法をずらして計算中 {done}/{total} 点')
        try:
            res = robust['run'](kinds, float(delta), cb)
        except Exception as e:   # 計算できない構造（重なりなど）は、画面に理由を出す
            bar.empty()
            st.error(f'計算できませんでした: {e}')
            return
        st.session_state.setdefault('ce_robust', {})[robust['id']] = res
        st.rerun()


# ---------------------------------------------------------------- xy 色度図

_GAMUT_STYLE = {'sRGB': dict(color='#1f6f8b', dash='solid'), 'Display P3': dict(color='#b0721a', dash='dash'),
                'Adobe RGB': dict(color='#7a5cc4', dash='dot')}


def chromaticity_fig(items, s):
    """xy 色度図: スペクトル軌跡・sRGB・P3・Adobe RGB と、設計ごとの 0° の色と 30°・60° への動き。"""
    import plotly.graph_objects as go
    o = ce.chromaticity_outline()
    fig = go.Figure()
    lx, ly = list(o['locus_xy'][:, 0]) + [o['locus_xy'][0, 0]], list(o['locus_xy'][:, 1]) + [o['locus_xy'][0, 1]]
    fig.add_trace(go.Scatter(x=lx, y=ly, mode='lines', line=dict(color='#555', width=1.5), name='スペクトル軌跡',
                             hoverinfo='skip'))
    marks = [w for w in (450, 470, 490, 500, 520, 540, 560, 580, 600, 620) if w in set(o['locus_wl'].astype(int))]
    idx = [int(np.argmin(np.abs(o['locus_wl'] - w))) for w in marks]
    fig.add_trace(go.Scatter(x=o['locus_xy'][idx, 0], y=o['locus_xy'][idx, 1], mode='markers+text',
                             text=[str(w) for w in marks], textposition='middle left', marker=dict(size=4, color='#555'),
                             textfont=dict(size=10, color='#666'), showlegend=False, hoverinfo='skip'))
    for name, tri in o['gamuts'].items():
        fig.add_trace(go.Scatter(x=list(tri[:, 0]) + [tri[0, 0]], y=list(tri[:, 1]) + [tri[0, 1]], mode='lines',
                                 line=dict(width=1.3, **_GAMUT_STYLE[name]), name=name, hoverinfo='skip'))
    fig.add_trace(go.Scatter(x=[o['white'][0]], y=[o['white'][1]], mode='markers', name='D65',
                             marker=dict(symbol='x', size=9, color='#333')))
    for i, (d, ev) in enumerate(items):
        if not ev.get('rows'):
            continue
        pol = (ev['judge'] or {}).get('pol') or ce.judge_pol(ev['rows'], s['judge_pol'])
        rows = [r for r in ev['rows'] if r['pol'] == pol]
        if not rows:
            continue
        nm = f"{i + 1}. {d['name']}" if len(items) > 1 else d['name']
        fig.add_trace(go.Scatter(
            x=[r['x'] for r in rows], y=[r['y'] for r in rows], mode='lines+markers', name=nm,
            line=dict(color='#888', width=1), text=[f"{nm} {r['theta_deg']:g}°" for r in rows],
            marker=dict(size=[14 if abs(r['theta_deg']) < 0.5 else 9 for r in rows], color=[r['hex'] for r in rows],
                        line=dict(color='#222', width=1)),
            hovertemplate='%{text}<br>x %{x:.4f}, y %{y:.4f}<extra></extra>'))
        for a, b in zip(rows, rows[1:]):
            fig.add_annotation(x=b['x'], y=b['y'], ax=a['x'], ay=a['y'], xref='x', yref='y', axref='x', ayref='y',
                               showarrow=True, arrowhead=3, arrowsize=1, arrowwidth=1.2, arrowcolor='#444', text='')
    fig.update_layout(height=560, margin=dict(l=40, r=10, t=30, b=40), legend=dict(orientation='h', y=-0.12),
                      xaxis=dict(title='x', range=[0, 0.8], dtick=0.1, constrain='domain'),
                      yaxis=dict(title='y', range=[0, 0.9], dtick=0.1, scaleanchor='x', scaleratio=1))
    return fig


# ---------------------------------------------------------------- 比較リスト

def add_to_compare(design):
    st.session_state.setdefault(_COMPARE, []).append(copy.deepcopy(design))


def _remove(key):
    drop = set(st.session_state.get(f'ce_drop_{key}') or [])
    st.session_state[_COMPARE] = [d for i, d in enumerate(st.session_state.get(_COMPARE, [])) if i not in drop]


def _clear():
    st.session_state[_COMPARE] = []


def render_compare_list(key):
    items = st.session_state.get(_COMPARE, [])
    with st.expander(f'📋 設計の比較リスト（{len(items)} 件）', expanded=False):
        if not items:
            st.caption('上の「➕ 比較リストに追加」で、今の計算結果や解析記録の設計をためると、ここに 1 つの表で並ぶ。'
                       '列の見出しを押すと並べ替えられる。アプリを閉じると消えるので、残したい結果は解析記録に保存する。')
            return
        s = settings()
        evs = [(d, ce.evaluate_design(d, s)) for d in items]
        df = pd.DataFrame([{'No.': i + 1, **ce.summary_row(d, ev, s)} for i, (d, ev) in enumerate(evs)])
        df = df.drop(columns=[c for c in ('ばらつき ΔE₀₀ max',) if df[c].isna().all()])   # 誰も計算していなければ出さない
        nums = {c: '{:.2f}' if 'ΔE' in c else '{:+.1f}' if c.startswith('Δ') else '{:.3f}'
                if c in ('刺激純度', 'ピーク R', 'サブピーク比') else '{:.1f}'
                for c in df.columns if df[c].dtype.kind == 'f'}
        st.dataframe(_styled(df, '色 0°', nums), hide_index=True)
        st.caption(f"各設計の 0° と、判定に使う偏光（{_JUDGE_POL[s['judge_pol']]}）の値。目標色・判定の条件は上の設定で"
                   '変えられ、表はすぐに計算し直される。')
        st.plotly_chart(chromaticity_fig(evs, s), key=f'ce_cmp_xy_{key}')
        st.caption('xy 色度図: 各設計の 0° の色（大きい点）から 30°・60° への動き（矢印）。凡例の番号は表の No.。')
        c1, c2, c3 = st.columns(3)
        c1.download_button('比較の表 CSV（1 行 = 1 設計）', _csv(df), f'color_compare_{_stamp()}.csv', 'text/csv',
                           key=f'ce_cmp_csv_{key}', width='stretch')
        c2.download_button('全指標 CSV（1 行 = 1 設計 × 1 角度 × 1 偏光）', _csv(ce.long_table(evs, s)),
                           f'color_eval_all_{_stamp()}.csv', 'text/csv', key=f'ce_all_csv_{key}', width='stretch')
        rt = ce.robust_table(evs)
        c3.download_button('寸法のばらつき CSV（1 行 = 1 つのずらし方）', _csv(rt), f'color_robust_{_stamp()}.csv',
                           'text/csv', key=f'ce_rb_csv_{key}', width='stretch', disabled=rt.empty,
                           help=None if not rt.empty else '寸法のばらつきを計算した設計がリストに無い。')
        c1, c2, c3 = st.columns([4, 1, 1], vertical_alignment='bottom')
        c1.multiselect('リストから外す設計', list(range(len(items))), key=f'ce_drop_{key}',
                       format_func=lambda i: f"{i + 1}. {items[i]['name']}")
        c2.button('外す', key=f'ce_rm_{key}', on_click=_remove, args=(key,), width='stretch')
        c3.button('全部消す', key=f'ce_clr_{key}', on_click=_clear, width='stretch')
