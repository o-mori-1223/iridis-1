"""2D モードの「🎯 逆設計」のタブ: Mie 共鳴の粒子（誘電体の円柱・球を 1 段、正方・六方格子に並べたもの）を、目標の
色や反射スペクトルから探す。回折が出ない周期に限る（RCWA2D/inverse/families/particles.py）。"""
from dataclasses import asdict

import numpy as np
import streamlit as st

from RCWA2D.inverse import runner
from RCWA2D.inverse.families.particles import Medium, Particles
from RCWA2D.material_spec import resolve_nk_fn
from RCWA2D.structure_builder import ENV_MATERIAL, SUBST_MATERIAL

from . import inverse_app as ia
from .common import build_nk_fn_map

_SHAPE = {'disk': '円柱', 'sphere': '球'}
_LATTICE = {'square': '正方格子', 'hex': '六方格子'}
_SIDE = {'none': '制限しない', 'env': '空気側には出ない（基板側は許す）', 'both': '空気側にも基板側にも出ない'}
_MED_SRC = {'none': 'なし（環境）', 'nk': 'nk ファイル', 'custom': 'n, k を入力'}
_MED_HEIGHT = {'top': '粒子の上端まで', 'ratio': '粒子の高さの割合', 'nm': '高さを指定'}
_SUBST_LABEL = '基板と同じ'
# 寸法の好み: キー → (表示, 特徴量, 向き)。'none' なら今までどおり（ずれだけで並べる）
_PREF = {'none': ('なし（ずれだけで選ぶ）', None, None), 'gap_min': ('すき間を小さく', 'gap', 'min'),
         'gap_max': ('すき間を大きく', 'gap', 'max'), 'height_min': ('高さを低く', 'height', 'min'),
         'pitch_min': ('周期を短く', 'pitch', 'min'), 'fill_max': ('充填率を大きく', 'fill', 'max')}


def _preference_settings(shape):
    """「寸法の好み」の入力欄 → runner.Preference（なしなら None）。"""
    ss = st.session_state
    spectrum = ss.get('inv_kind') == 'spectrum'
    c1, c2 = st.columns([3, 2])
    with c1:
        key = st.selectbox('寸法の好み', list(_PREF), format_func=lambda k: _PREF[k][0], key='inv_mie_pref',
                           help='ずれが右の「許容するずれ ε」以内に収まる候補の中で、この向きに一番寄ったものを選ぶ'
                                '（ε 以内の候補が無ければ、今までどおりずれの小さい順）。探索の途中でも、この向きへ寸法を寄せる'
                                '段階が入るので、時間は 2〜3 割長くなる。\n\n'
                                '最後に残った候補は、さらに細かい計算（円柱は NumBasis 301）でも確かめる。すき間が狭いと値が'
                                '定まらないことがあり、2 つの値の差が ΔE₀₀ 1 を超える候補は「収束していない」として許容内から外す。')
    if key == 'none':
        return None
    if key == 'height_min' and shape == 'sphere':
        st.caption('球の高さは直径なので、「高さを低く」は直径を小さくする向きになります。')
    with c2:
        if spectrum:
            eps = st.number_input('許容するずれ ε（RMSE %）', 0.1, 50.0, step=0.5, key='inv_mie_eps_spec')
        else:
            eps = st.number_input('許容するずれ ε（ΔE₀₀）', 0.1, 50.0, step=0.5, key='inv_mie_eps',
                                  help='ΔE₀₀ の目安: 1 未満 = 並べても差がほぼ分からない、2〜3 = 並べると分かる。')
    _, feat, direction = _PREF[key]
    return runner.Preference(feat, direction, float(eps))


def _medium_settings(nk_namelist):
    """「周りの媒質」の入力欄 → Medium（なしなら None）。"""
    ss = st.session_state
    st.markdown('**周りの媒質**', help='粒子の周りを、基板の面から指定の高さまで媒質で埋めた構造を探す（候補ごとに粒子の大きさが'
                                     '変わるので、高さは粒子の上端まで・粒子の高さの割合・決まった高さ のどれかで決める）。'
                                     '媒質が粒子より高ければ、粒子の上を媒質の膜が覆う。')
    c1, c2, c3 = st.columns([2, 2, 2])
    with c1:
        src = st.segmented_control('媒質の材料', list(_MED_SRC), format_func=_MED_SRC.get, required=True,
                                   key='inv_mie_med_src') or 'none'   # 値が無いと None が返ることがある
    if src == 'none':
        return None
    with c2:
        if src == 'nk':
            opts = [_SUBST_LABEL] + list(nk_namelist)
            if ss.get('inv_mie_med_mat') not in opts:
                ss['inv_mie_med_mat'] = 'SiO2' if 'SiO2' in opts else opts[0]
            mat = st.selectbox('媒質の材質', opts, key='inv_mie_med_mat')
            mat = SUBST_MATERIAL if mat == _SUBST_LABEL else mat
        else:
            mat = None
            n1, n2 = st.columns(2)
            with n1:
                st.number_input('媒質 n', 1.0, 10.0, step=0.01, key='inv_mie_med_n')
            with n2:
                st.number_input('媒質 k', 0.0, 10.0, step=0.001, format='%.3f', key='inv_mie_med_k',
                                help='吸収。0 なら透明。波長によって変わる値は、サイドバーの「材料を追加」で nk ファイルにしてから選ぶ。')
    with c3:
        mode = st.segmented_control('媒質の高さ', list(_MED_HEIGHT), format_func=_MED_HEIGHT.get, required=True,
                                    key='inv_mie_med_hm') or 'top'   # 値が無いと None が返ることがある
        value = 1.0
        if mode == 'ratio':
            value = st.number_input('粒子の高さに対する割合', 0.05, 5.0, step=0.05, key='inv_mie_med_ratio',
                                    help='0.5 なら粒子の下半分が埋まる。1 より大きければ、粒子の上を媒質の膜が覆う。')
        elif mode == 'nm':
            value = st.number_input('媒質の高さ h [nm]', 1.0, 5000.0, step=5.0, key='inv_mie_med_h',
                                    help='基板の面から媒質の上面まで。粒子の高さは候補ごとに変わるので、粒子より低い候補は'
                                         '一部だけ、高い候補は上まで覆われる。')
    return Medium(src, mat, ss.get('inv_mie_med_n', 1.45), ss.get('inv_mie_med_k', 0.0), mode, value)


def _seed_settings(shape):
    """「この寸法も候補に入れる」の入力欄 → [{変数の key: 値}]（入れなければ空）。"""
    on = st.checkbox('この寸法も候補に入れる', key='inv_mie_seed_on',
                     help='手で見つけた寸法などを候補に入れ、どの段階でも捨てずに最後まで（収束の確認も）計算して結果に出す。'
                          '探索の途中の粗い計算では、すき間の狭い構造の色が正しく出ず、良い構造が捨てられることがある。')
    if not on:
        return ()
    cols = st.columns(3)
    with cols[0]:
        p = st.number_input('周期 [nm]', 10.0, 2000.0, step=1.0, key='inv_mie_seed_p')
    with cols[1]:
        d = st.number_input('直径 [nm]', 5.0, 2000.0, step=1.0, key='inv_mie_seed_d')
    seed = {'P': float(p), 'D': float(d)}
    if shape == 'disk':
        with cols[2]:
            seed['H'] = float(st.number_input('高さ [nm]', 5.0, 2000.0, step=1.0, key='inv_mie_seed_h'))
    return (seed,)


def _is_metal(fn):
    """可視域のどこかで Re(n²) < 0（金属）か。"""
    return any((complex(fn(w)) ** 2).real < 0 for w in np.arange(400.0, 781.0, 20.0))


def _settings(nk_namelist, target, n_env, nk_subst_fn):
    mats = st.multiselect('粒子の材料', nk_namelist, key='inv_mie_mats',
                          help='複数選ぶと 1 つずつ全部探す（1 つの構造に使うのは 1 種類）。材料はサイドバーの「材料を追加」で増やせる。'
                               '緑や赤の Mie 共鳴には、シリコンのような高い屈折率が要る。')
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        shape = st.radio('粒子の形', list(_SHAPE), format_func=_SHAPE.get, horizontal=True, key='inv_mie_shape',
                         help='目標の色や反射スペクトルに近い Mie 共鳴の粒子の配列（誘電体の円柱・球を基板の上に 1 段）を探す。'
                              '基板と環境の屈折率はサイドバーの設定を使う。計算は S4（φ = 0）。\n\n'
                              '球は薄い円盤に分けて計算するので、円柱より数倍以上時間がかかる。')
        lattice = st.radio('並べ方', list(_LATTICE), format_func=_LATTICE.get, horizontal=True, key='inv_mie_lattice')
        step = ia.step_input()
    with c2:
        p = st.slider('周期 [nm]', 60, 800, step=10, key='inv_mie_p',
                      help='「回折の条件」で制限すると、上限はさらに短くなる。')
        d = st.slider('直径 [nm]', 20, 600, step=10, key='inv_mie_d')
    with c3:
        h = st.slider('高さ [nm]', 10, 800, step=10, key='inv_mie_h', disabled=shape == 'sphere')
        gap = st.number_input('粒子のすき間の最小 [nm]', 1.0, 300.0, step=5.0, key='inv_mie_gap')
    with c4:
        aspect = st.number_input('高さ ÷ 直径 の上限', 0.2, 10.0, step=0.5, key='inv_mie_aspect', disabled=shape == 'sphere')
        side = st.radio('回折の条件', list(_SIDE), format_func=_SIDE.get, key='inv_mie_side',
                        help='制限しない: 周期は上のスライダーの範囲で探す。色は鏡面反射（R0）で評価するので、'
                             '回折が出る周期でも色の計算は正しい。基板側への回折は空気側から見る色に入らない。'
                             '空気側に出る回折光の量は、候補の詳細に出す（見る向きで色が変わる原因になる）。\n\n'
                             'ほかの 2 つは、Mie 共鳴だけで色を出す構造に絞るための条件。'
                             '周期 < 波長 ÷（出る側の屈折率 ＋ sinθ）に限るので、周期の上限がかなり短くなる'
                             '（基板 n=1.5・0/30/60° で約 160 nm）。')
        wl_min = st.number_input('回折を避ける最短波長 [nm]', 380.0, 500.0, step=10.0, key='inv_mie_wl',
                                 disabled=side == 'none',
                                 help='目の感度が低い 380〜430 nm の回折を許すと、周期を少し長くできる。')
    medium = _medium_settings(nk_namelist)
    pref = _preference_settings(shape)
    seeds = _seed_settings(shape)
    pol, effort, tol = ia.render_common_settings()
    if not mats:
        return mats, None, None, '粒子の材料を 1 つ以上選んでください。'
    nk = build_nk_fn_map(mats)
    metals = [m for m in mats if _is_metal(nk[m])]
    if metals:
        return mats, None, None, f'{"、".join(metals)} は金属なので使えません（Mie 共鳴の逆設計は誘電体だけ）。'
    if medium is not None and medium.material not in (ENV_MATERIAL, SUBST_MATERIAL) and \
            _is_metal(resolve_nk_fn(medium.material)):
        return mats, None, None, '周りの媒質が金属です（可視域で Re(n²) < 0）。誘電体を選んでください。'
    if target is None:
        return mats, None, None, None
    diff = dict(angles_deg=target.angles, n_env=n_env, nk_sub_fn=nk_subst_fn, side=side, wl_min_nm=float(wl_min))
    try:
        fams = [Particles(m, shape, lattice, p, d, h, gap, aspect, step, diff, medium) for m in mats]
    except ValueError as e:
        return mats, None, None, (f'{e} 屈折率の高い基板では、基板側に回折が出ない周期がとても短くなります。「回折の条件」を'
                                         '「空気側には出ない（基板側は許す）」にするか、角度・基板・直径の下限を見直してください。')
    rng = f'探す周期: {fams[0].variables[0].lo:g}〜{fams[0].variables[0].hi:.0f} nm'
    if side == 'none':
        st.caption(f'回折で周期を制限しない。{rng}')
    else:
        st.caption(f'回折が出ない周期の上限: {fams[0].p_limit:.0f} nm（{"・".join(f"{a:g}°" for a in target.angles)}、'
                   f'{_LATTICE[lattice]}）。{rng}')
    if seeds:
        x = runner.seed_points(fams[0], seeds)[0]
        got = dict(zip([v.key for v in fams[0].variables], x))
        if any(abs(got[k] - v) > 1e-6 for k, v in seeds[0].items()):
            st.warning('入れた寸法が探す範囲（周期・直径・すき間の最小・刻み）から外れているので、'
                       + '・'.join(f'{v.label} {got[v.key]:g}' for v in fams[0].variables) + ' nm に直して計算します。')
    s = runner.Settings(pol=pol, effort=effort, tol=tol, preference=pref, seeds=tuple(seeds))
    ia.time_caption(fams, target, s)
    return mats, fams, s, None


def render_inverse_mie_tab(nk_namelist, n_env, subst_label, nk_subst_fn, blocked=None):
    flash = st.session_state.pop('inv_flash', None)
    if flash:
        st.success(flash)
    ia.collect_job('inv_job_2d', 'inv2d')
    ia.restore_inputs(nk_namelist)
    target, desc, err = ia.render_target()
    st.divider()
    mats, fams, settings, err2 = _settings(nk_namelist, target, n_env, nk_subst_fn)
    ia.remember_inputs()
    if err:
        st.caption(err)
    if err2:
        st.error(err2)

    def start():
        nk = build_nk_fn_map(mats)
        for fam in fams:   # 周りの媒質（n, k の入力なら "1.45+0j" の名前）
            for m in fam.materials:
                if m not in nk:
                    nk[m] = resolve_nk_fn(m)
        ss = st.session_state
        med = fams[0].medium
        pref = settings.preference
        meta = {**ia.target_meta(target, desc), 'subst': subst_label, 'n_env': float(np.real(n_env)), 'materials': list(mats),
                'settings': {**vars(settings), 'preference': asdict(pref) if pref is not None else None},
                'preference': ({**asdict(pref), 'label': pref.label()} if pref is not None else None),
                'step_nm': float(ss['inv_tstep']), 'family': fams[0].name,
                'family_label': f'Mie 共鳴の{_SHAPE[ss["inv_mie_shape"]]}（{_LATTICE[ss["inv_mie_lattice"]]}）'
                                + (f'・{med.label()}' if med is not None else '')}
        ia.start_job('inv_job_2d', meta, lambda cb, stop: runner.search(fams, target, nk, n_env, nk_subst_fn, settings,
                                                                       progress_cb=cb, stop_event=stop))

    ia.render_run('inv_job_2d', 'inv2d', not err and not err2 and settings is not None, start, nk_subst_fn, n_env, blocked)
