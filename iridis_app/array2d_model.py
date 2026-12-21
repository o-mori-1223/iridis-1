"""2Dモードの層構成（UIの array_layers / 基板段差）を、S4 2D backend
（RCWA2D.rcwa_s4_array2d_backend）の layers 形式に変換する純粋関数群。Streamlit 非依存。

UI側の層仕様（top-first のリスト）:
  film   : {'type':'film',   'material', 'thickness_nm'}
  disk   : {'type':'disk',   'material', 'bg_material', 'thickness_nm', 'radius_nm', 'cx_nm', 'cy_nm'}
  sphere : {'type':'sphere', 'material', 'bg_material', 'radius_nm', 'n_slices', 'cx_nm', 'cy_nm'}
  hemisphere : sphere と同じキー（平らな面を下にしたドーム形、高さ = 半径）
  hcylinder : {'type':'hcylinder', 'material', 'bg_material', 'radius_nm', 'length_nm', 'axis'('x'|'y'),
               'infinite'(bool: 軸方向の周期いっぱい＝無限に長い棒), 'n_slices', 'cx_nm', 'cy_nm'}
               横に倒したシリンダー（高さ = 直径）
  pair   : {'type':'pair', 'a': <film|disk>, 'b': <film|disk>, 'n_pairs'}
  opal   : {'type':'opal', 'material', 'bg_material', 'radius_nm', 'n_layers', 'dz_nm', 'a_nm', 'stacking'}
           球を最密に n_layers 層積んだフォトニック結晶。stacking は積み方（'AB' = 六方最密 hcp、'ABC' = 面心立方 fcc、
           または 'ABACBC' のような A・B・C の並び。下から。無ければ 'ABC'）。六方格子でだけ使え、層の間隔は a√(2/3)。
           a_nm は高さの表示用に控えた格子定数（S4 に渡す層は、build_layers に渡した格子から作る）。
           dz_nm は S4 に渡す薄い層の厚さの上限（上下の球がかみ合うので、球ごとではなく全体を同じ厚さで切る）。

粒子の層（disk / sphere / hemisphere / hcylinder）は、周りを埋める媒質 'medium' を持てる:
  {'source': 'none'|'nk'|'custom', 'material'（source='nk'。SUBST_MATERIAL も可）, 'n', 'k'（source='custom'）,
   'height_mode': 'top'（粒子の上端まで）|'nm'（height_nm で指定）, 'height_nm'}
高さは粒子の層の下端から媒質の上面まで。粒子より高ければ、粒子の上に媒質の平坦膜ができる。
'medium' の無い層（古い記録・ペア繰り返しの円盤）は、bg_material を粒子と同じ高さの媒質として扱う（従来どおり）。
"""
import functools
import json

import numpy as np

from RCWA2D import curved_multilayer
from RCWA2D.material_spec import custom_material_name, resolve_nk_fn
from RCWA2D.rcwa_s4_array2d_backend import (fill_medium, hcylinder_rect_layers, hemisphere_disk_layers,
                                            opal_disk_layers, opal_layer_spacing_nm, sphere_disk_layers)
from RCWA2D.structure_builder import ENV_MATERIAL, SUBST_MATERIAL, regions_to_layers_2d

PREVIEW_PALETTE = ['#c0392b', '#2980b9', '#27ae60', '#f39c12', '#8e44ad',
                   '#16a085', '#d35400', '#7f8c8d']


def lattice_vectors_nm(pitch_x_nm, pitch_y_nm, gamma_deg):
    """(a1, a2) を nm の np.array 2本で返す（rcwa_s4_array2d_backend.lattice_vectors_um と同じ規約。
    a1=(pitch_x,0), a2=pitch_y を gamma_deg 回転）。"""
    g = np.radians(gamma_deg)
    return np.array([pitch_x_nm, 0.0]), np.array([pitch_y_nm * np.cos(g), pitch_y_nm * np.sin(g)])


def nearest_neighbor_dist_nm(a1, a2):
    """格子点間の最短距離（円盤/球が隣の周期像と重ならない上限半径 = この値/2）。
    正方・矩形格子なら min(|a1|,|a2|)、六方格子なら |a1|=|a2|=|a1-a2|。"""
    return min(float(np.linalg.norm(v)) for v in (a1, a2, a1 - a2))


def expand_layer_spec(lyr):
    """'pair' 型は A/B を n_pairs 回繰り返した実体(film/disk)のリストに展開する。
    それ以外はそのまま1要素のリスト。"""
    if lyr['type'] != 'pair':
        return [lyr]
    return [lyr[k] for _ in range(int(lyr['n_pairs'])) for k in ('a', 'b')]


PARTICLE_TYPES = ('disk', 'sphere', 'hemisphere', 'hcylinder', 'opal')


def hcylinder_length_nm(sub, a1, a2):
    """横倒しシリンダーの長さ。infinite なら軸方向の周期（端が隣の周期像とつながる）。
    y 方向の無限長は a2 が y 方向（矩形格子）のときだけ定義できる。"""
    if not sub.get('infinite'):
        return float(sub['length_nm'])
    if sub['axis'] == 'x':
        return float(np.linalg.norm(a1))
    if abs(float(a2[0])) > 1e-6:
        raise ValueError("y 方向に無限に長い棒は、格子の角度 90°（矩形格子）のときだけ作れます")
    return abs(float(a2[1]))


def hcylinder_footprint_nm(sub, a1, a2):
    """真上から見た外形の半幅 (hw_x, hw_y)。"""
    half_len, r = 0.5 * hcylinder_length_nm(sub, a1, a2), float(sub['radius_nm'])
    return (half_len, r) if sub['axis'] == 'x' else (r, half_len)


def hcylinder_overlaps(sub, a1, a2):
    """真上から見た外形（長方形）が隣の周期像と重なるか。同じ大きさの軸並行な長方形どうしは、
    中心のずれ v が |v_x| < 2hw_x かつ |v_y| < 2hw_y のとき重なる（ちょうど接するのは可）。"""
    hx, hy = hcylinder_footprint_nm(sub, a1, a2)
    for i in range(-4, 5):
        for j in range(-4, 5):
            if i == 0 and j == 0:
                continue
            v = i * np.asarray(a1) + j * np.asarray(a2)
            if abs(v[0]) < 2 * hx - 1e-6 and abs(v[1]) < 2 * hy - 1e-6:
                return True
    return False


def particle_height_nm(sub):
    """粒子そのもの（媒質の膜を除く）の高さ。平坦膜は厚さ。"""
    if sub['type'] in ('sphere', 'hcylinder'):
        return 2.0 * sub['radius_nm']
    if sub['type'] == 'opal':
        a = float(sub.get('a_nm') or 2.0 * sub['radius_nm'])
        return 2.0 * sub['radius_nm'] + (int(sub['n_layers']) - 1) * opal_layer_spacing_nm(a)
    if sub['type'] == 'hemisphere':
        return sub['radius_nm']
    return sub.get('thickness_nm', 0.0)


def is_custom_material(name):
    """custom_material_name で作った（数値として読める）材料名か。"""
    if not isinstance(name, str) or name in (ENV_MATERIAL, SUBST_MATERIAL):
        return False
    try:
        complex(name)
    except ValueError:
        return False
    return True


def material_label(name, subst_label=None):
    """画面・凡例に出す材料の名前。"""
    if name == ENV_MATERIAL:
        return '環境と同じ'
    if name == SUBST_MATERIAL:
        return f'基板と同じ（{subst_label}）' if subst_label else '基板と同じ'
    if is_custom_material(name):
        c = complex(name)
        return f'n={c.real:g}, k={c.imag:g}'
    return name


def medium_of(sub):
    """粒子の層の周りの媒質 →（材料名, 高さ nm）。媒質が無ければ None。"""
    if sub['type'] not in PARTICLE_TYPES:
        return None
    m = sub.get('medium')
    if m is None:   # 従来の「この層の背景材質」= 粒子と同じ高さまでの媒質
        bg = sub.get('bg_material', ENV_MATERIAL)
        return None if bg == ENV_MATERIAL else (bg, particle_height_nm(sub))
    src = m.get('source', 'none')
    if src == 'none':
        return None
    h = particle_height_nm(sub) if m.get('height_mode', 'top') == 'top' else float(m.get('height_nm') or 0.0)
    if h <= 0.0:
        return None
    name = custom_material_name(m.get('n', 1.0), m.get('k', 0.0)) if src == 'custom' else m['material']
    return name, h


def layer_thickness_nm(sub):
    """層の高さ。媒質が粒子より高ければ、媒質の上面まで。"""
    h = particle_height_nm(sub)
    med = medium_of(sub)
    return max(h, med[1]) if med else h


def _register_nk(name, nk_fn_map):
    """ENV/SUBST（「環境と同じ」「基板と同じ」）は backend が常に nk_env_fn/nk_subst_fn を
    使うので登録不要。"""
    if name not in (ENV_MATERIAL, SUBST_MATERIAL) and name not in nk_fn_map:
        nk_fn_map[name] = resolve_nk_fn(name)


def _append_backend_layers(sub, layers, nk_fn_map, lattice=None):
    """film/disk/sphere/hemisphere/hcylinder 1個分を backend の layers 形式に変換して append する。"""
    if sub['type'] == 'film':
        layers.append({'thickness_nm': float(sub['thickness_nm']),
                       'bg_material': sub['material'], 'disks': []})
        _register_nk(sub['material'], nk_fn_map)
        return
    cx, cy = float(sub.get('cx_nm', 0.0)), float(sub.get('cy_nm', 0.0))
    if sub['type'] == 'opal':
        if lattice is None:
            raise ValueError("フォトニック結晶には格子ベクトルが必要です")
        sub = dict(sub, a_nm=float(np.linalg.norm(lattice[0])))   # 媒質の高さ（粒子の上端まで）を今の格子で
        part = opal_disk_layers(float(sub['radius_nm']), lattice[0], lattice[1], int(sub['n_layers']), sub['material'],
                                float(sub.get('dz_nm', 10.0)), bg_material=ENV_MATERIAL,
                                stacking=sub.get('stacking', 'ABC'))
    elif sub['type'] == 'disk':
        part = [{
            'thickness_nm': float(sub['thickness_nm']), 'bg_material': ENV_MATERIAL,
            'disks': [{'material': sub['material'], 'cx_nm': cx, 'cy_nm': cy,
                       'radius_nm': float(sub['radius_nm'])}],
        }]
    elif sub['type'] == 'hcylinder':   # staircase近似（矩形）。原点中心で返すのでずらす
        if sub.get('infinite') and lattice is None:
            raise ValueError("無限に長い棒には格子ベクトルが必要です")
        length = hcylinder_length_nm(sub, *lattice) if lattice is not None else float(sub['length_nm'])
        part = hcylinder_rect_layers(float(sub['radius_nm']), length, sub['axis'], sub['material'],
                                     int(sub['n_slices']), bg_material=ENV_MATERIAL)
        for L in part:
            for r in L['rects']:
                r['cx_nm'] += cx
                r['cy_nm'] += cy
    else:  # sphere / hemisphere（staircase近似。常に原点中心で返すので必要ならずらす）
        slicer = sphere_disk_layers if sub['type'] == 'sphere' else hemisphere_disk_layers
        part = slicer(float(sub['radius_nm']), sub['material'], int(sub['n_slices']), bg_material=ENV_MATERIAL)
        for L in part:
            for d in L['disks']:
                d['cx_nm'] += cx
                d['cy_nm'] += cy
    med = medium_of(sub)   # 周りの媒質（無ければ背景は環境のまま）
    if med is not None:
        part = fill_medium(part, *med)
        _register_nk(med[0], nk_fn_map)
    layers.extend(part)
    _register_nk(sub['material'], nk_fn_map)


def _recipe_key(recipe):
    return json.dumps([{k: v for k, v in fl.items() if k != 'id'} for fl in recipe], sort_keys=True)


@functools.lru_cache(maxsize=16)
def _lens_layers_cached(spec_json, recipe_json, lattice_key):
    spec = json.loads(spec_json)
    a1, a2 = np.array(lattice_key[:2]), np.array(lattice_key[2:])
    return curved_multilayer.build_layers(
        spec['shape'], spec['base_radius_nm'], spec['height_nm'], json.loads(recipe_json),
        concave=spec['concave'], deposition=spec['deposition'], dz_max_nm=spec['dz_max_nm'],
        cx_nm=spec['cx_nm'], cy_nm=spec['cy_nm'], lattice=(a1, a2),
        disk_radius_nm=spec['disk_radius_nm'] if spec.get('film_extent') == 'disk' else None)


def lens_layers(spec, recipe, a1, a2):
    """レンズ状の凹凸＋形に沿った多層膜 →（layers, info）。同じ入力ならキャッシュを返す
    （凹凸の境界面の計算に約1秒かかり、画面の再実行のたびに作り直さないため）。"""
    key = (float(a1[0]), float(a1[1]), float(a2[0]), float(a2[1]))
    return _lens_layers_cached(json.dumps(spec, sort_keys=True), _recipe_key(recipe), key)


def build_layers(array_layers, step_regions=None, step_film=(), lens=None, lattice=None):
    """UIの層構成 →（backend layers（top-first）, nk_fn_map）。
    step_regions を与えると、基板段差（regions_to_layers_2d）を層構成より基板側に積む。
    lens=(spec, recipe) と lattice=(a1, a2) を与えると、レンズ状の凹凸＋多層膜を同様に積む
    （基板段差とは排他。両方あればレンズを優先）。"""
    layers, nk_fn_map = [], {}
    for lyr in array_layers:
        for sub in expand_layer_spec(lyr):
            _append_backend_layers(sub, layers, nk_fn_map, lattice)
    if lens is not None:
        spec, recipe = lens
        layers.extend(lens_layers(spec, recipe, *lattice)[0])
        step_film = recipe
    elif step_regions:
        layers.extend(regions_to_layers_2d(step_regions, list(step_film)))
    else:
        step_film = ()
    for fl in step_film:
        for name in ((fl['mat_a'], fl['mat_b']) if fl.get('type') == 'pair' else (fl['material'],)):
            _register_nk(name, nk_fn_map)
    return layers, nk_fn_map


_SLICED_TYPES = ('sphere', 'hemisphere', 'hcylinder')


def refined_inputs(array_layers, lens=None):
    """階段近似を2倍細かくした (array_layers, lens) を返す（球・半球・横倒しシリンダーの
    n_slices ×2、レンズ状の凹凸の Δz ÷2）。細かくできるものがなければ None。"""
    def refine(sub):
        if sub['type'] == 'opal':
            return dict(sub, dz_nm=float(sub.get('dz_nm', 10.0)) / 2.0)
        return dict(sub, n_slices=int(sub['n_slices']) * 2) if sub['type'] in _SLICED_TYPES else sub

    changed = False
    out = []
    for lyr in array_layers:
        if lyr['type'] == 'pair':
            new = dict(lyr, a=refine(lyr['a']), b=refine(lyr['b']))
        else:
            new = refine(lyr)
        changed |= new != lyr
        out.append(new)
    if lens is not None:
        spec, recipe = lens
        lens = (dict(spec, dz_max_nm=float(spec['dz_max_nm']) / 2.0), recipe)
        changed = True
    return (out, lens) if changed else None


def preview_color_map(array_layers, step_film=()):
    mats = []
    for lyr in array_layers:
        for sub in expand_layer_spec(lyr):
            mats.append(sub['material'])
    for lyr in array_layers:   # 周りの媒質（粒子の材料のあとに色を割り当てる）
        for sub in expand_layer_spec(lyr):
            med = medium_of(sub)
            if med is not None and med[0] not in (ENV_MATERIAL, SUBST_MATERIAL):
                mats.append(med[0])
    for fl in step_film:
        mats += [fl['mat_a'], fl['mat_b']] if fl.get('type') == 'pair' else [fl.get('material')]
    mats = [m for m in dict.fromkeys(mats) if m]
    return {m: PREVIEW_PALETTE[i % len(PREVIEW_PALETTE)] for i, m in enumerate(mats)}


def _sub_label(s):
    mat = '基板' if s['material'] == SUBST_MATERIAL else material_label(s['material'])
    if s['type'] == 'film':
        return f"{mat}膜{s['thickness_nm']:.0f}nm"
    if s['type'] == 'disk':
        lbl = f"{mat}円盤r{s['radius_nm']:.0f}/h{s['thickness_nm']:.0f}"
    elif s['type'] == 'hemisphere':
        lbl = f"{mat}半球r{s['radius_nm']:.0f}"
    elif s['type'] == 'opal':
        lbl = f"{mat}フォトニック結晶（{s.get('stacking', 'ABC')}積み）直径{2 * s['radius_nm']:.0f}×{int(s['n_layers'])}層"
    elif s['type'] == 'hcylinder':
        length = '∞' if s.get('infinite') else f"{s['length_nm']:.0f}"
        lbl = f"{mat}横倒しシリンダー{s['axis']}軸r{s['radius_nm']:.0f}/L{length}"
    else:
        lbl = f"{mat}球r{s['radius_nm']:.0f}"
    med = medium_of(s) if s.get('medium') else None   # 従来の背景材質だけの層は、題名を今までどおりにする
    if med is not None:
        lbl += f"（媒質{material_label(med[0])}・h{med[1]:.0f}）"
    return lbl


def stack_label(array_layers):
    parts = [f"[{_sub_label(l['a'])}+{_sub_label(l['b'])}]×{int(l['n_pairs'])}" if l['type'] == 'pair'
             else _sub_label(l) for l in array_layers]
    return " + ".join(parts) if parts else "(層なし)"
