"""Mie 共鳴の粒子（誘電体の円柱・球を基板の上に 1 段、正方・六方格子に並べたもの）の逆設計。

周期の上限は「回折の条件」で選ぶ（制限しない／空気側に回折が出ない／どちらにも出ない）。色は鏡面反射 R0 で
評価するので、回折が出る周期でも計算は正しい。確かめた候補には、空気側に出る回折光の量も付ける。確かめた候補については、
粒子の寸法を変えずに周期だけを ±5% 動かし、反射のピークがどれだけ動くかも計算する（Mie 共鳴ならほとんど
動かず、格子の影響が大きいと周期と同じ割合で動く）。
"""
import numpy as np

from ...material_spec import custom_material_name
from ...rcwa_s4_array2d_backend import ENV_MATERIAL, SUBST_MATERIAL, fill_medium, sphere_disk_layers
from .. import mie
from ..runner import Level, Var, snap_vars

PERIOD_SHIFT = 0.05
_HEX = 2.0 / np.sqrt(3.0)
MEDIUM_HEIGHT_MODES = ('top', 'ratio', 'nm')


class Medium:
    """粒子の周りを埋める媒質。source: 'nk'（material = nk ファイルの名前。SUBST_MATERIAL なら基板と同じ）か
    'custom'（n, k の一定値）。高さ: mode='top' なら粒子の上端まで、'ratio' なら粒子の高さ × value、
    'nm' なら value [nm]（粒子より高ければ、粒子の上に媒質の膜ができる）。高さは基板の面から測る。"""

    def __init__(self, source='nk', material='SiO2', n=1.45, k=0.0, mode='top', value=1.0):
        if source not in ('nk', 'custom') or mode not in MEDIUM_HEIGHT_MODES:
            raise ValueError(f'媒質の指定が正しくありません（source={source}, mode={mode}）。')
        self.source, self.mode, self.value = source, mode, float(value)
        self.n, self.k = float(n), float(k)
        self.material = custom_material_name(n, k) if source == 'custom' else material

    def height_nm(self, particle_h):
        return {'top': particle_h, 'ratio': self.value * particle_h, 'nm': self.value}[self.mode]

    def label(self):
        if self.material == SUBST_MATERIAL:
            mat = '基板と同じ'
        else:
            mat = f'n={self.n:g}, k={self.k:g}' if self.source == 'custom' else self.material
        h = {'top': '粒子の上端まで', 'ratio': f'粒子の高さの {self.value:g} 倍', 'nm': f'高さ {self.value:g} nm'}[self.mode]
        return f'媒質 {mat}（{h}）'

    def editor_spec(self, h):
        """編集画面（iridis_app.array2d_model の 'medium'）の形。"""
        return {'source': self.source, 'material': self.material if self.source == 'nk' else 'SiO2',
                'n': self.n, 'k': self.k, 'height_mode': 'top' if self.mode == 'top' else 'nm', 'height_nm': float(h)}


def max_period_nm(angles_deg, n_env, nk_sub_fn, lattice='square', side='both', wl_min_nm=380.0, wl_max_nm=780.0):
    """回折が出ない周期の上限 [nm]（これ未満なら、波長 wl_min〜wl_max・全部の入射角で 0 次だけ）。

    条件は 周期 < λ /（出る側の n ＋ 環境の n·sinθ）。六方格子は、格子の列の間隔が格子定数の √3/2 倍なので 2/√3 倍。
    side: 'both' = 空気（環境）側にも基板側にも出ない。'env' = 環境側だけ（基板側に出る回折は許す）。
    'none' = 制限しない（上限なし。色は鏡面反射 R0 で評価するので、回折の影響も計算に入っている）。"""
    if side == 'none':
        return np.inf
    s = max(np.sin(np.radians(a)) for a in angles_deg) * float(np.real(n_env))
    lim = np.inf
    for w in np.arange(wl_min_nm, wl_max_nm + 0.5, 5.0):
        n_out = float(np.real(n_env))
        if side == 'both':
            n_out = max(n_out, float(np.real(complex(nk_sub_fn(w)))))
        lim = min(lim, w / (n_out + s))
    return lim * (_HEX if lattice == 'hex' else 1.0)


def peak_nm(wl, R, near=None):
    """反射のピークの波長（放物線で内挿）。near を与えると、それに一番近い山。山が無ければ None。"""
    wl, R = np.asarray(wl, float), np.asarray(R, float)
    i = [k for k in range(1, len(R) - 1) if R[k] > R[k - 1] and R[k] >= R[k + 1]]
    if not i:
        return None
    k = max(i, key=lambda j: R[j]) if near is None else min(i, key=lambda j: abs(wl[j] - near))
    a, b, c = R[k - 1], R[k], R[k + 1]
    den = a - 2 * b + c
    return float(wl[k] + (0.5 * (a - c) / den if den != 0 else 0.0) * (wl[k + 1] - wl[k]))


class Particles:
    kind = '2d'

    def __init__(self, material, shape='disk', lattice='square', pitch=(160.0, 400.0), diameter=(60.0, 300.0),
                 height=(40.0, 300.0), gap_min=20.0, aspect_max=2.0, step=1.0, diffraction=None, medium=None):
        """diffraction: max_period_nm に渡す dict(angles_deg, n_env, nk_sub_fn, side, wl_min_nm)（周期の上限を決める）。
        medium: 粒子の周りを埋める媒質（Medium）。None なら周りは環境。"""
        self.name = 'mie_' + shape
        self.material, self.shape, self.lattice = material, shape, lattice
        self.medium = medium
        extra = (medium.material,) if medium is not None and medium.material not in (ENV_MATERIAL, SUBST_MATERIAL) else ()
        self.materials = (material,) + tuple(m for m in extra if m != material)
        self.gap_min, self.aspect_max, self.step = float(gap_min), float(aspect_max), float(step)
        self.p_limit = max_period_nm(lattice=lattice, **diffraction) if diffraction else np.inf
        self.n_env = float(np.real(diffraction['n_env'])) if diffraction else 1.0
        hi = min(float(pitch[1]), self.p_limit - 1e-6)
        lo = max(float(pitch[0]), float(diameter[0]) + gap_min)
        if np.floor(hi / step + 1e-9) * step < np.ceil(lo / step - 1e-9) * step:
            raise ValueError(f'周期の範囲がありません（下限 {lo:g} nm、上限 {hi:.0f} nm）。')
        self.label = f'{material} の' + ('円柱' if shape == 'disk' else '球')
        self.variables = [Var('P', '周期', lo, hi, step), Var('D', '直径', float(diameter[0]), min(float(diameter[1]), hi - gap_min), step)]
        # check_level: 最後に残った候補の収束を確かめる次数（3 段目より細かく）。結果の値はこの次数の値になる。
        # すき間が狭いと、NumBasis 201 でも値が定まらないことがある（青・周期 160・直径 133 nm で 49→441 の間ずっと増えた）
        if shape == 'disk':
            self.variables.append(Var('H', '高さ', float(height[0]), float(height[1]), step))
            self.levels = (Level(49), Level(121), Level(201, cie_stride=2, n_wl_max=41))
            self.check_level = Level(301, cie_stride=2, n_wl_max=41)
        else:
            self.levels = (Level(49, n_slices=8), Level(81, n_slices=10), Level(121, n_slices=16, cie_stride=2, n_wl_max=41))
            self.check_level = Level(201, n_slices=16, cie_stride=2, n_wl_max=41)

    def project(self, X):
        X = np.atleast_2d(np.asarray(X, float)).copy()
        X[:, 1] = np.minimum(X[:, 1], X[:, 0] - self.gap_min)
        X = snap_vars(X, self.variables)
        fl = lambda v: np.floor(v / self.step + 1e-9) * self.step
        X[:, 1] = np.round(np.minimum(X[:, 1], fl(X[:, 0] - self.gap_min)), 6)
        if self.shape == 'disk':
            X[:, 2] = np.round(np.maximum(np.minimum(X[:, 2], fl(self.aspect_max * X[:, 1])), self.variables[2].lo), 6)
        return X

    def _geometry(self, P, D, H, level):
        if self.shape == 'disk':
            layers = [{'thickness_nm': H, 'bg_material': ENV_MATERIAL,
                       'disks': [{'material': self.material, 'cx_nm': 0.0, 'cy_nm': 0.0, 'radius_nm': D / 2}]}]
        else:
            layers = sphere_disk_layers(D / 2, self.material, level.n_slices)
        hm = self.medium_height(H)
        if hm > 0:
            layers = fill_medium(layers, self.medium.material, hm)
        return {'pitch_nm': P, 'gamma_deg': 60.0 if self.lattice == 'hex' else 90.0, 'layers': layers}

    def medium_height(self, particle_h):
        """媒質の上面の高さ（媒質が無ければ 0）。"""
        return self.medium.height_nm(particle_h) if self.medium is not None else 0.0

    def _values(self, x):
        P, D = float(x[0]), float(x[1])
        return P, D, (float(x[2]) if self.shape == 'disk' else D)

    def geometry(self, x, level):
        return self._geometry(*self._values(x), level)

    def features(self, x):
        """寸法の好み（runner.Preference）に使う値。すき間 = 周期 − 直径（describe の「すき間」と同じ）、
        充填率 = 粒子の断面積 ÷ 単位胞の面積（0〜1）。球の高さは直径。"""
        P, D, H = self._values(x)
        cell = P * P * (np.sqrt(3.0) / 2.0 if self.lattice == 'hex' else 1.0)
        return {'gap': P - D, 'pitch': P, 'diameter': D, 'height': H, 'fill': np.pi * D * D / 4.0 / cell}

    def describe(self, x):
        P, D, H = self._values(x)
        hm = self.medium_height(H)
        dims = [['周期', P], ['直径', D], ['すき間', round(P - D, 6)]] + ([['高さ', H]] if self.shape == 'disk' else [])
        lyr = {'material': self.material, 'bg_material': ENV_MATERIAL, 'radius_nm': D / 2, 'cx_nm': 0.0, 'cy_nm': 0.0,
               'n_slices': 20}
        lyr.update({'type': 'disk', 'thickness_nm': H} if self.shape == 'disk' else {'type': 'sphere'})
        summary = (f'{self.label}: 周期 {P:g}・直径 {D:g}' + (f'・高さ {H:g}' if self.shape == 'disk' else '') + ' nm'
                   + ('（六方）' if self.lattice == 'hex' else '（正方）'))
        if self.medium is not None:
            lyr['medium'] = self.medium.editor_spec(hm)
            dims.append(['媒質の高さ', round(hm, 6)])
            summary += f'・{self.medium.label()}'
        return {'summary': summary, 'dims': dims,
                'apply': {'mode': '2d', 'lattice': self.lattice, 'pitch_nm': P, 'array_layers': [lyr]}}

    def post(self, ctx, x, level):
        """周期を ±5% 動かしたときのピークの動きと、同じ体積の孤立した球の Mie 共鳴の波長。"""
        P, D, H = self._values(x)
        wl = np.arange(380.0, 781.0, 10.0)
        periods = [P] + [p for p in (P * (1 - PERIOD_SHIFT), P * (1 + PERIOD_SHIFT)) if D < p < self.p_limit]
        Rs = ctx.solve([self._geometry(p, D, H, level) for p in periods], level, wl, [ctx.target.angles[0]])
        out = {}
        if Rs and all(R is not None for R in Rs):
            p0 = peak_nm(wl, Rs[0][0])
            moved = [(p / P - 1, peak_nm(wl, R[0], near=p0) if p0 else None) for p, R in zip(periods[1:], Rs[1:])]
            slope = [(q / p0 - 1) / dp for dp, q in moved if q]
            out['period_check'] = {'peak_nm': p0, 'moved': [[round(100 * dp, 1), q] for dp, q in moved],
                                   'ratio': float(np.mean(np.abs(slope))) if slope else None}
        v = np.pi * D ** 2 / 4 * H if self.shape == 'disk' else np.pi * D ** 3 / 6
        d_eq = (6 * v / np.pi) ** (1 / 3)
        # 孤立した球の目安の周りの屈折率: 粒子が媒質に全部埋まっていれば媒質（550 nm の値）、そうでなければ環境
        n_out = self.n_env
        if self.medium is not None and self.medium_height(H) >= H - 1e-9:
            fn = ctx.nk_sub_fn if self.medium.material == SUBST_MATERIAL else ctx.nk_fns[self.medium.material]
            n_out = float(np.real(complex(fn(550.0))))
        out['mie_sphere'] = dict(diameter_nm=float(d_eq), n_out=n_out,
                                 **mie.dipole_resonances(ctx.nk_fns[self.material], d_eq, n_out))
        # 空気側に出る回折光（R_total − R0）。鏡面以外の方向に出る光で、見る向きによって色が変わる原因になる
        angles = list(ctx.target.angles)
        D_ = ctx.solve([self._geometry(P, D, H, level)], level, wl, angles, qty='diff')
        if D_ and D_[0] is not None:
            d = np.clip(np.asarray(D_[0], float), 0.0, None)
            out['diffraction'] = {'per_angle': [[float(a), float(np.nanmax(row)), float(wl[int(np.nanargmax(row))])]
                                                for a, row in zip(angles, d)],
                                  'max': float(np.nanmax(d))}
        return out
