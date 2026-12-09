"""1Dモードの計算: S4（RCWA2D.rcwa_s4_backend）を入射角ごとにキャッシュしつつ、
未計算の角度だけをまとめて RCWA2D.s4_parallel でプロセス並列に解く。

キャッシュは（構造・ピッチ・nOrder・環境屈折率・波長グリッド・全材質のn,k標本・入射角）
をキーにした、プロセス内で共有の LRU。単一角度で計算した角度は、その後の角度掃引や
色スウォッチ(0/30/60°)でも再利用される。
"""
import threading
import time
from collections import OrderedDict

import numpy as np

from RCWA2D import s4_parallel
from RCWA2D.structure_builder import ENV_MATERIAL, SUBST_MATERIAL

from .log import get_logger

_log = get_logger('iridis.1d')
_CACHE = OrderedDict()
_CACHE_MAX = 256           # 1エントリ = 4 x [nwl, norder] の float 配列
_CACHE_LOCK = threading.Lock()


def film_material_names(columns):
    """列の膜に使っている材質名（環境・基板と同じ、は除く）。nk ファイルを読む対象。"""
    names = []
    for col in columns:
        for fl in col['film_layers']:
            ft = fl.get('type', 'simple')
            if ft in ('simple', 'taper'):
                names.append(fl.get('material', ''))
            elif ft == 'pair':
                names += [fl.get('mat_a', ''), fl.get('mat_b', '')]
    return [m for m in names if m and m not in (ENV_MATERIAL, SUBST_MATERIAL)]


def component_1d(ir, norder, suffix, repr_order=0):
    """次数ごとの反射率 ir [nwl, norder] → 光の成分のスペクトル。
    suffix: 'single'（次数 repr_order だけ）・'diff'（0 次以外の合計）・'total'（全次数の合計）。合計は 0〜1 に切る。"""
    ir = np.asarray(ir, float)
    if suffix == 'total':
        return np.clip(ir.sum(axis=1), 0, 1)
    if suffix == 'diff':
        idx = [j for j in range(ir.shape[1]) if j != norder // 2]
        return np.clip(ir[:, idx].sum(axis=1), 0, 1) if idx else np.zeros(ir.shape[0])
    return ir[:, norder // 2 + int(repr_order)]


def layers_cache_key(layers):
    """layers（list of {'thickness', 'segments'}）→ ハッシュ可能なタプル。"""
    return tuple((L['thickness'], tuple((m, round(w, 12)) for m, w in L['segments']))
                 for L in layers)


def _nk_key(nk_fn_map, nk_subst_fn, wls):
    def samp(fn):
        return tuple((round(c.real, 12), round(c.imag, 12)) for c in (complex(fn(float(w))) for w in wls))
    return (tuple((name, samp(nk_fn_map[name])) for name in sorted(nk_fn_map)), samp(nk_subst_fn))


def calc_1d(wl_nm_ar, angles_deg, pitch_um, norder, layers, nk_fn_map, n_env, nk_subst_fn,
            progress_cb=None):
    """入射角（度）のリストそれぞれについて (irp, itp, irs, its)（各 [nwl, norder]）を返す。
    戻り値は {angle_deg: (irp, itp, irs, its)}。progress_cb(done, total) は未計算分の
    並列計算の進捗（波長点数単位）。"""
    wls = np.asarray(wl_nm_ar, dtype=float)
    base = (layers_cache_key(layers), float(pitch_um), int(norder), float(n_env),
            tuple(wls.tolist()), _nk_key(nk_fn_map, nk_subst_fn, wls))
    angles = [float(a) for a in dict.fromkeys(float(a) for a in angles_deg)]

    out, missing = {}, []
    with _CACHE_LOCK:
        for a in angles:
            key = base + (a,)
            if key in _CACHE:
                _CACHE.move_to_end(key)
                out[a] = _CACHE[key]
            else:
                missing.append(a)

    if len(out):
        _log.info('1D 計算: %d 角度は前の結果を使う', len(out))
    if missing:
        t0 = time.time()
        _log.info('1D 計算: 開始 %d 角度 × %d 波長・nOrder %d・層 %d・%d 並列', len(missing), len(wls), norder,
                  len(layers), s4_parallel.max_concurrency(len(layers) + 2, norder))
        try:
            results = s4_parallel.solve_1d(wls, np.radians(missing), pitch_um, norder, layers,
                                           nk_fn_map, n_env, nk_subst_fn, progress_cb=progress_cb)
        except Exception:
            _log.exception('1D 計算: エラー')
            raise
        _log.info('1D 計算: 完了（%.2f 秒）', time.time() - t0)
        with _CACHE_LOCK:
            for a, r in zip(missing, results):
                out[a] = r
                _CACHE[base + (a,)] = r
                while len(_CACHE) > _CACHE_MAX:
                    _CACHE.popitem(last=False)
    return out
