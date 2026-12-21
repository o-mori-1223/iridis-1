"""S4 を使う構造（1D の格子・列構造、Mie 共鳴の粒子の配列）の逆設計の探索。Streamlit 非依存。

S4 は次数（NumBasis）を増やすほど正確だが急に重くなる。そこで 3 段階で探す。
  1. 広く探す   粗い次数で、一様にばらまいた候補 → 良い候補のまわりをくり返し探す
  2. 寸法を直す 良かった候補を中くらいの次数で計算し直し、そのまわりを探して、傾きを使って仕上げる
                （粗い次数の最適値は正しくないため）
  3. 確かめる   上位の候補を細かい次数・細かい波長で計算し直す。2 段目との差を補正して寸法を直し、もう一度確かめる。
                結果に出すのは、この細かい計算の値
候補（構造）1 つを 1 つのタスクとして、s4_parallel の常駐ワーカーで並列に解く。候補がワーカーより少ないときは
候補を角度・波長ごとに分けて解く。同時に解く数は、空きメモリに収まる数まで（s4_parallel.max_concurrency）。
寸法は刻みの整数倍だけを候補にする。

構造の種類（family）は次を持つオブジェクト（families/*.py）:
  kind                '1d' または '2d'（使う S4 の計算）
  variables           [Var, …]（探す寸法）
  levels              [Level, …] × 3（段階ごとの次数など）
  materials           使う材料の名前
  project(X)          [候補, 変数] を刻みに乗せ、作れる範囲へ直す
  geometry(x, level)  寸法 → {'pitch_nm', 'gamma_deg', 'layers'}
  describe(x)         寸法 → {'summary', 'dims', 'apply'}（画面の表示と、編集画面へ渡す構造）
  post(ctx, x, level, solve)  （任意）確かめた候補への追加の情報
  features(x)         （任意）寸法 → {'gap', 'pitch', 'height', 'fill', …}（寸法の好み Preference に使う）
  check_level         （任意）最後に残った候補の収束を確かめる次数（3 段目より細かく）

収束の確認（check_level を持つ構造）: 3 段目で確かめた候補のうち良い順に数個（と、使う人が入れた寸法）を check_level
  でも計算し、結果の値はその細かい値にする（3 段目の値は loss_coarse に残す）。差が CONVERGE_TOL を超えれば「収束して
  いない」として後ろに回す。Si の球のように次数の収束が遅い構造では、3 段目の値どうしの順位が細かい計算で逆転する
  ことがある（周期 224 の候補が 121 で 6.25 → 441 で 9.7、周期 145 の寸法が 7.3 → 5.3）。
使う人の寸法（Settings.seeds）: 1 段目から候補に入れ、どの段階でも捨てずに最後まで計算して結果に出す。

寸法の好み（Settings.preference）: 「ずれが ε 以内の候補の中で、すき間を小さく」などを指定する。
  順位は「ε 以内か」→「好みの値」→「ずれ」の順（ε を超える候補はずれの小さい順で、ε 以内の後ろ）。
  2 段目の仕上げのあとに、好みの向きへ寸法を寄せる段階（_lean）を足す。最後に残った候補は check_level でも
  計算し、ずれの差が CONVERGE_TOL を超えれば「収束していない」として許容内から外す（すき間が狭いと、
  NumBasis を上げても値が定まらないことがある）。計算した候補から、ずれと好みの値の兼ね合い（パレート前線）も返す。
"""
from dataclasses import dataclass

import numpy as np
from scipy.stats import qmc

from .. import s4_parallel
from . import targets


@dataclass(frozen=True)
class Var:
    key: str
    label: str
    lo: float
    hi: float
    step: float = 1.0
    unit: str = 'nm'


@dataclass(frozen=True)
class Level:
    norder: int
    n_slices: int = 0        # 球の分割数（使う構造だけ）
    cie_stride: int = 4      # 色のときの波長の刻み = 5·cie_stride nm
    n_wl_max: int = 21       # スペクトルのときの波長の点数の上限


# 候補数。n0: ばらまく数、r1: (回数, 1 回の候補数)、top2: 2 段目で計算し直す数、r2: (回数, 候補数)、
# polish: 仕上げ（_polish）の回数、verify: 確かめる数、
# correct: 細かい計算との差を補正して直す回数
# lean: 寸法の好みの向きへ寄せる回数（好みがあるときだけ）
EFFORTS = {
    'quick': dict(n0=64, r1=(3, 24), top2=6, r2=(1, 12), polish=3, verify=2, correct=1, lean=3),
    'standard': dict(n0=192, r1=(4, 32), top2=12, r2=(2, 20), polish=4, verify=3, correct=2, lean=4),
    'careful': dict(n0=384, r1=(6, 48), top2=16, r2=(4, 24), polish=7, verify=5, correct=3, lean=6),
}

# 寸法の好みに使える特徴量（構造の features(x) のキー）→ (名前, 単位)
PREF_FEATURES = {'gap': ('すき間', 'nm'), 'pitch': ('周期', 'nm'), 'height': ('高さ', 'nm'), 'fill': ('充填率', '')}
CONVERGE_TOL = 1.0      # 細かい計算と、さらに細かい計算（check_level）のずれの差がこれを超えたら「収束していない」
FRONT_VERIFY = 3        # 兼ね合いの曲線から、細かい計算で確かめる点の数
_LEAN_KS = (1, 2, 4)    # 寄せる幅（変数の範囲の 1% を 1 として、その倍数）


@dataclass(frozen=True)
class Preference:
    """寸法の好み: ずれが eps 以内の候補の中で、feature を direction（'min' = 小さく / 'max' = 大きく）へ。"""
    feature: str
    direction: str = 'min'
    eps: float = 2.0

    def signed(self, family, x):
        """小さいほど好ましい値（'max' なら符号を逆に）。"""
        v = float(family.features(x)[self.feature])
        return v if self.direction == 'min' else -v

    def label(self):
        name = PREF_FEATURES.get(self.feature, (self.feature, ''))[0]
        return f'{name}を' + ('小さく' if self.direction == 'min' else '大きく')


@dataclass
class Settings:
    pol: str = 'avg'         # 'avg'（偏光していない光）/ 's' / 'p'
    effort: str = 'standard'
    tol: float = 0.0         # 2 段目のずれがこれ以下になったら、寸法を直すのをやめる（0 なら打ち切らない）
    seed: int = 0
    preference: Preference = None   # 寸法の好み（None なら今までどおり、ずれだけで並べる）
    seeds: tuple = ()        # 使う人の寸法 [{変数の key: 値}, …]。最後まで捨てずに計算して結果に出す


def active_preference(family, settings):
    """この構造で使える好み（構造が features を持たなければ None）。"""
    p = settings.preference
    return p if p is not None and hasattr(family, 'features') else None


def snap_vars(X, variables):
    """変数ごとの範囲と刻みに乗せる。"""
    X = np.atleast_2d(np.asarray(X, float))
    out = np.empty_like(X)
    for j, v in enumerate(variables):
        lo, hi = np.ceil(v.lo / v.step - 1e-9) * v.step, np.floor(v.hi / v.step + 1e-9) * v.step
        out[:, j] = np.round(np.clip(np.round(X[:, j] / v.step) * v.step, lo, hi), 6)
    return out


def cost_per_candidate(level, n_wl, n_angles, n_layers=1):
    """進み具合・所要時間の見積もりに使う、候補 1 つの相対的な重さ（次数のおよそ 2.5 乗。実測に合わせた）。"""
    return (level.norder / 49.0) ** 2.5 * n_wl * n_angles * max(1, n_layers)


def solve_candidate(task):
    """ワーカーで候補 1 つを解く → [角度, 波長] の鏡面反射率（qty='diff' なら、空気側に出る回折光 R_total − R0。2D だけ）。"""
    (kind, wl, angles_deg, norder, geo, nk_samples, env_samples, sub_samples, pol, qty) = task
    table = s4_parallel._lookup_map(wl, nk_samples)
    sub = s4_parallel._lookup_fn(wl, sub_samples)
    out = np.empty((len(angles_deg), len(wl)))
    if kind == '1d':
        from ..rcwa_s4_backend import calc_rcwa1d_s4
        for i, th in enumerate(angles_deg):
            irp, _, irs, _ = calc_rcwa1d_s4(wl, np.radians(th), geo['pitch_nm'] / 1000.0, norder, geo['layers'], table,
                                            float(np.real(env_samples[0])), sub)
            rp, rs = irp[:, norder // 2], irs[:, norder // 2]
            out[i] = {'s': rs, 'p': rp}.get(pol, 0.5 * (rs + rp))
        return out
    from ..rcwa_s4_array2d_backend import calc_array_rcwa_s4
    env = s4_parallel._lookup_fn(wl, env_samples)
    # 偏光していない光: s と p を同じ強さで重ねた光（ψ = 45°）の反射率は、入射面について対称な構造
    # （正方・六方格子の円柱や球、φ = 0）では s と p が混ざらないので、s と p の平均に等しい
    psi = {'s': 0.0, 'p': 90.0}.get(pol, 45.0)
    for i, th in enumerate(angles_deg):
        r = calc_array_rcwa_s4(wl, np.radians(th), 0.0, geo['pitch_nm'] / 1000.0, geo['pitch_nm'] / 1000.0, norder,
                               geo['layers'], table, env, sub, gamma_deg=geo.get('gamma_deg', 90.0), pol_deg=psi)
        out[i] = r['R0'] if qty != 'diff' else np.asarray(r['R_total']) - np.asarray(r['R0'])
    return out


class Context:
    """探索 1 回ぶんの条件（目標・媒質・偏光）と、計算した候補の控え。"""

    def __init__(self, family, target, nk_fns, n_env, nk_sub_fn, settings, stop_event=None, tick=None):
        self.family, self.target, self.s = family, target, settings
        self.nk_fns = {m: nk_fns[m] for m in family.materials}
        self.n_env, self.nk_sub_fn = float(np.real(n_env)), nk_sub_fn
        self.stop_event, self.tick = stop_event, tick
        self.cache = {}
        self.offset = {}      # 段階 → 細かい計算との反射率の差 [角度, 波長]（補正してずれを測る）
        self.pref = active_preference(family, settings)

    def score(self, entry):
        """並べる順の鍵（小さいほど良い）。entry = (x, ずれ, …)。
        好みが無ければ (ずれ,)。あれば ε 以内を先に、その中は好みの値の順、同じならずれの順。"""
        loss = entry[1]
        if self.pref is None:
            return (loss,)
        v = self.pref.signed(self.family, entry[0])
        return (0, v, loss) if loss <= self.pref.eps else (1, loss, v)

    def stopped(self):
        return self.stop_event is not None and self.stop_event.is_set()

    def wl(self, level):
        return np.asarray(targets.wavelengths(self.target, level.cie_stride, level.n_wl_max), float)

    def solve(self, geos, level, wl, angles, pol=None, weight=None, qty='R0'):
        """構造のリスト → [角度, 波長] の反射率のリスト（止めた分は None）。
        qty='diff' なら、空気側に出る回折光（R_total − R0）。"""
        nk = {m: s4_parallel._sample(f, wl) for m, f in self.nk_fns.items()}
        env = np.full(len(wl), complex(self.n_env))
        sub = s4_parallel._sample(self.nk_sub_fn, wl)
        if not geos:
            return []
        angles = list(angles)
        n_lay = max(len(g['layers']) for g in geos)
        conc = s4_parallel.max_concurrency(n_lay + 2, level.norder)
        # 候補がワーカーより少ないとき（2・3 段目の仕上げ、確かめる段階）は、候補 1 つを角度・波長ごとに
        # 分けて全部のワーカーで解く（分けないと、確かめる段階では 1 つのワーカーしか働かない）
        pieces = ([(i, slice(0, len(angles)), slice(0, len(wl))) for i in range(len(geos))] if len(geos) >= conc
                  else [(i, slice(a, a + 1), s) for i in range(len(geos))
                        for a, s in s4_parallel._chunks(len(angles), len(wl), -(-conc // len(geos)))])
        tasks = [(self.family.kind, wl[s], angles[a], level.norder, geos[i], {m: v[s] for m, v in nk.items()},
                  env[s], sub[s], pol or self.s.pol, qty) for i, a, s in pieces]
        size = len(angles) * len(wl)
        weights = [len(angles[a]) * len(wl[s]) / size for _, a, s in pieces]
        last = [0.0]

        def cb(done, total):
            if self.tick is not None:
                self.tick((done - last[0]) * (weight or 0.0))
            last[0] = done

        res = s4_parallel._run(solve_candidate, tasks, cb, self.stop_event, weights=weights, max_inflight=conc)
        out = [np.empty((len(angles), len(wl))) for _ in geos]
        ok = [True] * len(geos)
        for (i, a, s), r in zip(pieces, res):
            if r is None:
                ok[i] = False
            else:
                out[i][a, s] = r
        return [R if good else None for R, good in zip(out, ok)]

    def evaluate(self, X, level):
        """[候補, 変数]（project 済み）→ [(x, ずれ, 角度ごとのずれ, R), …]（計算できたものだけ）。"""
        keys = [tuple(x) for x in X]
        todo = [k for k in dict.fromkeys(keys) if (k, level) not in self.cache]
        wl = self.wl(level)
        n_lay = len(self.family.geometry(np.array(todo[0]), level)['layers']) if todo else 1
        w = cost_per_candidate(level, len(wl), len(self.target.angles), n_lay)
        res = self.solve([self.family.geometry(np.array(k), level) for k in todo], level, wl, self.target.angles, weight=w)
        for k, R in zip(todo, res):
            if R is not None and np.all(np.isfinite(R)):
                loss, per = targets.losses(self.target, wl, [r[None, :] for r in R])
                self.cache[(k, level)] = (np.array(k), float(loss[0]), per[0], R)
        if self.tick is not None and len(todo) < len(keys):
            self.tick((len(keys) - len(todo)) * w)      # 控えにあった分も進んだことにする
        return [self.cache[(k, level)] for k in dict.fromkeys(keys) if (k, level) in self.cache]

    def ranked(self, level):
        """その段階で計算した候補を、良い順に（offset があれば、補正した反射率で測ったずれ）。
        好みが無ければずれの小さい順、あれば score の順。"""
        out = [v for (k, l), v in self.cache.items() if l == level]
        if level in self.offset and out:
            Rs = np.array([v[3] for v in out]) + self.offset[level][None]
            loss, per = targets.losses(self.target, self.wl(level), [Rs[:, a] for a in range(Rs.shape[1])])
            out = [(v[0], float(l), p, r) for v, l, p, r in zip(out, loss, per, Rs)]
        return sorted(out, key=self.score)

    def set_offset(self, coarse, fine, x):
        """寸法 x での、細かい段階 fine と粗い段階 coarse の反射率の差を、coarse の補正として使う。"""
        a, b = self.cache.get((tuple(x), coarse)), self.cache.get((tuple(x), fine))
        if a is None or b is None:
            return False
        self.offset[coarse] = np.array([np.interp(self.wl(coarse), self.wl(fine), rb) - ra for ra, rb in zip(a[3], b[3])])
        return True


def _spread(entries, n, variables, frac=0.03):
    """ずれの小さい順の候補から、寸法が互いに離れたものを n 個まで選ぶ。"""
    span = np.array([max(v.hi - v.lo, v.step) for v in variables])
    out = []
    for e in entries:
        if all(np.max(np.abs(e[0] - o[0]) / span) > frac for o in out):
            out.append(e)
            if len(out) >= n:
                break
    return out


def _around(ctx, level, rounds, batch, sigma0, rng, on_best, tol=0.0):
    """良い候補のまわりをくり返し探す。はじめは広く、だんだん狭く。"""
    fam = ctx.family
    V = fam.variables
    span = np.array([v.hi - v.lo for v in V])
    step = np.array([v.step for v in V])
    for r in range(rounds):
        if ctx.stopped():
            return
        elite = ctx.ranked(level)
        if not elite or (tol > 0 and elite[0][1] <= tol):
            return
        pool = _spread(elite, 5, V) or elite[:1]
        sig = np.maximum(sigma0 * 0.6 ** r * span, step)
        X = []
        for _ in range(batch):
            base = pool[min(int(rng.geometric(0.5)) - 1, len(pool) - 1)][0]
            x = base + rng.normal(size=len(V)) * sig
            if len(pool) > 2 and rng.random() < 0.4:      # 良い候補どうしの差の向きにも動かす
                a, b = rng.choice(len(pool), 2, replace=False)
                x = x + 0.5 * (pool[a][0] - pool[b][0])
            X.append(x)
        ctx.evaluate(fam.project(np.array(X)), level)
        on_best(level)


_DAMPING = (0.0, 0.03, 0.3, 3.0)
_SCALES = (1.0, 0.5)


def _polish_size(n_vars):
    return 2 * n_vars + len(_DAMPING) * len(_SCALES)


def _polish(ctx, level, iters, on_best, tol=0.0, pick=None):
    """一番良い候補の寸法を 1 つずつ少し動かして色（スペクトル）の変化の傾きを測り、目標に近づく向きへ動かす
    （ガウス・ニュートン法。止まりやすさの違う歩幅をいくつか並列に試す）。良くならなければ、動かす幅を半分にする。
    pick(ranked) を与えると、一番良い候補の代わりにそれが返す候補から動かす（None なら終わる）。"""
    fam = ctx.family
    V = fam.variables
    num = [j for j, v in enumerate(V) if v.unit]      # 長さの寸法だけ（ペアの数・材料の順は変えない）
    step = np.array([v.step for v in V])
    h = np.maximum(0.015 * np.array([v.hi - v.lo for v in V]), step)
    wl = ctx.wl(level)
    base = None
    for _ in range(iters):
        r = ctx.ranked(level)
        if ctx.stopped() or not r or (tol > 0 and r[0][1] <= tol):
            return
        e0 = r[0] if pick is None else pick(r)
        if e0 is None:
            return
        if base is not None and np.array_equal(base, e0[0]):
            if np.all(h[num] <= step[num]):
                return
            h = np.maximum(0.5 * h, step)
        base = e0[0].copy()
        res0 = targets.residuals(ctx.target, wl, e0[3])
        X = fam.project(np.array([base + s * h[j] * np.eye(len(V))[j] for j in num for s in (1, -1)]))
        off = ctx.offset.get(level, 0.0)
        got = {tuple(e[0]): e for e in ctx.evaluate(X, level)}
        J = np.zeros((res0.size, len(num)))
        for k, j in enumerate(num):
            e = [got.get(tuple(X[2 * k + i])) for i in (0, 1)]
            dx = X[2 * k][j] - X[2 * k + 1][j]
            if e[0] is not None and e[1] is not None and dx > 0:
                J[:, k] = (targets.residuals(ctx.target, wl, e[0][3] + off) - targets.residuals(ctx.target, wl, e[1][3] + off)) / dx
        JS = J * h[num]                                # 変数の大きさをそろえる
        A, g = JS.T @ JS, JS.T @ res0
        trials = []
        for lam in _DAMPING:
            d = np.linalg.lstsq(A + lam * (np.trace(A) / len(num) + 1e-12) * np.eye(len(num)), -g, rcond=1e-6)[0]
            d = d * min(1.0, 8.0 / max(np.max(np.abs(d)), 1e-12))      # 傾きが当てにできる範囲にとどめる
            for sc in _SCALES:
                x = base.copy()
                x[num] += sc * d * h[num]
                trials.append(x)
        ctx.evaluate(fam.project(np.array(trials)), level)
        on_best(level)


def lean_moves(family, pref, x):
    """寸法 x から、好みの向き（pref.signed が小さくなる向き）へ動かした候補 [候補, 変数]（project 済み）。
    1 つの変数だけ動かすものと、好みの向きに効く変数をまとめて動かすものを、幅 _LEAN_KS で作る。"""
    V = family.variables
    h = np.array([max(0.01 * (v.hi - v.lo), v.step) for v in V])
    v0 = pref.signed(family, x)
    dirs = []
    for j, v in enumerate(V):
        if not v.unit:
            continue
        for s in (1.0, -1.0):
            y = x.copy()
            y[j] += s * h[j]
            if pref.signed(family, family.project(y[None])[0]) < v0 - 1e-9:
                dirs.append((j, s))
                break
    moves = [{j: s} for j, s in dirs] + ([dict(dirs)] if len(dirs) > 1 else [])
    X = []
    for mv in moves:
        for k in _LEAN_KS:
            y = x.copy()
            for j, s in mv.items():
                y[j] += s * k * h[j]
            X.append(y)
    if not X:
        return np.empty((0, len(V)))
    X = family.project(np.array(X))
    keep = [i for i, y in enumerate(X) if pref.signed(family, y) < v0 - 1e-9]
    return np.unique(X[keep], axis=0) if keep else np.empty((0, len(V)))


def _lean(ctx, level, iters, on_best):
    """ε 以内の一番良い候補から、好みの向きへ寸法を寄せる。寄せた候補のうち、好みの値が今より良く、ずれの一番小さい
    ものを 1 回仕上げ直して（_polish）色を取り戻す。ε 以内の候補が無いか、一番良い候補が変わらなくなったら終わる。"""
    pref, fam = ctx.pref, ctx.family
    if pref is None:
        return
    last = None
    for _ in range(iters):
        r = ctx.ranked(level)
        if ctx.stopped() or not r or r[0][1] > pref.eps:
            return
        x0 = r[0][0]
        if last is not None and np.array_equal(last, x0):
            return
        last = x0.copy()
        X = lean_moves(fam, pref, x0)
        if len(X):
            ctx.evaluate(X, level)
            on_best(level)
        v0 = pref.signed(fam, x0)

        def better_side(rk):
            c = [e for e in rk if pref.signed(fam, e[0]) < v0 - 1e-9]
            return min(c, key=lambda e: e[1]) if c else None
        _polish(ctx, level, 1, on_best, pick=better_side)


def pareto(entries, pref, family, cap=None):
    """[(x, ずれ, …)] → ずれも好みの値も、ほかの候補に負けていないもの（好みの値の良い順）。cap より大きいずれは除く。"""
    pts = sorted(((pref.signed(family, e[0]), e[1], e) for e in entries if cap is None or e[1] <= cap),
                 key=lambda t: (t[0], t[1]))
    out, best = [], np.inf
    for v, loss, e in pts:
        if loss < best - 1e-12:
            out.append(e)
            best = loss
    return out


def plan_cost(family, target, settings):
    """探索全体の重さ（相対値）・そのうち 3 段目の重さ・段階ごとの候補数。"""
    e = _counts(family, settings.effort)
    L1, L2, L3 = family.levels
    mid = family.project(np.array([[0.5 * (v.lo + v.hi) for v in family.variables]]))[0]
    polish = _polish_size(len(family.variables))

    def one(level):
        n_wl = len(targets.wavelengths(target, level.cie_stride, level.n_wl_max))
        return cost_per_candidate(level, n_wl, len(target.angles), len(family.geometry(mid, level)['layers']))

    last = (e['verify'] + e['correct']) * one(L3) + 2 * e['correct'] * polish * one(L2)
    lean = 0.0
    n_seed = len(settings.seeds)
    last += n_seed * one(L3) + ((_check_count(e) + n_seed) * one(family.check_level) if _check_level(family) else 0.0)
    if active_preference(family, settings) is not None:
        lean = e['lean'] * (_lean_size(family) + polish) * one(L2)
        last += FRONT_VERIFY * one(L3)
    total = ((e['n0'] + e['r1'][0] * e['r1'][1]) * one(L1)
             + (e['top2'] + e['r2'][0] * e['r2'][1] + e['polish'] * polish) * one(L2) + lean + last)
    total += n_seed * (one(L1) + one(L2))
    return total, last, e


def _lean_size(family):
    """寄せる段階 1 回で作る候補の数の上限（動かす変数ごと＋まとめて、× 幅の数）。"""
    n = sum(1 for v in family.variables if v.unit)
    return (n + 1) * len(_LEAN_KS)


def _check_level(family):
    return getattr(family, 'check_level', None)


def _check_count(e):
    """収束を確かめる候補の数（最後に残った候補（好みがあれば ε 以内）のうち、良い順にこれだけ。使う人の寸法は別に足す）。"""
    return min(3, e['verify'] + e['correct'] + FRONT_VERIFY)


def plan_wall(family, target, settings):
    """探索にかかる時間の目安（相対値）と、段階ごとに同時に解ける数。
    1 回にまとめて解く候補の数と、同時に解ける数（ワーカー数と空きメモリで決まる）から、待つ時間を数える。
    候補がワーカーより少ないときは分けて解くので、およそ 重さ ÷ 同時に解ける数。"""
    import math
    e = _counts(family, settings.effort)
    L1, L2, L3 = family.levels
    mid = family.project(np.array([[0.5 * (v.lo + v.hi) for v in family.variables]]))[0]
    polish = _polish_size(len(family.variables))
    conc, one = {}, {}
    pref = active_preference(family, settings)
    L4 = _check_level(family)
    n_seed = len(settings.seeds)
    for lv in (L1, L2, L3) + ((L4,) if L4 is not None else ()):
        n_lay = len(family.geometry(mid, lv)['layers'])
        n_wl = len(targets.wavelengths(target, lv.cie_stride, lv.n_wl_max))
        one[lv] = cost_per_candidate(lv, n_wl, len(target.angles), n_lay)
        conc[lv] = s4_parallel.max_concurrency(n_lay + 2, lv.norder)

    def batch(lv, n, times=1):
        c = conc[lv]
        return times * one[lv] * (math.ceil(n / c) if n >= c else n / c)

    n_ver = e['verify'] + e['correct']
    wall = (batch(L1, e['n0']) + batch(L1, e['r1'][1], e['r1'][0])
            + batch(L2, e['top2']) + batch(L2, e['r2'][1], e['r2'][0]) + batch(L2, polish, e['polish'])
            + batch(L2, polish, 2 * e['correct']) + batch(L3, 1, n_ver + n_seed))
    if n_seed:
        wall += batch(L1, n_seed) + batch(L2, n_seed)
    if L4 is not None:                # 収束を確かめる
        wall += batch(L4, 1, _check_count(e) + n_seed)
    n_ver += n_seed
    if pref is not None:              # 寄せる段階・兼ね合いの曲線の点を確かめる
        wall += batch(L2, _lean_size(family), e['lean']) + batch(L2, polish, e['lean']) + batch(L3, 1, FRONT_VERIFY)
        n_ver += FRONT_VERIFY
    if hasattr(family, 'post'):       # 周期を動かして確かめる（中くらいの次数・0° だけ・3 つ）＋ 回折光（全部の角度・1 つ）
        wall += batch(L2, 3, n_ver) / max(1, len(target.angles)) + batch(L2, 1, n_ver)
    return wall, {'workers': s4_parallel.n_workers(), 'concurrency': min(conc.values()),
                  'mem_gb': (s4_parallel._mem_available_bytes() or 0) / 1e9}


def _counts(family, effort):
    """変数が 3 つより多い（少ない）構造では、ばらまく数と 1 回の候補数を増やす（減らす）。"""
    e = dict(EFFORTS[effort])
    f = len(family.variables) / 3.0
    e['n0'] = int(round(e['n0'] * f))
    e['r1'] = (e['r1'][0], int(round(e['r1'][1] * f)))
    e['r2'] = (e['r2'][0], max(len(family.variables) * 4, int(round(e['r2'][1] * f))))
    return e


_STAGES = ('広く探す', '寸法を直す', '確かめる')


def search(families, target, nk_fns, n_env, nk_sub_fn, settings=None, progress_cb=None, stop_event=None):
    """families（材料の組ごとの構造の種類）を順に探す → 候補のリスト（ずれの小さい順）。
    progress_cb(info): info = {'frac', 'family', 'n_families', 'label', 'stage', 'best', 'best_level'}。"""
    s = settings or Settings()
    plans = [plan_cost(f, target, s) for f in families]
    total = sum(p[0] for p in plans) or 1.0
    done_before = 0.0
    cands = []
    for i, (fam, (cost, last_cost, e)) in enumerate(zip(families, plans)):
        if stop_event is not None and stop_event.is_set():
            break
        state = {'done': 0.0, 'stage': 0, 'best': None}

        def report():
            if progress_cb is not None:
                progress_cb({'frac': min((done_before + min(state['done'], cost)) / total, 1.0), 'family': i,
                             'n_families': len(families), 'label': fam.label, 'stage': _STAGES[state['stage']],
                             'best': state['best']})

        def tick(w):
            state['done'] += w
            report()

        ctx = Context(fam, target, nk_fns, n_env, nk_sub_fn, s, stop_event, tick)

        def on_best(level):
            r = ctx.ranked(level)
            state['best'] = r[0][1] if r else None
            report()

        rng = np.random.default_rng(s.seed + 1000 * i)
        L1, L2, L3 = fam.levels
        # 1. 広く探す
        u = qmc.Sobol(len(fam.variables), seed=s.seed + i).random_base2(int(np.ceil(np.log2(e['n0']))))[:e['n0']]
        X = np.array([v.lo for v in fam.variables]) + u * np.array([v.hi - v.lo for v in fam.variables])
        seeds = seed_points(fam, s.seeds)
        ctx.evaluate(fam.project(X), L1)
        if len(seeds):
            ctx.evaluate(seeds, L1)
        on_best(L1)
        _around(ctx, L1, *e['r1'], 0.15, rng, on_best)
        # 2. 寸法を直す
        state['stage'] = 1
        if not ctx.stopped():
            top = [t[0] for t in _spread(ctx.ranked(L1), e['top2'], fam.variables)]
            top += [x for x in seeds if not any(np.array_equal(x, t) for t in top)]
            ctx.evaluate(np.array(top), L2)
            on_best(L2)
            _around(ctx, L2, *e['r2'], 0.06, rng, on_best, tol=s.tol)
            _polish(ctx, L2, e['polish'], on_best, tol=s.tol)
            _lean(ctx, L2, e['lean'], on_best)       # 寸法の好みがあるときだけ
        # 3. 確かめる（前の段階が早く終わったときは、進み具合をここで合わせる）
        state['stage'] = 2
        state['done'] = max(state['done'], cost - last_cost)
        done = []
        if not ctx.stopped():
            for x, _, _, _ in _spread(ctx.ranked(L2), e['verify'], fam.variables):
                done += [(x, L3, r) for r in ctx.evaluate(np.array([x]), L3)]
                if ctx.stopped():
                    break
            # 一番良い候補で、細かい計算と 2 段目の計算の差を測り、その差を補正して寸法を直し、もう一度確かめる
            for _ in range(e['correct']):
                best = min(done, key=lambda t: ctx.score(t[2]))[0] if done else None
                if best is None or ctx.stopped() or not ctx.set_offset(L2, L3, best):
                    break
                _polish(ctx, L2, 2, lambda lv: None, tol=0.0)
                x = ctx.ranked(L2)[0][0]
                if ctx.stopped() or any(np.array_equal(x, d[0]) for d in done):
                    break
                done += [(x, L3, r) for r in ctx.evaluate(np.array([x]), L3)]
            ctx.offset.clear()
            for x in seeds:      # 使う人の寸法は、順位によらず細かい計算で確かめる
                if ctx.stopped():
                    break
                if not any(np.array_equal(x, d[0]) for d in done):
                    done += [(x, L3, r) for r in ctx.evaluate(np.array([x]), L3)]
            on_best(L3)
        front = _front(ctx, L2, L3, done) if ctx.pref is not None and not ctx.stopped() else None
        # 途中で止めたときは、そこまでで一番細かい計算の候補を出す
        if not done:
            for lv in (L2, L1):
                if ctx.ranked(lv):
                    done = [(r[0], lv, r) for r in _spread(ctx.ranked(lv), e['verify'], fam.variables)]
                    break
        checks = _converge(ctx, L3, done, e, seeds) if not ctx.stopped() else {}
        for x, lv, entry in done:
            chk = checks.get(tuple(x)) if lv == L3 else None
            # 収束を確かめた候補は、細かい計算（check_level）の値を結果にする。3 段目の値は loss_coarse に残す
            (_, loss, per, R), shown = (chk, _check_level(fam)) if chk is not None else (entry, lv)
            wl = ctx.wl(shown)
            c = {'family': fam.name, 'loss': loss, 'per_angle': [float(v) for v in per], 'angles_deg': list(target.angles),
                 'wl_nm': wl.tolist(), 'R': [r.tolist() for r in R], 'hexes': targets.hexes_of(wl, R), 'x': [float(v) for v in x],
                 'materials': list(fam.materials), 'norder': shown.norder, 'verified': lv == L3, **fam.describe(x)}
            if any(np.array_equal(x, sd) for sd in seeds):
                c['seed'] = True
            coarse = entry if chk is not None else (ctx.cache.get((tuple(x), L2)) if lv == L3 else None)
            if coarse is not None:
                c.update(loss_coarse=coarse[1], norder_coarse=(lv if chk is not None else L2).norder)
            if chk is not None:
                c['converged'] = bool(abs(loss - entry[1]) <= CONVERGE_TOL)
            if lv == L3 and not ctx.stopped() and hasattr(fam, 'post'):
                ctx.tick = None
                c.update(fam.post(ctx, x, L2) or {})
            if ctx.pref is not None:
                c['pref'] = {'feature': ctx.pref.feature, 'value': float(fam.features(x)[ctx.pref.feature]),
                             'within': bool(loss <= ctx.pref.eps and c.get('converged', True))}
                if front is not None:
                    c['front'] = front
            cands.append(c)
        done_before += cost
    return sorted(cands, key=lambda c: _final_key(c, s.preference))


def _final_key(c, pref):
    """結果の並び。好みが無ければ、収束していない候補を後ろに回して、ずれの小さい順。
    あれば許容内（ε 以内・収束している）を先に、その中は好みの値の順。"""
    p = c.get('pref')
    if pref is None or p is None:
        return (0 if c.get('converged', True) else 1, c['loss'], 0.0)
    v = p['value'] if pref.direction == 'min' else -p['value']
    return (0, v, c['loss']) if p['within'] else (1, c['loss'], v)


def _front(ctx, L2, L3, done):
    """2 段目で計算した候補から、ずれと好みの値の兼ね合い（パレート前線）を作り、最大 FRONT_VERIFY 点を細かい計算で確かめる。
    確かめた点は done（候補）にも足す。戻り値: {'feature', 'eps', 'cloud': [[値, ずれ]], 'points': [{…}]}。"""
    fam, pref = ctx.family, ctx.pref
    entries = ctx.ranked(L2)
    cap = max(10.0, 3.0 * pref.eps)
    fr = pareto(entries, pref, fam, cap=cap)
    val = lambda x: float(fam.features(x)[pref.feature])
    known = {tuple(d[0]) for d in done}
    # 好みの値の範囲に散らばるよう、前線から等間隔に選ぶ（すでに確かめた点は除く）
    rest = [f for f in fr if tuple(f[0]) not in known]
    pick = [rest[int(round(i))] for i in np.linspace(0, len(rest) - 1, min(FRONT_VERIFY, len(rest)))] if rest else []
    fine = {}
    for f in pick:
        if ctx.stopped():
            break
        for r in ctx.evaluate(np.array([f[0]]), L3):
            done.append((f[0], L3, r))
            fine[tuple(f[0])] = r[1]
    for d in done:
        if d[1] == L3:
            fine.setdefault(tuple(d[0]), d[2][1])
    pts = [{'x': [float(v) for v in f[0]], 'value': val(f[0]), 'loss': float(f[1]), 'loss_fine': fine.get(tuple(f[0]))}
           for f in fr]
    cloud = [[val(e[0]), float(e[1])] for e in entries if e[1] <= 30.0][:600]
    return {'feature': pref.feature, 'direction': pref.direction, 'eps': pref.eps, 'norder': L2.norder,
            'norder_fine': L3.norder, 'cloud': cloud, 'points': pts}


def _converge(ctx, L3, done, e, seeds=()):
    """最後に残った候補（好みがあれば ε 以内。良い順に _check_count 個）と使う人の寸法を check_level でも計算する
    → {寸法: (x, ずれ, 角度ごとのずれ, R)}（check_level の値）。"""
    L4 = _check_level(ctx.family)
    if L4 is None:
        return {}
    fine = sorted((d for d in done if d[1] == L3 and (ctx.pref is None or d[2][1] <= ctx.pref.eps)),
                  key=lambda d: ctx.score(d[2]))
    xs = [d[0] for d in fine[:_check_count(e)]]
    xs += [d[0] for d in done if d[1] == L3 and any(np.array_equal(d[0], sd) for sd in seeds)
           and not any(np.array_equal(d[0], x) for x in xs)]
    out = {}
    for x in xs:
        if ctx.stopped():
            break
        for r in ctx.evaluate(np.array([x]), L4):
            out[tuple(x)] = r
    return out


def seed_points(family, seeds):
    """使う人の寸法 [{key: 値}] → [候補, 変数]（project 済み・重複なし）。足りない変数は範囲の真ん中。"""
    if not seeds:
        return np.empty((0, len(family.variables)))
    X = np.array([[float(sd.get(v.key, 0.5 * (v.lo + v.hi))) for v in family.variables] for sd in seeds])
    return np.unique(family.project(X), axis=0)
