"""「🔬 共鳴の解析」タブの画面の確認（Streamlit の AppTest。S4 を使うので WSL で、リポジトリの直下から）:

    python tests/resonance_ui_check.py

Si の球（直径 150 nm、周期 300 nm、基板 n = 1.5）の構造で、タブが例外なく描けること、①〜④のボタンで計算が
終わって図・表が出ること、扱えない構造（粒子が 2 層）では説明が出ることを確かめる。波長は少なくして短くしている。
"""
import os
import sys
import time

from streamlit.testing.v1 import AppTest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

SI = 'cSi_Green2008'
SPHERE = {'id': 1, 'type': 'sphere', 'material': SI, 'bg_material': '__ENV__', 'radius_nm': 75.0, 'n_slices': 16}
FAIL = []


def check(name, ok, detail=''):
    print(f"{'OK  ' if ok else 'NG  '} {name}{('  ' + detail) if detail else ''}")
    if not ok:
        FAIL.append(name)


def app(layers):
    from iridis_app.resonance_app import TAB_RESONANCE
    at = AppTest.from_file('iridis.py', default_timeout=600)
    at.session_state['app_mode'] = '2次元周期アレイ (2D)'
    at.session_state['a2d_tab'] = TAB_RESONANCE
    at.session_state['array_layers'] = layers
    at.session_state['_array_layer_id'] = len(layers)
    at.session_state['pitch_x'] = 300.0
    at.session_state['norder'] = 49
    at.session_state['res_sp_wlmin'] = 520.0
    at.session_state['res_sp_wlmax'] = 600.0
    at.session_state['res_sp_wlstep'] = 20.0
    at.session_state['res_m_n'] = 3
    at.session_state['res_m_step'] = 20.0
    at.session_state['res_f_nz'] = 10
    return at


def errors(at):
    return [str(e.value) for e in at.exception] + [e.value for e in at.error]


def wait(at, kind, limit=600):
    """裏の計算が終わるまで画面を描き直す（ポーリングの rerun を AppTest で回す）。"""
    t0 = time.time()
    while time.time() - t0 < limit:
        job = at.session_state['res_job'] if 'res_job' in at.session_state else None
        if job is not None and job['kind'] == kind and not job['thread'].is_alive():
            at.run()
            return job
        time.sleep(1.0)
        at.run()
    return None


def button(at, key):
    return next(b for b in at.button if b.key == key)


def main():
    t0 = time.time()
    at = app([SPHERE])
    at.run()
    check('タブを描ける', not errors(at), '; '.join(errors(at))[:300])
    check('孤立した球の図と表が出る（計算前）', len(at.dataframe) >= 1)

    button(at, 'res_sp_go').click().run()
    job = wait(at, 'spectrum')
    res = at.session_state['res_results'].get('spectrum') if 'res_results' in at.session_state else None
    check('① 多重極の計算が終わる', job is not None and job['error'] is None and res is not None,
          (job or {}).get('error') or '')
    if res is not None:
        import numpy as np
        s = res['R_total'] + res['T_total'] + res['A_particle'] + res['A_other']
        check('① R+T+A = 1', float(np.nanmax(np.abs(s - 1))) < 1e-3, f"{float(np.nanmax(np.abs(s - 1))):.1e}")
    check('① 描き直しで例外なし', not errors(at), '; '.join(errors(at))[:300])

    button(at, 'res_f_go').click().run()
    job = wait(at, 'fields')
    check('② 場の断面の計算が終わる', job is not None and job['error'] is None, (job or {}).get('error') or '')
    check('② 描き直しで例外なし', not errors(at), '; '.join(errors(at))[:300])

    button(at, 'res_m_go').click().run()
    job = wait(at, 'map')
    check('③ 寸法の地図の計算が終わる', job is not None and job['error'] is None, (job or {}).get('error') or '')
    check('③ 描き直しで例外なし', not errors(at), '; '.join(errors(at))[:300])

    at.session_state['res_c_nb'] = 81
    at.session_state['res_c_sl'] = False
    at.run()
    button(at, 'res_c_go').click().run()
    job = wait(at, 'conv')
    check('④ 収束の確認が終わる', job is not None and job['error'] is None, (job or {}).get('error') or '')
    check('④ 描き直しで例外なし', not errors(at), '; '.join(errors(at))[:300])

    # 解析記録: JSON にして戻し、記録の画面の関数で描ける
    import json
    from iridis_app.records import to_jsonable
    from iridis_app.resonance_app import pack_saved
    res = at.session_state['res_results']
    saved = json.loads(json.dumps(to_jsonable(pack_saved(res, res['spectrum']['key']), 9)))
    check('記録に ①・③・④ が入る', set(saved) == {'spectrum', 'map', 'conv'}, str(sorted(saved)))

    def show(saved):
        from RCWA2D.material_spec import resolve_nk_fn
        from iridis_app.resonance_app import render_saved
        render_saved(saved, resolve_nk_fn('cSi_Green2008'), 1.0)
    at3 = AppTest.from_function(show, args=(saved,), default_timeout=60)
    at3.run()
    check('記録の画面で描ける', not errors(at3) and len(at3.get('plotly_chart')) == 3, '; '.join(errors(at3))[:300])

    at2 = app([SPHERE, dict(SPHERE, id=2)])
    at2.run()
    msg = ' '.join(i.value for i in at2.info)
    check('粒子が 2 層の構造では説明が出る', '粒子の層が 2 つ' in msg and not errors(at2), msg[:120])
    print(f'{time.time() - t0:.0f} 秒')
    if FAIL:
        print('NG:', FAIL)
        sys.exit(1)
    print('すべて OK')


if __name__ == '__main__':
    main()
