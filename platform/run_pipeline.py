"""Rebuild every result the platform shows, from the organisers' data folder, in one command.

    python run_pipeline.py --data "<folder with the 5 case CSV files>"            # writes ./outputs
    python run_pipeline.py --data "<folder>" --out "<another folder>"             # writes elsewhere
    python run_pipeline.py --data "<folder>" --from study                          # rerun from a step

The data folder must hold sales_rows.csv, invoice_head.csv, invoice_lines.csv, promo_details.csv and
calendar_events.csv exactly as supplied. Nothing is downloaded and nothing leaves the machine.

Steps (about 4 minutes on a laptop):
  prep        clean the sales lines (team's cleaning rules) and build the weekly customer x brand panel
  baseline    ML baseline vs rules on a held-out year (Test 2) and the no-promotion baseline for every week
  impact      promotion episodes and their net incremental revenue under 7 comparisons
  candidates  Test 1 table for the decision candidates
  app_data    episode tables for the Prove page
  study       depth response (elasticity), value score, "worth it" model, recommendations, charts
  plan        combined 12-month plan and Test 1 on the headline decision (s6_plan.py, s7_test1.py)
  export      the small tables the platform reads -> <out>/platform/
"""
import argparse
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
NEEDED = ['sales_rows.csv', 'invoice_head.csv', 'invoice_lines.csv', 'promo_details.csv', 'calendar_events.csv']
STEPS = ['prep', 'baseline', 'impact', 'candidates', 'app_data', 'study', 'plan', 'export']


def run(cmd, env, cwd):
    t = time.time()
    print('  $', ' '.join(os.path.relpath(c, ROOT) if os.path.isabs(c) and c.startswith(ROOT) else c for c in cmd), flush=True)
    r = subprocess.run(cmd, env=env, cwd=cwd)
    if r.returncode != 0:
        sys.exit(f'\nStep failed: {" ".join(cmd)} (exit {r.returncode})')
    print(f'    done in {time.time() - t:.0f}s', flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', required=True, help='folder with the organisers\' CSV files')
    ap.add_argument('--out', default=os.path.join(ROOT, 'outputs'), help='output folder (default ./outputs)')
    ap.add_argument('--from', dest='start', default='prep', choices=STEPS, help='first step to run')
    a = ap.parse_args()

    data = os.path.abspath(a.data)
    missing = [f for f in NEEDED if not os.path.exists(os.path.join(data, f))]
    if missing:
        sys.exit(f'Missing in {data}: {", ".join(missing)}')
    out = os.path.abspath(a.out)
    work, study, platform = (os.path.join(out, x) for x in ('work', 'study', 'platform'))
    for d in (work, study, platform):
        os.makedirs(d, exist_ok=True)

    env = dict(os.environ, DQ_DATA=data, DQ_WORK_OUT=work, DQ_STUDY_OUT=study, DQ_CHARTS=os.path.join(study, 'charts'),
               DQ_PLATFORM=platform, PYTHONHASHSEED='0', MPLBACKEND='Agg')
    py = sys.executable
    W = os.path.join(ROOT, 'pipeline', 'work')
    S = os.path.join(ROOT, 'pipeline', 'study')
    todo = {
        'prep': [[py, os.path.join(W, 'prep.py'), data, work]],
        'baseline': [[py, os.path.join(W, 'baseline.py'), work]],
        'impact': [[py, os.path.join(W, 'impact.py'), work]],
        'candidates': [[py, os.path.join(W, 'candidates.py'), work]],
        'app_data': [[py, os.path.join(W, 'app_data.py'), work]],
        'study': [[py, os.path.join(S, f)] for f in ('s1_elasticity.py', 's2_score.py', 's3_model.py', 's4_recommend.py', 's5_charts.py')],
        'plan': [[py, os.path.join(S, f)] for f in ('s6_plan.py', 's7_test1.py') if os.path.exists(os.path.join(S, f))],
        'export': [[py, os.path.join(ROOT, 'pipeline', 'export.py')]],
    }
    t0 = time.time()
    print(f'Data   : {data}\nOutputs: {out}\n')
    for step in STEPS[STEPS.index(a.start):]:
        print(f'[{step}]', flush=True)
        if not todo[step]:
            print('    skipped (no script)')
        for cmd in todo[step]:
            run(cmd, env, cwd=os.path.dirname(cmd[1]))
    print(f'\nAll done in {time.time() - t0:.0f}s. Launch the platform with:\n'
          f'  streamlit run app/app.py' + ('' if out == os.path.join(ROOT, 'outputs') else f'   (set DQ_PLATFORM={platform} first)'))


if __name__ == '__main__':
    main()
