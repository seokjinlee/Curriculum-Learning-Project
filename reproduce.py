"""Reproduce archived analysis or train from scratch in a new directory.
Never overwrite original archived measurements. Run from the submission root.
"""
from pathlib import Path
import argparse, shutil, subprocess, sys, json
import hashlib

ROOT=Path(__file__).resolve().parent
CODE=('dataset.py','data_scale.py','model.py','verify.py','calibrate.py','experiment.py','audit.py','analyze.py','paper_figures.py')
CSV=('allocations.csv','compute_matched.csv','configuration_summary.csv','graph_edges.csv','graph_hierarchy.csv','learning_curves.csv','paired_all.csv','paired_by_configuration.csv','paired_results.csv','run_summary.csv','test_results.csv')

def verify_manifest():
    manifest=json.loads((ROOT/'manifest.json').read_text())['files']
    bad=[name for name,sha in manifest.items() if not (ROOT/name).is_file() or hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=sha]
    if bad: raise SystemExit('Archive integrity check failed: '+', '.join(bad))
    print(f'Archive integrity passed ({len(manifest)} files)',flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--mode',choices=['analysis','fresh'],required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--workers',type=int,default=4);p.add_argument('--skip-integrity',action='store_true',help='Allow intentionally modified source files.');a=p.parse_args()
    if a.workers<1:p.error('--workers must be positive')
    out=a.output.resolve()
    if out.exists():p.error('output must be a new directory to avoid overwriting data')
    if not a.skip_integrity:verify_manifest()
    out.mkdir(parents=True)
    for name in CODE:shutil.copy2(ROOT/name,out/name)
    shutil.copytree(ROOT/'reference',out/'reference')
    if a.mode=='analysis':shutil.copytree(ROOT/'results',out/'results')
    else:(out/'results').mkdir()
    def run(*args):
        print('+',sys.executable,*args,flush=True);subprocess.run([sys.executable,*args],cwd=out,check=True)
    run('verify.py');run('calibrate.py','--workers',str(a.workers))
    if a.mode=='fresh':
        run('experiment.py','--workers',str(a.workers));run('experiment.py','--extra','--workers',str(a.workers))
    run('audit.py');run('analyze.py');run('paper_figures.py')
    # Compare outputs without treating fresh hardware-dependent timing or bitwise agreement as prerequisites.
    import pandas as pd
    from pandas.testing import assert_frame_equal
    compare={}
    for name in CSV:
        try:
            assert_frame_equal(pd.read_csv(ROOT/name),pd.read_csv(out/name),check_exact=False,rtol=1e-9,atol=1e-10)
            compare[name]='matches archived table within tolerance'
        except AssertionError:compare[name]='differs from archive (inspect generated table; fresh runs may differ)'
    (out/'comparison.json').write_text(json.dumps({'mode':a.mode,'aggregate_csv_comparison':compare},indent=2)+'\n')
    print(json.dumps(compare,indent=2));print('Completed:',out)
    if a.mode=='analysis' and any(not s.startswith('matches') for s in compare.values()):raise SystemExit('Archived analysis differs from saved tables; inspect comparison.json')

if __name__=='__main__':main()
