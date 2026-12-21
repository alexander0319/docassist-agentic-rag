"""Run from the extracted course directory on one T4. Never reads expected answer points."""
from pathlib import Path
import json,sys,subprocess,os,time,shutil,hashlib
from huggingface_hub import snapshot_download
from docassist.backends import REVISIONS
from docassist.cli import run
from docassist.benchmark import compare
def read(n):
    return json.loads(Path('configs',n+'.json').read_text())
def write(n,c):
    Path('configs',n+'.json').write_text(json.dumps(c,indent=2))
def invoke(*args):
    subprocess.run([sys.executable,*args],check=True)
def cache_model(model,rev):
    t=time.perf_counter()
    snapshot_download(model,revision=rev,allow_patterns=['*.json','*.safetensors','*.txt','*.jinja','*.model'],ignore_patterns=['onnx/*','openvino/*'])
    print(model,rev,time.perf_counter()-t,flush=True)
def series(label,names):
    invoke('series.py',label,*names)
def rows(name):
    return [json.loads(x) for x in Path('results',name,'traces.jsonl').read_text().splitlines()]
def main(task):
    assert task in ['smoke','research','final']
    PLAN=[("F",["reference","efficient_final"]),("Q",["quality_final"]),("R",["efficient_final","reference"])]

    refs=[read(k) for k in ['reference','efficient_final','quality_final']]
    for name in sorted(set(c['model']['model_id'] for c in refs)):
        cache_model(name,REVISIONS[name])
    c=refs[-1]['run']
    cache_model(c['embedding_model'],c['embedding_revision'])
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    if task=='smoke':
        for name,c in zip(['sm_ref','sm_e','sm_q'],refs):
            c.update(question_ids=['dev-01','dev-02'],repetitions=1);write(name,c)
            series('smoke',[name])
    if task=='research':
        f=Path('student_solution.py');code=f.read_bytes()
        try:
            shutil.copyfile('pilot_solution.py',f)
            invoke('update_probe.py','--module','student','--output','update_probe.json')
            series('study',['experiment_fixed','experiment_agent','chunk_120','chunk_400','context_900','context_2800','hybrid8','repeat3'])
            series('AB',['dynamic','static','flush'])
            series('BA',['flush','static','dynamic'])
            invoke('changes.py')
            shutil.copyfile('comparison_solution.py',f)
            series('pilot4',['compact','deep'])
        finally: f.write_bytes(code)
    if task=='final':
        for label,names in PLAN:
            series(label,names)
        for label in ('F','R'):
            print(label,compare(rows(label+'_reference'),rows(label+'_efficient_final')))
if __name__=='__main__':main(sys.argv[1])
