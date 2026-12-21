import os,json,sys,hashlib,time
from pathlib import Path
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
from docassist.retrieval import Corpus,Retriever
from docassist.contracts import RunConfig
from docassist.backends import HFBackend,ModelConfig
from docassist.benchmark import run_suite
import student_solution as impl
from update_probe import probe
raw=json.loads(Path('data/corpus_v1.json').read_text())
doc=next(d for d in raw['documents'] if d['id']=='labdesk:policy')
doc['text']=doc['text'].replace('three retrieval','four retrieval').replace('artifacts/report.json','artifacts/review-new.json')
assert 'four retrieval' in doc['text'] and 'review-new' in doc['text']
Path('data/edit.json').write_text(json.dumps(raw,ensure_ascii=False))
cache=impl.Cache()
qs=json.loads(Path('data/update_questions.json').read_text())
questions=[dict(id=q['id'],question=q['question'],evidence_docs=q['evidence_docs']) for q in qs]
ref=json.loads(Path('configs/experiment_fixed.json').read_text())
ref['model']['local_files_only']=True
backend=HFBackend(ModelConfig(**ref['model']))
report=[]
for j,path in enumerate(['data/corpus_v1.json','data/corpus_v1.json','data/corpus_v2.json','data/edit.json']):
    name='change'+str(j)
    ref['run'].update(name=name,retrieval='hybrid',embedding_device='cuda',index_device='cuda')
    ref.pop('question_ids',None)
    ref.update(questions='data/update_questions.json',cache_condition='warm_sequence',corpus=path)
    p=Path('configs/'+name+'.json');p.write_text(json.dumps(ref,indent=2))
    rc=RunConfig(**ref['run'])
    ret=Retriever(Corpus(path),rc,cache)
    out=Path('results')/name
    rows,_=run_suite(questions,backend,ret,rc,out,1,'warm_sequence',impl)
    r=rows[0];info=dict(path=path,answer=r['final'],hits=r['cache_hits'],misses=r['cache_misses'],**ret.manifest())
    print(info,flush=True);report.append(info)
    (out/'source_hashes.json').write_text(json.dumps({str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in [p,Path(path),Path('changes.py'),Path('student_solution.py'),Path(ref['questions']),*Path('docassist').glob('*.py')]}))
    ret.close()
Path('update_probe_edit.json').write_text(json.dumps(report,indent=2))
backend.close()
Path('update_probe_dense.json').write_text(json.dumps(probe('student',True),indent=2))