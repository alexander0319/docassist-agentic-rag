import os,sys,json,hashlib,time,traceback
from pathlib import Path
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
from docassist.backends import HFBackend,ModelConfig
from docassist.contracts import RunConfig,load_implementation
from docassist.retrieval import Corpus,Retriever
from docassist.benchmark import run_suite
session=sys.argv[1]
backend=None
for name in sys.argv[2:]:
    p=Path('configs/'+name+'.json')
    cfg=json.loads(p.read_text())
    mc=ModelConfig(**cfg['model'])
    rc=RunConfig(**cfg['run'])
    impl=load_implementation(rc.implementation)
    target=Path('results')/(session+'_'+name)
    print(target,flush=True)
    try:
        if backend is None: backend=HFBackend(mc)
        assert mc.model_id==backend.config.model_id and mc.quant_bits==backend.config.quant_bits
        backend.config.cache_implementation=mc.cache_implementation
        backend.config.diagnostic_empty_cache=mc.diagnostic_empty_cache
        backend.config.max_new_tokens=mc.max_new_tokens
        questions=json.loads(Path(cfg['questions']).read_text())
        if cfg.get('question_ids'): questions=[q for q in questions if q['id'] in cfg['question_ids']]
        ret=Retriever(Corpus(cfg['corpus']),rc,impl.Cache())
        rows,s=run_suite(questions,backend,ret,rc,target,cfg['repetitions'],cfg['cache_condition'],impl)
        ret.close()
        paths=list(Path('docassist').glob('*.py'))+[Path('student_solution.py'),Path('series.py'),p,Path(cfg['corpus']),Path(cfg['questions'])]
        (target/'source_hashes.json').write_text(json.dumps({str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in paths},indent=2))
        print(s,flush=True)
    except Exception:
        target.mkdir(exist_ok=True,parents=True)
        (target/'failure.log').write_text(traceback.format_exc())
        traceback.print_exc()
if backend: backend.close()