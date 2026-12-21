"""Run from the student directory: python -m docassist.cli --help."""
import argparse,json,importlib,hashlib,time
from pathlib import Path
from dataclasses import asdict
from .contracts import RunConfig,load_implementation
from .backends import ModelConfig,HFBackend
from .retrieval import Corpus,Retriever
from .benchmark import run_suite

def run(config_path,output,limit=None,cpu=False,module=None,repetitions=None,questions_path=None,corpus_path=None):
    raw=json.loads(Path(config_path).read_text());cfg=RunConfig(**raw['run']);model=ModelConfig(**raw.get('model',{}))
    if cpu:model.model_id='Qwen/Qwen3-0.6B';model.revision=None;model.device='cpu';model.quant_bits=0
    impl=importlib.import_module(module) if module else load_implementation(cfg.implementation)
    corpus=Corpus(corpus_path or raw.get('corpus','data/corpus_v1.json'))
    questions=json.loads(Path(questions_path or raw.get('questions','data/dev_questions.json')).read_text())
    if raw.get('question_ids'):questions=[q for q in questions if q['id'] in raw['question_ids']]
    if limit:questions=questions[:limit]
    backend=retriever=None
    try:
        backend=HFBackend(model);retriever=Retriever(corpus,cfg,impl.Cache())
        result=run_suite(questions,backend,retriever,cfg,output,repetitions or raw.get('repetitions',1),raw.get('cache_condition','cold'),impl)
        files=list(Path('docassist').glob('*.py'))+[Path('student_solution.py'),Path(config_path)]
        hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files if p.exists()}
        Path(output,'source_hashes.json').write_text(json.dumps(hashes,indent=2))
        return result
    finally:
        if retriever:retriever.close()
        if backend:backend.close()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',default='configs/baseline.json');p.add_argument('--output',required=True)
    p.add_argument('--limit',type=int);p.add_argument('--cpu',action='store_true');p.add_argument('--module');p.add_argument('--repetitions',type=int)
    p.add_argument('--questions');p.add_argument('--corpus');a=p.parse_args()
    run(a.config,a.output,a.limit,a.cpu,a.module,a.repetitions,a.questions,a.corpus)
