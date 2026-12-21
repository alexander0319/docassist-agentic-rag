from pathlib import Path
from dataclasses import asdict
from importlib import metadata
import json,csv,os,platform,threading,random,statistics,time,hashlib,math
from .runner import run_question

class RSSSampler:
    def __init__(self):self.peak=0;self.stop=threading.Event()
    def __enter__(self):
        import psutil
        p=psutil.Process(os.getpid())
        def measure():
            while not self.stop.is_set():
                try:self.peak=max(self.peak,p.memory_info().rss)
                except psutil.Error:pass
                self.stop.wait(.05)
        self.worker=threading.Thread(target=measure,daemon=True);self.worker.start();return self
    def __exit__(self,*args):self.stop.set();self.worker.join(timeout=1)

def environment():
    import torch
    packages={}
    for name in ['torch','transformers','sentence-transformers','accelerate','bitsandbytes','psutil','numpy']:
        try:packages[name]=metadata.version(name)
        except metadata.PackageNotFoundError:packages[name]=None
    return {'python':platform.python_version(),'platform':platform.platform(),'packages':packages,
        'torch_threads':torch.get_num_threads(),'cuda_build':torch.version.cuda,
        'gpu':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        'gpu_memory_bytes':torch.cuda.get_device_properties(0).total_memory if torch.cuda.is_available() else None}

def run_suite(questions,backend,retriever,config,directory,repetitions=1,cache_condition='cold',implementation=None):
    if backend.manifest().get('type')!='huggingface_local':raise ValueError('Only real local-model backends are scored')
    if cache_condition not in {'cold','warm_sequence'}:raise ValueError('Invalid cache condition')
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=False)
    env=environment();env.update(config=asdict(config),backend=backend.manifest(),retrieval=retriever.manifest(),
        cache_condition=cache_condition,repetitions=repetitions,
        timing_scope='Resident warmed model; setup/download separate; all online calls, tools, packing and retries included.',
        ram_scope='Process RSS sampled every 50 ms; brief peaks may be missed.',
        vram_scope='PyTorch allocated/reserved process peaks, not the whole device.')
    warm=backend.generate([{'role':'user','content':'Say Ready.'}]);env['model_warmup_seconds']=warm['seconds']
    (directory/'manifest.json').write_text(json.dumps(env,indent=2),encoding='utf-8')
    rows=[]
    for rep in range(repetitions):
        order=list(questions);random.Random(42+rep).shuffle(order)
        for q in order:
            if cache_condition=='cold':retriever.cache.clear('retrieval')
            with RSSSampler() as sampler:row=run_question(q['question'],backend,retriever,config,implementation)
            row.update(question_id=q['id'],repetition=rep,cache_condition=cache_condition,peak_rss_bytes=sampler.peak or None)
            # Evaluation labels are read here only AFTER inference.
            gold=set(q.get('evidence_docs',[]))
            retrieved={retriever.by_source[x]['doc_id'] for x in row['retrieved_source_ids']}
            row['retrieval_diagnostic']={'gold_doc_recall':len(gold&retrieved)/len(gold) if gold else None,
                'note':'Document retrieval recall is not answer correctness; cited passages need semantic review.'}
            rows.append(row)
            with (directory/'traces.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(row,ensure_ascii=False)+'\n')
            print(q['id'],rep,row['status'],round(row['elapsed_seconds'],2),'seconds',flush=True)
    fields=['question_id','repetition','status','elapsed_seconds','model_seconds','tool_seconds','packing_seconds',
        'model_calls','tool_calls','input_tokens','output_tokens','peak_rss_bytes','peak_vram_allocated_bytes',
        'peak_vram_reserved_bytes','cache_hits','cache_misses']
    with (directory/'metrics.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)
    with (directory/'quality_review.csv').open('w',newline='',encoding='utf-8') as f:
        fields=['question_id','repetition','status','answer','citations','abstain','correctness_0_5','grounding_0_3','uncertainty_version_0_2','notes']
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for r in rows:
            final=r['final'] or {}
            w.writerow({**{k:r[k] for k in ('question_id','repetition','status')},'answer':final.get('answer',''),
                        'citations':json.dumps(final.get('citations',[])),'abstain':final.get('abstain','')})
    summary={'attempts':len(rows),'finished':sum(r['status']=='finished' for r in rows),
        'median_attempt_seconds':statistics.median(r['elapsed_seconds'] for r in rows) if rows else None,
        'quality':'No automatic semantic grade. Fill quality_review.csv; failed attempts count as zero.'}
    (directory/'summary.json').write_text(json.dumps(summary,indent=2))
    return rows,summary

def compare(reference,candidate):
    def index(rows):
        d={(r['question_id'],r['repetition']):r for r in rows}
        if len(d)!=len(rows) or not d:raise ValueError('Empty/duplicate result rows')
        return d
    a,b=index(reference),index(candidate)
    if set(a)!=set(b):raise ValueError('Same questions and repetitions required')
    for k in a:
        if a[k]['corpus_fingerprint']!=b[k]['corpus_fingerprint'] or a[k]['cache_condition']!=b[k]['cache_condition']:
            raise ValueError('Corpus/cache conditions differ')
        if any(not math.isfinite(r['elapsed_seconds']) or r['elapsed_seconds']<=0 for r in (a[k],b[k])):
            raise ValueError('Positive finite elapsed times required')
    if any(r['status']!='finished' for r in [*a.values(),*b.values()]):
        return {'eligible':False,'reason':'At least one failed/unfinished request; cannot claim a qualifying speedup.'}
    qids={k[0] for k in a}
    ratios=[statistics.median(a[k]['elapsed_seconds'] for k in a if k[0]==qid)/
            statistics.median(b[k]['elapsed_seconds'] for k in b if k[0]==qid) for qid in qids]
    return {'eligible':True,'median_paired_speedup':statistics.median(ratios),
        'warning':'Apply reviewed quality floor, hardware equality and reverse-order repeated runs separately.'}
