"""Real integration probe: same cache instance, changed content, no stale search.
Use --dense to measure incremental embedding reuse as well. Model inference is not
part of this probe; never report these timings as end-to-end agent speedups.
"""
import argparse,importlib,json,time
from dataclasses import replace
from docassist.retrieval import Corpus,Retriever
from docassist.contracts import RunConfig,load_implementation

def probe(implementation='student',dense=False):
    impl=load_implementation(implementation) if implementation in {'student','baseline'} else importlib.import_module(implementation)
    cfg=RunConfig(retrieval='hybrid' if dense else 'bm25');cache=impl.Cache();rows=[]
    query='LabDesk current retrieval action limit report artifacts path'
    for path in ['data/corpus_v1.json','data/corpus_v1.json','data/corpus_v2.json']:
        t=time.perf_counter();retriever=Retriever(Corpus(path),cfg,cache);hits=retriever.search(query)
        row=dict(path=path,seconds=time.perf_counter()-t,cache_hits=cache.hits,cache_misses=cache.misses,
                 retrieved=[{'source_id':x['source_id'],'doc_id':x['doc_id'],'text':x['text']} for x in hits],**retriever.manifest())
        rows.append(row);retriever.close()
    updated=[x['text'] for x in rows[-1]['retrieved'] if x['doc_id']=='labdesk:policy']
    if not updated or not any('updated_report.json' in x for x in updated):raise AssertionError('Changed policy not retrieved; stale cache or poor search')
    return rows

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--module',default='student');p.add_argument('--dense',action='store_true');p.add_argument('--output',default='update_probe.json');a=p.parse_args()
    rows=probe(a.module,a.dense);open(a.output,'w',encoding='utf-8').write(json.dumps(rows,indent=2));print('Saved',a.output)
