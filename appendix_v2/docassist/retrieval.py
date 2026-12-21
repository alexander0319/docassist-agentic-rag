from pathlib import Path
from collections import Counter,defaultdict
from dataclasses import asdict
import json,re,math,time,copy
from .contracts import CacheRequest,fingerprint,NullCache

def words(text):return re.findall(r'[a-z0-9_]+',text.lower())

class Corpus:
    def __init__(self,path):
        data=json.loads(Path(path).read_text(encoding='utf-8'))
        self.version=data['version'];self.documents=data['documents']
        self.by_id={d['id']:d for d in self.documents}
        if len(self.by_id)!=len(self.documents):raise ValueError('Duplicate document ID')
        # Recompute from actual content; do not trust a stale metadata hash or label.
        self.fingerprint=fingerprint(self.documents)

class Retriever:
    def __init__(self,corpus,config,cache=None):
        config.validate();self.corpus=corpus;self.config=config
        self.cache=cache if cache is not None else NullCache()
        self.encoder=self.reranker=self.vectors=None
        self.embedding_computed=self.embedding_reused=0
        started=time.perf_counter();self.chunks=[];self.by_source={}
        for doc in corpus.documents:
            tokens=doc['text'].split();stride=config.chunk_words-config.overlap_words
            for start in range(0,len(tokens),stride):
                text=' '.join(tokens[start:start+config.chunk_words])
                source_id='C'+str(len(self.chunks)+1).zfill(5)
                c={'source_id':source_id,'doc_id':doc['id'],'title':doc['title'],'version':doc['version'],
                   'text':text,'start_word':start,'end_word':min(start+config.chunk_words,len(tokens)),
                   'content_hash':fingerprint([doc['title'],text]),'source_url':doc['source_url']}
                self.chunks.append(c);self.by_source[source_id]=c
                if start+config.chunk_words>=len(tokens):break
        self.counts=[Counter(words(c['title']+' '+c['text'])) for c in self.chunks]
        self.lengths=[sum(c.values()) for c in self.counts]
        self.avg_length=sum(self.lengths)/max(1,len(self.lengths))
        self.postings=defaultdict(list)
        for i,counts in enumerate(self.counts):
            for term,freq in counts.items():self.postings[term].append((i,freq))
        if config.retrieval in {'dense','hybrid'}:self._init_dense()
        if config.rerank:
            from sentence_transformers import CrossEncoder
            self.reranker=CrossEncoder(config.reranker_model,revision=config.reranker_revision,
                device=config.embedding_device,trust_remote_code=False)
        self._sync();self.setup_seconds=time.perf_counter()-started

    @staticmethod
    def _sync():
        try:
            import torch
            if torch.cuda.is_available():torch.cuda.synchronize()
        except ImportError:pass

    def _request(self,kind,query='',chunk=None):
        cfg=self.config
        return CacheRequest(kind=kind,query=query,corpus_fingerprint=self.corpus.fingerprint,
            document_id=chunk['doc_id'] if chunk else '',document_input_hash=chunk['content_hash'] if chunk else '',
            encoder_id=cfg.embedding_model,encoder_revision=cfg.embedding_revision,
            encoding={'max_length':cfg.embedding_max_length,'normalize':cfg.embedding_normalize,'pooling':'model_default','format':'title_newline_text'},
            chunking={'words':cfg.chunk_words,'overlap':cfg.overlap_words},
            retrieval_settings={'method':cfg.retrieval,'candidate_k':cfg.candidate_k,'rerank':cfg.rerank,
                'reranker':cfg.reranker_model,'reranker_revision':cfg.reranker_revision})

    def _init_dense(self):
        import numpy as np,torch
        from sentence_transformers import SentenceTransformer
        cfg=self.config
        self.encoder=SentenceTransformer(cfg.embedding_model,revision=cfg.embedding_revision,
            device=cfg.embedding_device,trust_remote_code=False)
        self.encoder.max_seq_length=cfg.embedding_max_length
        matrix=[None]*len(self.chunks);missing=[]
        for i,c in enumerate(self.chunks):
            cached=None if cfg.diagnostic_reembed else self.cache.get(self._request('embedding',chunk=c))
            if cached is None:missing.append(i)
            else:matrix[i]=cached;self.embedding_reused+=1
        if missing:
            encoded=self.encoder.encode([self.chunks[i]['title']+'\n'+self.chunks[i]['text'] for i in missing],
                batch_size=32,normalize_embeddings=cfg.embedding_normalize,show_progress_bar=False)
            for i,vector in zip(missing,encoded):
                matrix[i]=vector;self.cache.put(self._request('embedding',chunk=self.chunks[i]),vector)
            self.embedding_computed+=len(missing)
        self.vectors=torch.as_tensor(np.asarray(matrix),device=cfg.index_device,dtype=torch.float32)

    def _bm25(self,query):
        scores=[0.0]*len(self.chunks);n=len(scores)
        for term in set(words(query)):
            matches=self.postings.get(term,[])
            if not matches:continue
            idf=math.log(1+(n-len(matches)+.5)/(len(matches)+.5))
            for i,freq in matches:
                scores[i]+=idf*freq*2.5/(freq+1.5*(.25+.75*self.lengths[i]/self.avg_length))
        return scores

    def _dense(self,query):
        import torch
        cfg=self.config
        if cfg.diagnostic_reembed:
            matrix=self.encoder.encode([c['title']+'\n'+c['text'] for c in self.chunks],batch_size=32,
                normalize_embeddings=cfg.embedding_normalize,show_progress_bar=False)
            self.vectors=torch.as_tensor(matrix,device=cfg.index_device,dtype=torch.float32)
        query_vector=self.encoder.encode([query],normalize_embeddings=cfg.embedding_normalize,show_progress_bar=False)
        v=torch.as_tensor(query_vector,device=cfg.index_device,dtype=torch.float32)
        return (self.vectors@v[0]).detach().cpu().tolist()

    def search(self,query):
        if not isinstance(query,str) or not query.strip() or len(query)>1200:raise ValueError('Invalid query')
        request=self._request('retrieval',query=query)
        cached=self.cache.get(request)
        if cached is not None:return cached
        cfg=self.config
        def rank(scores):return sorted(range(len(scores)),key=lambda i:(-scores[i],self.chunks[i]['source_id']))
        if cfg.retrieval=='bm25':scores=self._bm25(query);order=rank(scores)
        elif cfg.retrieval=='dense':scores=self._dense(query);order=rank(scores)
        else:
            fused=Counter()
            for ranked in (rank(self._bm25(query))[:48],rank(self._dense(query))[:48]):
                for pos,i in enumerate(ranked,1):fused[i]+=1/(60+pos)
            scores=[fused.get(i,0) for i in range(len(self.chunks))];order=rank(scores)
        order=order[:cfg.candidate_k]
        if self.reranker:
            rerank=self.reranker.predict([(query,self.chunks[i]['text']) for i in order],show_progress_bar=False)
            order=[i for _,i in sorted(zip(rerank,order),key=lambda p:-float(p[0]))]
        result=[{**copy.deepcopy(self.chunks[i]),'score':float(scores[i])} for i in order]
        self.cache.put(request,result)
        return result

    def read(self,source_id):
        if source_id not in self.by_source:raise ValueError('Unknown source_id')
        anchor=self.by_source[source_id]
        same=[c for c in self.chunks if c['doc_id']==anchor['doc_id']]
        pos=next(i for i,c in enumerate(same) if c['source_id']==source_id)
        return [{**copy.deepcopy(c),'score':1.0} for c in same[max(0,pos-1):pos+2]]

    def manifest(self):
        return {'documents':len(self.corpus.documents),'chunks':len(self.chunks),'corpus_fingerprint':self.corpus.fingerprint,
                'setup_seconds':self.setup_seconds,'embedding_computed':self.embedding_computed,
                'embedding_reused':self.embedding_reused,'embedding_revision':self.config.embedding_revision,
                'reranker_revision':self.config.reranker_revision if self.config.rerank else None}
    def close(self):
        self.encoder=self.reranker=self.vectors=None
        import gc;gc.collect()
