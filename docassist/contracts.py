from __future__ import annotations
from dataclasses import dataclass,field,asdict
from typing import Callable,Any
import hashlib,json

def fingerprint(value):
    return hashlib.sha256(json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()

@dataclass
class RunConfig:
    name:str='baseline'
    mode:str='agent'  # agent or fixed; quality submission must use agent
    implementation:str='baseline'  # baseline or student
    retrieval:str='bm25'  # bm25, dense or hybrid
    chunk_words:int=220
    overlap_words:int=40
    candidate_k:int=12
    evidence_tokens:int=1800
    max_input_tokens:int=4096
    max_tool_calls:int=4
    max_model_calls:int=4
    embedding_model:str='sentence-transformers/all-MiniLM-L6-v2'
    embedding_revision:str='1110a243fdf4706b3f48f1d95db1a4f5529b4d41'
    embedding_device:str='cpu'
    index_device:str='cpu'
    embedding_max_length:int=256
    embedding_normalize:bool=True
    rerank:bool=False
    reranker_model:str='cross-encoder/ms-marco-MiniLM-L6-v2'
    reranker_revision:str='233902d25c440f23af6f7d6e94d2946bac0bee0a'
    diagnostic_reembed:bool=False
    def validate(self):
        if self.mode not in {'agent','fixed'}:raise ValueError('Unknown mode')
        if self.implementation not in {'baseline','student'}:raise ValueError('Unknown implementation')
        if self.retrieval not in {'bm25','dense','hybrid'}:raise ValueError('Unknown retrieval')
        if not 0<=self.overlap_words<self.chunk_words:raise ValueError('Invalid chunk overlap')
        if not 1<=self.candidate_k<=48:raise ValueError('candidate_k outside 1..48')
        if not 0<=self.evidence_tokens<=3000:raise ValueError('evidence_tokens outside 0..3000')
        if not 512<=self.max_input_tokens<=4096:raise ValueError('Scored input limit is at most 4096 tokens')
        if not 1<=self.max_tool_calls<=6 or not 1<=self.max_model_calls<=6:raise ValueError('Call budget outside 1..6')

@dataclass(frozen=True)
class CacheRequest:
    """Some fields are irrelevant for a given namespace; do not hash blindly.

    embedding values are vectors for exact model_input. Reuse unchanged text even
    when another document changes. retrieval values include source IDs/content and
    depend on the complete corpus fingerprint. These are never final answers.
    """
    kind:str  # embedding or retrieval
    query:str=''
    corpus_fingerprint:str=''
    document_id:str=''
    document_input_hash:str=''
    encoder_id:str=''
    encoder_revision:str=''
    encoding:dict=field(default_factory=dict)
    chunking:dict=field(default_factory=dict)
    retrieval_settings:dict=field(default_factory=dict)

def render_evidence(items):
    """The exact representation counted against evidence_tokens and shown to the LLM."""
    return '\n\n'.join('['+x['source_id']+'] '+x['title']+' | '+x['version']+'\n'+x['text'] for x in items)

class NullCache:
    """Valid uncached baseline. No stale entries, but no reuse credit."""
    hits=0;misses=0
    def get(self,request):self.misses+=1;return None
    def put(self,request,value):pass
    def clear(self,kind=None):self.hits=self.misses=0

class Baseline:
    Cache=NullCache
    @staticmethod
    def pack_context(question,candidates,token_budget,count_tokens):
        # Simple first-fit baseline: no diversity or overlap optimization.
        chosen=[]
        for item in candidates:
            if count_tokens(render_evidence(chosen+[item]))<=token_budget:chosen.append(item)
        return chosen
    @staticmethod
    def choose_action(state,propose):
        if not state['actions']:
            return {'action':'search','query':state['question']}
        return propose('Choose whether the current evidence is enough; search/read more only if needed. '+
                       ('Finish now, or explicitly abstain if evidence is missing.' if state['remaining_tools']==0 or state['remaining_models']<=1 else ''))

def load_implementation(name):
    if name=='baseline':return Baseline
    if name=='student':
        import student_solution
        return student_solution
    raise ValueError('Unknown implementation: '+name)
