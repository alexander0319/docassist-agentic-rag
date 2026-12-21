"""Direct Hugging Face inference. No endpoint, tunnel or external paid API."""
from dataclasses import dataclass,asdict
import gc
import time

REVISIONS={
 'Qwen/Qwen3-0.6B':'c1899de289a04d12100db370d81485cdf75e47ca',
 'Qwen/Qwen3-1.7B':'70d244cc86ccca08cf5af4e1e306ecf908b1ad5e',
 'Qwen/Qwen3-4B-Instruct-2507':'cdbee75f17c01a7cc42f958dc650907174af0554'}

@dataclass
class ModelConfig:
    model_id: str='Qwen/Qwen3-1.7B'
    revision: str|None=None
    device: str='auto'
    quant_bits: int=0  # 0=FP16 on GPU, FP32 on CPU; 4/8 need CUDA + bitsandbytes
    cache_implementation: str='dynamic'  # none, dynamic, static, offloaded, quantized
    max_new_tokens: int=256
    seed: int=42
    do_sample: bool=False
    temperature: float=.7
    attention_backend: str='sdpa'
    cache_dir: str|None=None
    local_files_only: bool=False
    diagnostic_empty_cache: bool=False


class HFBackend:
    def __init__(self,config:ModelConfig):
        import torch
        from transformers import AutoTokenizer,AutoModelForCausalLM,BitsAndBytesConfig
        self.config=config
        self.device=('cuda' if torch.cuda.is_available() else 'cpu') if config.device=='auto' else config.device
        if self.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA requested but unavailable')
        if self.device=='cpu' and config.quant_bits:raise ValueError('This teaching loader only supports bitsandbytes on CUDA')
        if self.device=='cpu' and config.model_id!='Qwen/Qwen3-0.6B':
            raise ValueError('CPU smoke test: select Qwen/Qwen3-0.6B. Full benchmark needs CUDA.')
        if config.cache_implementation in {'offloaded','offloaded_static','quantized'} and self.device!='cuda':
            raise ValueError('Use CUDA for this optional cache experiment')
        if config.quant_bits not in (0,4,8):raise ValueError('quant_bits must be 0,4,8')
        if not 32<=config.max_new_tokens<=256:raise ValueError('Scored output budget must be 32..256 tokens')
        revision=config.revision or REVISIONS.get(config.model_id)
        if revision is None:
            raise ValueError('Specify an immutable revision for a custom model')
        config.revision=revision
        started=time.perf_counter()
        common=dict(revision=revision,cache_dir=config.cache_dir,local_files_only=config.local_files_only,trust_remote_code=False)
        self.tokenizer=AutoTokenizer.from_pretrained(config.model_id,**common)
        kwargs=dict(torch_dtype=torch.float16 if self.device=='cuda' else torch.float32,
                    low_cpu_mem_usage=True,attn_implementation=config.attention_backend,**common)
        if config.quant_bits:
            kwargs['quantization_config']=BitsAndBytesConfig(load_in_4bit=config.quant_bits==4,
                load_in_8bit=config.quant_bits==8,bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_quant_type='nf4')
            kwargs['device_map']={'':0}  # do not silently spill weights to CPU
        self.model=AutoModelForCausalLM.from_pretrained(config.model_id,**kwargs)
        if not config.quant_bits:self.model.to(self.device)
        self.model.eval()
        if self.tokenizer.pad_token_id is None:self.tokenizer.pad_token=self.tokenizer.eos_token
        self.tokenizer.padding_side='left'
        if self.device=='cuda':torch.cuda.synchronize()
        self.load_seconds=time.perf_counter()-started

    def _text(self,messages):
        return self.tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)

    def count_tokens(self,messages):
        return len(self.tokenizer(self._text(messages),add_special_tokens=False)['input_ids'])

    def count_text(self,text):
        return len(self.tokenizer(text,add_special_tokens=False)['input_ids'])

    def generate(self,messages):
        import torch
        from transformers import set_seed,StoppingCriteria,StoppingCriteriaList
        cfg=self.config;set_seed(cfg.seed)
        if self.device=='cuda':torch.cuda.synchronize()
        start=time.perf_counter()
        inputs=self.tokenizer(self._text(messages),return_tensors='pt',add_special_tokens=False).to(self.device)
        n=inputs['input_ids'].shape[1]
        backend=self
        class FirstToken(StoppingCriteria):
            seconds=None
            def __call__(self,input_ids,scores,**kwargs):
                if self.seconds is None:
                    if backend.device=='cuda':torch.cuda.synchronize()
                    self.seconds=time.perf_counter()-start
                if cfg.diagnostic_empty_cache and backend.device=='cuda':torch.cuda.empty_cache()
                return False
        probe=FirstToken()
        kwargs=dict(max_new_tokens=cfg.max_new_tokens,do_sample=cfg.do_sample,
                    pad_token_id=self.tokenizer.pad_token_id,
                    stopping_criteria=StoppingCriteriaList([probe]))
        if cfg.do_sample:kwargs.update(temperature=cfg.temperature,top_p=.8,top_k=20)
        if cfg.cache_implementation=='none':kwargs['use_cache']=False
        else:
            kwargs.update(use_cache=True,cache_implementation=cfg.cache_implementation)
            if cfg.cache_implementation=='quantized':kwargs['cache_config']={'backend':'quanto','nbits':4}
        with torch.inference_mode():result=self.model.generate(**inputs,**kwargs)
        ids=result[0,n:];text=self.tokenizer.decode(ids,skip_special_tokens=True)
        if self.device=='cuda':torch.cuda.synchronize()
        return {'text':text,'input_tokens':n,'output_tokens':len(ids),
                'seconds':time.perf_counter()-start,'ttft_seconds':probe.seconds}

    def manifest(self):
        return {'type':'huggingface_local','model':asdict(self.config),'device':self.device,
                'load_seconds':self.load_seconds,'thinking':False,
                'ttft_note':'Measured inside the first model call, includes tokenization; not time to final answer.'}

    def close(self):
        self.model=None;self.tokenizer=None;gc.collect()
        import torch
        if torch.cuda.is_available():torch.cuda.empty_cache()


class ScriptedBackend:
    """Deterministic harness test fixture. It is not an LLM or a performance result."""
    def __init__(self,responses):self.responses=iter(responses)
    def count_tokens(self,messages):return sum(len(m['content'].split()) for m in messages)
    def count_text(self,text):return len(text.split())
    def generate(self,messages):
        import json
        start=time.perf_counter();answer=next(self.responses)
        text=answer if isinstance(answer,str) else json.dumps(answer)
        return {'text':text,'input_tokens':self.count_tokens(messages),'output_tokens':len(text.split()),'seconds':time.perf_counter()-start,'ttft_seconds':None}
    def manifest(self):return {'type':'scripted_test_fixture','benchmark_eligible':False}
