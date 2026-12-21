"""Public behavioural checks. Usage: python check_contracts.py [module_name].
The untouched student TODOs are expected to fail. Tests do not grade answer quality.
"""
import importlib,sys,unittest,copy
from dataclasses import replace
from docassist.contracts import CacheRequest,render_evidence
from docassist.runner import parse_action,validate_pack
MODULE=importlib.import_module(sys.argv[1] if len(sys.argv)>1 else 'student_solution')
sys.argv=sys.argv[:1]

def candidate(i,doc='a',text=None,start=0,score=10):
    return dict(source_id='C'+str(i).zfill(5),doc_id=doc,title='Title',version='v1',
        text=text or ('evidence '+str(i)),start_word=start,end_word=start+10,score=score,content_hash=str(i))

def state(**kwargs):
    return dict(question='How does caching work?',evidence=[],actions=[],errors=[],remaining_tools=3,
        remaining_models=3,allowed_source_ids=[],**kwargs)

class PublicContracts(unittest.TestCase):
    def test_cache_hit_and_query_isolation(self):
        c=MODULE.Cache();r=CacheRequest('retrieval',query='alpha',corpus_fingerprint='v1')
        c.put(r,[1]);self.assertEqual(c.get(r),[1]);self.assertIsNone(c.get(replace(r,query='beta')))
    def test_cache_content_change(self):
        c=MODULE.Cache();r=CacheRequest('retrieval',query='q',corpus_fingerprint='hash1')
        c.put(r,[1]);self.assertIsNone(c.get(replace(r,corpus_fingerprint='hash2')))
    def test_cache_encoder_revision(self):
        c=MODULE.Cache();r=CacheRequest('embedding',document_input_hash='t',encoder_revision='commit1')
        c.put(r,[1]);self.assertIsNone(c.get(replace(r,encoder_revision='commit2')))
    def test_embedding_incremental_reuse(self):
        c=MODULE.Cache();r=CacheRequest('embedding',document_input_hash='same',corpus_fingerprint='old')
        c.put(r,[1]);self.assertEqual(c.get(replace(r,corpus_fingerprint='new')),[1])
    def test_cache_defensive_copy(self):
        c=MODULE.Cache();r=CacheRequest('retrieval');v=[{'text':'original'}];c.put(r,v);v[0]['text']='poison'
        a=c.get(r);self.assertEqual(a[0]['text'],'original');a[0]['text']='mutation'
        self.assertEqual(c.get(r)[0]['text'],'original')
    def test_pack_exact_budget(self):
        items=[candidate(1),candidate(2,'b')];budget=len(render_evidence(items[:1]))
        result=MODULE.pack_context('q',items,budget,len)
        validate_pack(result,items,budget,len);self.assertEqual(len(result),1)
    def test_pack_zero(self):self.assertEqual(MODULE.pack_context('q',[candidate(1)],0,len),[])
    def test_pack_dedup(self):
        items=[candidate(1,text='same'),candidate(2,text='same'),candidate(3,'b',text='distinct')]
        result=MODULE.pack_context('q',items,10000,len)
        self.assertEqual(len({x['text'] for x in result}),len(result));self.assertEqual(len(result),2)
    def test_policy_starts_with_retrieval(self):
        def proposal(_):return {'action':'search','query':'cache'}
        self.assertEqual(MODULE.choose_action(state(),proposal)['action'],'search')
    def test_policy_finish_uses_model(self):
        s=state();s.update(actions=[{'action':'search','query':'cache'}],remaining_tools=0,evidence=[candidate(1)])
        calls=[]
        def proposal(g):calls.append(g);return {'action':'finish','answer':'supported','citations':['C00001'],'abstain':False}
        a=MODULE.choose_action(s,proposal);self.assertTrue(calls);self.assertEqual(a['action'],'finish')

if __name__=='__main__':unittest.main(verbosity=2)
