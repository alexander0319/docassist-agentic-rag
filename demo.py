"""Run in the project directory. Demonstrates retrieval only, without an LLM."""
import json,sys,tempfile
from pathlib import Path
from docassist.retrieval import Corpus,Retriever
from docassist.contracts import RunConfig
from student_solution import Cache
original=Path("data/corpus_v1.json")
data=json.loads(original.read_text(encoding="utf8"))
policy=next(d for d in data["documents"] if d["id"]=="labdesk:policy")
old,new=sys.argv[1:] if len(sys.argv)>1 else ("artifacts/report.json","artifacts/demo.json")
assert old and old in policy["text"] and old!=new
policy["text"]=policy["text"].replace(old,new)
cache=Cache()
with tempfile.TemporaryDirectory() as tmp:
    edited=Path(tmp)/"edit.json"
    edited.write_text(json.dumps(data),encoding="utf8")
    for path in (original,original,edited):
        ret=Retriever(Corpus(path),RunConfig(retrieval="bm25"),cache)
        hits=ret.search("LabDesk current retrieval action limit report artifacts path")
        text=" ".join(x["text"] for x in hits if x["doc_id"]=="labdesk:policy")
        print(path.name,cache.hits,cache.misses,text)
        assert (new if path==edited else old) in text
        ret.close()
