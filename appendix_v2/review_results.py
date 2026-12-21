"""Summarize manually reviewed quality and all-attempt performance. No LLM judge."""
import json,csv,math,statistics,argparse
from pathlib import Path

def summarize(directory):
    p=Path(directory);rows=[json.loads(s) for s in (p/'traces.jsonl').read_text(encoding='utf-8').splitlines()]
    reviews=list(csv.DictReader((p/'quality_review.csv').open(encoding='utf-8',newline='')))
    keyed={(r['question_id'],int(r['repetition'])):r for r in reviews}
    if len(keyed)!=len(reviews) or len(rows)!=len(reviews):raise ValueError('Missing or duplicated review rows')
    scores=[];by_question={}
    for r in rows:
        review=keyed[(r['question_id'],r['repetition'])]
        if r['status']!='finished':score=0.0
        else:
            parts=[]
            for field,maximum in [('correctness_0_5',5),('grounding_0_3',3),('uncertainty_version_0_2',2)]:
                try:value=float(review[field])
                except (ValueError,TypeError):raise ValueError(f"Review {r['question_id']}: fill {field}")
                if not math.isfinite(value) or not 0<=value<=maximum:raise ValueError('Invalid review score')
                parts.append(value)
            score=sum(parts)
        scores.append(score);by_question.setdefault(r['question_id'],[]).append(score)
    elapsed=sorted(r['elapsed_seconds'] for r in rows)
    if not elapsed:raise ValueError('No attempts')
    return dict(attempts=len(rows),finished=sum(r['status']=='finished' for r in rows),
        quality_0_10=statistics.mean(statistics.mean(v) for v in by_question.values()),
        median_attempt_seconds=statistics.median(elapsed),p90_attempt_seconds=elapsed[max(0,math.ceil(.9*len(elapsed))-1)],
        note='Quality requires actual manual review; failed attempts are included as zero. Latency alone does not establish efficiency credit.')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('directory');args=p.parse_args();print(json.dumps(summarize(args.directory),indent=2))
