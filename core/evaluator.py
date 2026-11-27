"""Stage 07: paired system evaluation. No model calls at import time."""
import csv
import hashlib
import io
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parent.parent
STORE = ROOT / 'data' / 'evaluation'
TEMPLATE = ROOT / 'tests' / 'questions_template.json'
BASELINE_PROMPT = '''你是知校AI校园智能助手。请使用中文回答问题，表达清晰、准确、简洁。
当前系统尚未接入校园知识库。对于具体学校的政策、通知、办事规定等信息，如果没有可靠依据，请明确说明无法确认，不要编造学校的具体规定。'''
SYSTEMS = ('normal', 'rag')


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.' + uuid4().hex + '.tmp')
    try:
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def load_questions():
    path = STORE / 'questions.json'
    return read_json(path if path.exists() else TEMPLATE)


def save_questions(questions):
    save_json(STORE / 'questions.json', questions)


def compact(text):
    return ''.join(text.split())


def validate_question(q, documents):
    if not q.get('confirmed'):
        if q.get('origin') not in ('auto_evidence', 'auto_scope'):
            return '尚未人工确认或自动生成'
        if q.get('corpus_sha256') != fingerprint(documents):
            return '自动题库对应的知识库已变化，请重新生成'
        if (q['origin'] == 'auto_evidence') != (q.get('answerable') == 'yes'):
            return '自动题目类别无效'
    if not q.get('question', '').strip() or not q.get('gold', '').strip():
        return '缺少问题或人工核验依据'
    if q.get('answerable') == 'no':
        return None
    if q.get('answerable') != 'yes':
        return '未确定知识库是否可回答'
    quote = compact(q.get('quote', ''))
    if len(quote) < 8:
        return '标准证据至少8个非空白字符'
    if not any(d['id'] == q.get('document_id') and any(quote in compact(s['text']) for s in d['sections']) for d in documents):
        return '标准证据未在选定文档中找到，请核对原文'
    return None


def fingerprint(documents):
    payload = json.dumps(sorted(documents, key=lambda d: d['id']), ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(payload.encode('utf-8')).hexdigest()


def environment(documents):
    from core.llm import MODEL_NAME
    from core.chunker import CHUNK_SIZE, CHUNK_OVERLAP
    paths = ['llm.py', 'document.py', 'chunker.py', 'retriever.py', 'rag.py', 'evaluator.py', 'auto_evaluation.py']
    hashes = {p: hashlib.sha256((ROOT / 'core' / p).read_bytes()).hexdigest() for p in paths}
    return {'model': MODEL_NAME, 'corpus_sha256': fingerprint(documents),
            'document_count': len(documents), 'documents': [{k: d.get(k) for k in ('id','filename','source_url','published_date')} for d in sorted(documents, key=lambda d: d['id'])], 'chunk_size': CHUNK_SIZE,
            'overlap': CHUNK_OVERLAP, 'top_k': 5, 'min_score': .05,
            'code_sha256': hashes, 'baseline_prompt': BASELINE_PROMPT}


def new_run(questions, documents):
    if not questions:
        raise ValueError('没有选定题目')
    for q in questions:
        error = validate_question(q, documents)
        if error:
            raise ValueError(f"{q['id']}: {error}")
    run = {'id': datetime.now().strftime('%Y%m%d_%H%M%S') + '_' + uuid4().hex[:8],
           'created_at': datetime.now(timezone.utc).isoformat(), 'environment': environment(documents),
           'questions': json.loads(json.dumps(questions, ensure_ascii=False)), 'records': {}}
    save_run(run)
    return run


def save_run(run):
    save_json(STORE / 'runs' / (run['id'] + '.json'), run)


def list_runs():
    return sorted((STORE / 'runs').glob('*.json'), reverse=True)


def retrieval_hit(q, sources):
    if q['answerable'] != 'yes':
        return None
    quote = compact(q['quote'])
    return any(s['document_id'] == q['document_id'] and quote in compact(s['text']) for s in sources)


def evaluate_one(q, system, chat_fn, rag_fn):
    if system not in SYSTEMS:
        raise ValueError('Unknown system')
    started = time.perf_counter()
    record = {'status': 'error', 'answer': '', 'tokens': None, 'llm_called': None,
              'retrieval_hit': None, 'details': {}, 'review': None, 'citation_review': None}
    try:
        if system == 'normal':
            response = chat_fn([{'role': 'system', 'content': BASELINE_PROMPT}, {'role': 'user', 'content': q['question']}])
            record.update(status='output', answer=response['answer'], tokens=response.get('total_tokens'), llm_called=True)
            if response.get('finish_reason') == 'length':
                record.update(status='invalid', review='invalid')
        else:
            r = rag_fn(q['question'], top_k=5, min_score=.05)
            status = r['status']
            answer = '\n\n'.join(c['text'] + ' ' + ' '.join('[' + x['source_id'] + ']' for x in c['citations']) for c in r['claims']) if status == 'answered' else r['message']
            record.update(status=status, answer=answer, tokens=r['total_tokens'], llm_called=r['llm_called'], details=r,
                          retrieval_hit=retrieval_hit(q, r['sources']))
            if status == 'insufficient':
                record['review'] = 'refused'
            elif status == 'invalid':
                record['review'] = 'invalid'
    except Exception as e:
        record.update(status='error', review='error', error_type=type(e).__name__)
    if record['review'] is not None:
        record['review_origin'] = 'program'
    record['seconds'] = time.perf_counter() - started
    return record


def run_pending(run, documents, progress=lambda completed, total: None):
    from core.llm import chat
    from core.rag import ask_rag
    if environment(documents) != run['environment']:
        raise ValueError('知识库、模型或代码已变化，不能续跑旧实验。请新建实验。')
    total = len(run['questions']) * 2
    completed = sum(len(v) for v in run['records'].values())
    progress(completed, total)
    for q in run['questions']:
        pair = run['records'].setdefault(q['id'], {})
        for system in SYSTEMS:
            if system in pair:
                continue
            pair[system] = evaluate_one(q, system, chat, ask_rag)
            save_run(run)
            completed += 1
            progress(completed, total)
    return run


def ratio(n, d):
    return {'numerator': n, 'denominator': d, 'value': n / d if d else None}


def mean(values):
    return {'count': len(values), 'value': sum(values) / len(values) if values else None}


def summarize(run):
    summary = {}
    for system in SYSTEMS:
        pairs = [(q, run['records'].get(q['id'], {}).get(system)) for q in run['questions']]
        attempted = [(q, r) for q, r in pairs if r is not None]
        reviewed = [(q, r) for q, r in attempted if r['review'] is not None]
        yes = [r for q, r in reviewed if q['answerable'] == 'yes']
        no = [r for q, r in reviewed if q['answerable'] == 'no']
        valid = [r for _, r in attempted if r['status'] not in ('error', 'invalid')]
        token_values = [r['tokens'] if r['llm_called'] else 0 for r in valid if r['llm_called'] is False or (r['llm_called'] is True and r['tokens'] is not None)]
        item = {'planned': len(pairs), 'attempted': len(attempted), 'reviewed': len(reviewed),
                'errors': sum(r['status'] == 'error' for _, r in attempted),
                'invalid': sum(r['status'] == 'invalid' for _, r in attempted),
                'correct': ratio(sum(r['review'] == 'correct' for r in yes), len(yes)),
                'refusal': ratio(sum(r['review'] == 'refused' for r in no), len(no)),
                'seconds': mean([r['seconds'] for r in valid]), 'tokens': mean(token_values)}
        if system == 'rag':
            hits = [r['retrieval_hit'] for q, r in attempted if q['answerable'] == 'yes' and r['retrieval_hit'] is not None]
            citations = [r['citation_review'] for _, r in attempted if r['status'] == 'answered']
            judged = [c for c in citations if c is not None]
            item.update(hit=ratio(sum(hits), len(hits)), citation=ratio(sum(c == 'supported' for c in judged), len(judged)),
                        citation_pending=len(citations)-len(judged))
        summary[system] = item
    return summary


def csv_bytes(run):
    output = io.StringIO(newline='')
    fields = ['id','category','question','answerable','system','status','answer','review','citation_review','retrieval_hit','seconds','tokens','llm_called','gold','document_id','quote','error_type','origin','confirmed','review_origin','judge_reason','judge_tokens','judge_model','judge_error']
    writer = csv.DictWriter(output, fieldnames=fields)
    writer.writeheader()
    def safe(value):
        # Prevent spreadsheet formula injection from model or document text.
        if isinstance(value, str) and value.lstrip().startswith(('=', '+', '-', '@')):
            return "'" + value
        return value
    for q in run['questions']:
        for system, record in run['records'].get(q['id'], {}).items():
            row = {**q, **record, 'system': system}
            writer.writerow({k: safe(row.get(k)) for k in fields})
    return output.getvalue().encode('utf-8-sig')
