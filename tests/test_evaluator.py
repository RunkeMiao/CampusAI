import unittest
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory
from core import evaluator as e

Q = {'id':'Q01','category':'模拟','question':'如何申请？','answerable':'yes','gold':'模拟答案','document_id':'d1','quote':'这是用于测试的模拟原文','confirmed':True}
DOC = {'id':'d1','sections':[{'text':'这是用于测试的模拟原文。'}]}
SOURCE = {'document_id':'d1','text':DOC['sections'][0]['text']}

class EvaluatorTests(unittest.TestCase):
    def test_gold_validation(self):
        self.assertIsNone(e.validate_question(Q, [DOC]))
        self.assertIsNotNone(e.validate_question({**Q,'confirmed':False}, [DOC]))
        self.assertIsNotNone(e.validate_question({**Q,'quote':'这段文字不存在于测试资料'}, [DOC]))
        self.assertTrue(e.retrieval_hit(Q,[SOURCE]))
        self.assertFalse(e.retrieval_hit(Q,[]))

    def test_baseline_no_gold_leak(self):
        def chat(messages):
            self.assertEqual(messages[-1]['content'], Q['question'])
            self.assertNotIn(Q['gold'], str(messages))
            return {'answer':'测试回答','total_tokens':20,'finish_reason':'stop'}
        r = e.evaluate_one(Q,'normal',chat,None)
        self.assertEqual(r['status'],'output')
        self.assertIsNone(r['review'])
        self.assertEqual(r['tokens'],20)

    def test_refusal_zero_token_and_hit(self):
        r=e.evaluate_one(Q,'rag',None,lambda *a, **k: {'status':'insufficient','message':'没有证据','claims':[],'sources':[],'total_tokens':None,'llm_called':False})
        self.assertEqual(r['review'],'refused')
        self.assertFalse(r['retrieval_hit'])
        run={'questions':[Q],'records':{'Q01':{'rag':r}}}
        s=e.summarize(run)['rag']
        self.assertEqual(s['tokens']['value'],0)
        self.assertEqual(s['correct']['value'],0)
        self.assertEqual(s['hit']['value'],0)
        self.assertIsNone(s['refusal']['value'])

    def test_error_separate(self):
        def fail(*a,**k): raise RuntimeError('do not save secrets')
        r=e.evaluate_one(Q,'normal',fail,None)
        self.assertEqual(r['review'],'error')
        self.assertNotIn('do not save secrets',str(r))
        s=e.summarize({'questions':[Q],'records':{'Q01':{'normal':r}}})['normal']
        self.assertEqual(s['correct']['value'],0)
        self.assertIsNone(s['seconds']['value'])

    def test_summary_and_csv(self):
        a=e.evaluate_one(Q,'normal',lambda m:{'answer':'=1+2','total_tokens':10},None)
        self.assertIsNone(e.summarize({'questions':[Q],'records':{'Q01':{'normal':a}}})['normal']['correct']['value'])
        a['review']='correct'
        b={**a,'status':'answered','retrieval_hit':True,'citation_review':'unsupported'}
        run={'questions':[Q],'records':{'Q01':{'normal':a,'rag':b}}}
        s=e.summarize(run)
        self.assertEqual(s['normal']['correct']['value'],1)
        self.assertEqual(s['rag']['citation']['value'],0)
        self.assertIn("'=1+2",e.csv_bytes(run).decode('utf-8-sig'))

    def test_checkpoint(self):
        with TemporaryDirectory() as tmp, patch.object(e,'STORE',Path(tmp)):
            run={'id':'test','questions':[Q],'records':{}}
            e.save_run(run)
            self.assertEqual(e.read_json(e.list_runs()[0]),run)

if __name__ == '__main__': unittest.main()
