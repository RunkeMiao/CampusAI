import json
import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch
from core import auto_evaluation as a, evaluator as e

TEXT = '学生办理校园事务应当按照学校公布的相关规定提交真实材料。此处只是单元测试模拟资料，并非真实校园规定。'
DOC = {'id':'d1','sections':[{'text':TEXT}]}
CHUNK = {'document_id':'d1','filename':'测试.txt','text':TEXT}
QUOTE = '学生办理校园事务应当按照学校公布的相关规定提交真实材料。'

def response(data):
    return {'answer':json.dumps(data,ensure_ascii=False),'finish_reason':'stop','total_tokens':10}

class AutoTests(unittest.TestCase):
    def test_grounded_generation(self):
        qs, stats = a.generate_questions([DOC],lambda m:response({'items':[{'source_id':'C1','question':'学生办理校园事务应提交什么？','quote':QUOTE}]}),[CHUNK],target=1)
        self.assertEqual(stats['generated_answerable'],1)
        self.assertEqual(len(qs),5)
        self.assertFalse(qs[0]['confirmed'])
        self.assertEqual(qs[0]['gold'],QUOTE)
        self.assertTrue(all(e.validate_question(q,[DOC]) is None for q in qs))
        self.assertIsNotNone(e.validate_question(qs[0],[]))
    def test_fake_quote_not_accepted(self):
        qs, stats = a.generate_questions([DOC],lambda m:response({'items':[{'source_id':'C1','question':'学生需要什么材料？','quote':'这是一段不存在于原文里的引用证据。'}]}),[CHUNK],target=1)
        self.assertEqual(stats['generated_answerable'],0)
        self.assertEqual(len(qs),4)
    def test_model_judging(self):
        q={'question':'测试问题','answerable':'yes','gold':QUOTE}
        r={'status':'answered','answer':'测试','details':{'claims':[]}}
        decision=a.judge_record(q,r,lambda m:response({'review':'correct','citation_review':'supported','reason':'模拟评分'}))
        self.assertEqual(decision['review_origin'],'model_judge')
        self.assertEqual(decision['citation_review'],'supported')
        with self.assertRaises(ValueError):
            a.judge_record(q,r,lambda m:response({'review':'invented'}))
    def test_failed_judgment_is_pending(self):
        q={'id':'Q1','question':'测试问题','answerable':'yes','gold':QUOTE}
        r={'status':'output','answer':'测试','review':None,'citation_review':None}
        run={'id':'test','questions':[q],'records':{'Q1':{'normal':r}}}
        with TemporaryDirectory() as tmp, patch.object(e,'STORE',Path(tmp)):
            self.assertEqual(a.judge_pending(run,lambda m:response({'review':'bad'})),1)
            self.assertIsNone(r['review'])
            self.assertEqual(r['judge_error'],'ValueError')
            self.assertTrue(e.list_runs())
if __name__=='__main__': unittest.main()
