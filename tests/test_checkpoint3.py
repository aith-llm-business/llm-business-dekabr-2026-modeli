"""Тесты оркестрации и расчётов без сетевого вызова."""
import json
import unittest
from unittest.mock import patch
from tempfile import TemporaryDirectory
from pathlib import Path
from context_search import ROOT, load_materials
from pipeline import prepare, judge, smoke_result, parse_result, shape_check
from benchmark import usage_fields, tariff_cost, total_complete, call_api, run_case
from summarize import quantile, summarize
from economics import local_cost, compare, scenario_data, scenario_aggregates

class CheckpointTests(unittest.TestCase):
    def setUp(self):
        self.settings=json.loads((ROOT/"config/models.json").read_text())
        self.models=self.settings["models"]
        self.e=json.loads((ROOT/"config/economics.json").read_text())
        self.cases=json.loads((ROOT/"tests/cases.json").read_text())
    def test_preserved_cases_and_smoke(self):
        solved=[]
        for c in self.cases:
            ctx,msg=prepare(c["request"],load_materials())
            solved.append((c["id"],judge(c,ctx,smoke_result(ctx))[0]))
            self.assertNotIn("expected_ids",str(msg))
        self.assertEqual(len(solved),16)
        self.assertEqual([i for i,x in solved if not x],["T06","T08"])
    def test_reject_unapproved_reference(self):
        ctx,_=prepare(self.cases[0]["request"],load_materials())
        r=smoke_result(ctx)
        r["slides"][0]["bullets"][0]["source_ids"]=["BOT-DRAFT"]
        self.assertFalse(shape_check(r,ctx)[0])
    def test_cache_no_double_count(self):
        fields=usage_fields({"prompt_tokens":1000,"completion_tokens":200,
            "prompt_tokens_details":{"cached_tokens":300,"cache_write_tokens":100},"cost":0.0002}, self.settings["rub_per_credit"])
        m=self.models[1]
        self.assertAlmostEqual(tariff_cost(fields,m),(600*.1+300*.01+100*.08333+200*.4)/1_000_000*self.settings["rub_per_credit"])
        self.assertEqual(fields["total_tokens"],1200)
        self.assertAlmostEqual(fields["billed_api_rub"],.0002*self.settings["rub_per_credit"])
    def test_missing_is_not_zero(self):
        f=usage_fields({},self.settings["rub_per_credit"])
        self.assertIsNone(f["total_tokens"])
        self.assertIsNone(f["billed_api_rub"])
        self.assertIsNone(total_complete([.01,None]))
    def test_quantile_total(self):
        self.assertAlmostEqual(quantile([1,2,10],.95),9.2)
        self.assertIsNone(quantile([None],.95))
        self.assertEqual(quantile([2,None],.5),2)
    def test_scenario(self):
        rows=scenario_data(self.models,self.e)
        a,q=scenario_aggregates(rows,self.models,self.e)
        self.assertEqual(len(rows),48)
        self.assertEqual(len(q),12)
        self.assertTrue(all(x["solved"]==14 for x in a))
        local=local_cost(a[2],self.e)
        months,comp=compare(a,local,self.e)
        self.assertGreater(local["capacity_solved_month"],300)
        self.assertEqual(len(months),4)
        self.assertTrue(all(x["conclusion"]=="no_server_savings_within_capacity" for x in comp))
    def test_http_client_and_retry_accounting_mock_only(self):
        model=self.models[0]
        case=self.cases[0]
        ctx,messages=prepare(case["request"],load_materials())
        def response(content,usage):
            return {"provider":"OpenAI","model":model["id"],"id":"mock-id",
                    "choices":[{"message":{"content":content},"finish_reason":"stop"}],"usage":usage}
        class FakeResponse:
            status=200
            def __init__(self,data): self.data=data
            def __enter__(self): return self
            def __exit__(self,*args): pass
            def read(self): return json.dumps(self.data).encode("utf-8")
        bad=response("non JSON",{"prompt_tokens":100,"completion_tokens":20,"cost":0.001})
        good=response(json.dumps(smoke_result(ctx),ensure_ascii=False),{"prompt_tokens":110,"completion_tokens":35,"cost":0.002})
        with TemporaryDirectory() as tmp, patch("urllib.request.urlopen",side_effect=[FakeResponse(bad),FakeResponse(good)]) as client, patch("time.sleep"):
            result=run_case(case,model,self.settings,load_materials(),"api","dummy-key","mock-run",1,Path(tmp)/"calls.jsonl")
            self.assertEqual(result["calls"],2)
            self.assertEqual(result["input_tokens"],210)
            self.assertEqual(result["output_tokens"],55)
            self.assertAlmostEqual(result["api_cost_rub"],.003*self.settings["rub_per_credit"])
            self.assertTrue(result["solved"])
            self.assertEqual(result["failed_calls"],1)
            self.assertEqual(len((Path(tmp)/"calls.jsonl").read_text().splitlines()),2)
            payload=json.loads(client.call_args.args[0].data)
            self.assertEqual(payload["model"],model["id"])
            self.assertFalse(payload["provider"]["allow_fallbacks"])
    def test_parse(self):
        self.assertEqual(parse_result('{"status":"draft"}')["status"],"draft")

if __name__=="__main__":
    unittest.main()
