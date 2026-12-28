"""Проверка наличия модельных ID и тарифа у выбранного провайдера до платного прогона."""
import json
import urllib.request
import urllib.error
from pathlib import Path
from context_search import ROOT
from benchmark import read_json

def main():
    cfg=read_json(ROOT/"config/models.json"); failed=False
    for m in cfg["models"]:
        url=f"https://openrouter.ai/api/v1/models/{m['id']}/endpoints"
        try:
            with urllib.request.urlopen(url,timeout=20) as r:
                data=json.load(r).get("data",{})
            endpoints=data.get("endpoints",[])
            found=[x for x in endpoints if m["provider_slug"] in str(x.get("tag","")).casefold() or m["provider"].casefold() in str(x.get("provider_name","")).casefold()]
            if not found:
                failed=True
                print(m["id"],"— выбранный провайдер не подтверждён; проверьте список:",[(x.get("provider_name"),x.get("tag")) for x in endpoints])
            else:
                print(m["id"],"— доступные endpoints выбранного провайдера:")
                for e in found:
                    prices=e.get("pricing") or {}
                    rub_prices={}
                    for field in ("prompt","completion","input_cache_read","input_cache_write"):
                        try: rub_prices[field]=round(float(prices[field])*cfg["rub_per_credit"]*1_000_000,8)
                        except (KeyError,TypeError,ValueError): pass
                    print(" ",e.get("provider_name"),e.get("tag"),"₽ / млн токенов:",rub_prices)
                print("  Тарифы в config/models.json следует сверить; API usage.cost — приоритет.")
        except (urllib.error.URLError,ValueError,OSError) as exc:
            print(m["id"],"— проверка не удалась:",type(exc).__name__,str(exc)[:120])
            failed=True
    raise SystemExit(1 if failed else 0)

if __name__=="__main__":
    main()
