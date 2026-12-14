from pathlib import Path
import time,os,json,sys
from playwright.sync_api import sync_playwright
url=sys.argv[1].rstrip('/')
p=Path('web-results')
p.mkdir(exist_ok=True)
rows=[]
with sync_playwright() as api:
 b=api.chromium.launch(executable_path=os.environ.get('NV_CHROME'))
 t=b.new_page(viewport={'width':1366,'height':880})
 t.on("pageerror",lambda e:print('JS',str(e)[:100],flush=True))
 t.goto(url,timeout=270000,wait_until="domcontentloaded")
 t.wait_for_selector('#rrf',timeout=15000)
 assert t.locator('#modes button').count()==4
 t.locator('#strip button').nth(2).click()
 t.fill('#question','Món ăn trong ảnh có tên là gì?')
 for mode,flag in [('b2',True),('b3',True),('b1',True),('closed',True),('closed',False),('b1',False),('b2',False),('b3',False),('b2',True)]:
  t.click(f'[data-key={mode}]')
  if (t.get_attribute('#rrf','aria-checked')=='true') != flag:t.click('#rrf')
  start=time.monotonic()
  with t.expect_response('**/ask',timeout=325000) as reply:t.click('#submit')
  data=reply.value.json()
  assert 'error' not in data,data.get('error')
  assert data['mode']==mode and data['rrf']==flag
  assert data['used_evidence']==(mode!='closed')
  n=len(data['sources'])
  assert (0<n<=4) if flag or mode!='closed' else n==0
  t.wait_for_selector('#submit:not(:disabled)')
  assert t.locator('.answer').inner_text()==data['answer']
  row=dict(mode=mode,rrf=flag,sources=n,seconds=round(time.monotonic()-start,2),answer=data['answer'])
  rows.append(row)
  print(row,flush=True)
  (p/'checks.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf8')
  if len(rows)==1:
   t.screenshot(path=str(p/'netviet.png'),full_page=True)
   t.set_viewport_size(dict(width=390,height=844))
   t.screenshot(path=str(p/'mobile.png'),full_page=True)
   t.set_viewport_size(dict(width=1366,height=880))
 t.click('#compare')
 assert t.locator('.comparison button').count()==8
 t.screenshot(path=str(p/'compare.png'))
 t.locator('.comparison button').nth(1).click()
 assert t.get_attribute('[data-key=closed]','aria-pressed')=='true'
 assert t.get_attribute('#rrf','aria-checked')=='true'
 assert rows[0]['answer']==rows[-1]['answer']
 print('PASS')
 b.close()
