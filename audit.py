from benchmark import *
from metrics import iou
from prepare_data import verified

if not verified():
    raise SystemExit('数据集与固定样本不符，请先运行 prepare_data.py 核对样本。')
(ROOT/'data').mkdir(exist_ok=True)
out=[]
for name,img,gt in cases():
 if not name.startswith('test'):continue
 for k,v in run(img,visual=False).items():
  ps=v['plates']
  out.append(dict(name=name,k=k,iou=max([iou(gt[0]['box'],p['box']) for p in ps] or [0]),text=any(p['text']==gt[0]['text'] for p in ps),count=len(ps),w=gt[0]['box'][2]-gt[0]['box'][0]))
(ROOT/'data'/'audit.json').write_text(json.dumps(out))
for k in ('cv','dl'):
 a=[r for r in out if r['k']==k]
 print(k,sum(r['text'] for r in a),[sum(r['iou']>t for r in a) for t in (.5,.6,.7,.8)],min(r['w'] for r in a),max(r['w'] for r in a))
 print([(r['name'],round(r['iou'],3),r['text']) for r in a[:6]])
