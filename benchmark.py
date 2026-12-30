"""同图、同扰动、同读号器的成对试验。"""
import json,csv
from models_onnx import ROOT
from metrics import LEVELS,score,distort
from vision import run,cv2,np
from functools import lru_cache

@lru_cache(maxsize=4)
def example(key):
    if key=='green':
        return example('pair')[:,836:].copy()
    if key=='empty':
        # 无牌负例只取停车场上部，不含真实车辆号码。
        return example('pair')[:325].copy()
    return cv2.imdecode(np.fromfile(ROOT/'samples'/(key+'.png'),np.uint8),1)

def label(box,text):
    return dict(box=box,text=text)

DEMO={'blue':[label([651,563,1011,673],'浙A58276')],
      'pair':[label([342,551,556,621],'苏B36852'),label([1156,565,1382,630],'粤BD12345')],
      'green':[label([320,565,546,630],'粤BD12345')],'empty':[]}

def ccpd(path):
    parts=path.stem.split('-')
    coords=list(map(int,parts[2].replace('_','&').split('&')))
    codes=list(map(int,parts[4].split('_')))
    provinces='皖沪津渝冀晋蒙辽吉黑苏浙京闽赣鲁豫鄂湘粤桂琼川贵云藏陕甘青宁新'
    letters='ABCDEFGHJKLMNPQRSTUVWXYZ'
    number=provinces[codes[0]]+letters[codes[1]]+''.join((letters+'0123456789')[j] for j in codes[2:])
    return cv2.imdecode(np.fromfile(path,np.uint8),1),[label(coords,number)]

def cases():
    for key in DEMO:
        yield key,example(key),DEMO[key]
    for i,p in enumerate(sorted((ROOT/'datasets').glob('*&*.jpg'))):
        img,truth=ccpd(p)
        yield 'test'+str(i),img,truth
    # 开发样本的标注由人工查看照片给出，不参与独立测试。
    dev=[([294,502,476,580],'皖A195K9'),([207,501,398,596],'皖AUJ299'),
         ([310,447,494,540],'皖AT022C'),([234,487,420,583],'皖AMK620'),
         ([206,493,394,582],'皖A256R2'),([1750,745,1870,857],'苏ED51712')]
    for i,(box,text) in enumerate(dev):
        p=ROOT/'.cache'/('c%d.jpg'%i if i<5 else 'test_img.jpg')
        if p.exists():
            yield 'dev'+str(i),cv2.imdecode(np.fromfile(p,np.uint8),1),[label(box,text)]

def benchmark(modes,full=False):
    rows=[]
    run(example('blue'),visual=False)
    items=cases() if full else ((k,example(k),DEMO[k]) for k in ('blue','pair','empty'))
    for name,img,truth in items:
        if name=='green':
            continue  # 不把同一照片的裁剪图重复计入
        for mode in modes:
            for level in LEVELS[mode]:
                changed=distort(img,mode,level)
                for route,result in run(changed,visual=False).items():
                    pred=result['plates']
                    rows.append(dict(sample=name,group=('绿牌' if len(truth[0]['text'])==8 else '蓝牌') if len(truth)==1 else ('多车' if truth else '无牌'),
                                     mode=mode,level=level,route=route,**score(truth,pred),
                                     locate=result['locate'],ms=result['ms'],
                                     numbers=' / '.join(p['text'] or '未读出' for p in pred)))
    return rows

if __name__=='__main__':
    rows=benchmark(LEVELS,True)
    path=ROOT/'data'
    path.mkdir(exist_ok=True)
    (path/'results.json').write_text(json.dumps(rows,ensure_ascii=False),'utf8')
    with (path/'results.csv').open('w',encoding='utf-8-sig',newline='') as out:
        writer=csv.DictWriter(out,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows),'rows')
