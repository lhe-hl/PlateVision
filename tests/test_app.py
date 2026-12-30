from fastapi.testclient import TestClient
import numpy as np
import pytest
import server
from metrics import iou,score,distort
from benchmark import example,DEMO
from vision import run,cv2

def test_boundary_and_duplicates():
    a={'box':[0,0,10,10],'text':'x'}
    b=dict(a,box=[0,0,7,10])
    assert iou(a['box'],b['box'])==.7
    assert score([a],[b])['missed']==1
    assert score([a],[a,a])['extra']==1
    assert score([],[a])['extra']==1
    assert score([a],[dict(a,text='')])['found']==1
    assert score([a],[dict(a,text='')])['correct']==0

def test_replay():
    x=example('empty')
    assert np.array_equal(distort(x,'noise',15),distort(x,'noise',15))

@pytest.mark.parametrize('key',['blue','pair','green','empty'])
def test_demo(key):
    result=run(example(key))
    for route in ['cv','dl']:
        counts=score(DEMO[key],result[route]['plates'])
        assert counts['correct']==len(DEMO[key])
        assert not counts['extra']
    assert len(result['stages'])==7

def test_history(tmp_path,monkeypatch):
    import sqlite3
    with sqlite3.connect(server.DB) as db:
        schema=db.execute("select sql from sqlite_master where name='history'").fetchone()[0]
    monkeypatch.setattr(server,'DB',tmp_path/'check.db')
    with sqlite3.connect(server.DB) as db:
        db.execute(schema)
    with TestClient(server.app) as c:
        assert c.get('/api/health').is_success
        assert c.post('/api/analyze',files={'file':('bad.png',b'bad')}).status_code==422
        raw=cv2.imencode('.png',example('pair'))[1].tobytes()
        files={'file':('测试.png',raw)}
        saved=c.post('/api/analyze',files=files).json()
        path='/api/history/'+str(saved['id'])
        assert c.get(path+'?raw=true').content==raw
        assert c.post('/api/analyze?save=false&sat=200',files=files).is_success
        assert len(c.get('/api/history').json())==1
        assert c.get(path).json()==saved
        c.delete(path)
        assert c.get(path).status_code==404
        assert c.get('/api/history').json()==[]
