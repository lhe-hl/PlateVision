"""单机应用。所有记录与图片只保存在本地 SQLite 中。"""
import io,json,sqlite3,zlib
from contextlib import closing
from functools import lru_cache
from typing import Literal
from fastapi import FastAPI,HTTPException,UploadFile,Query
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse,Response
from PIL import Image,ImageOps
from starlette.middleware.trustedhost import TrustedHostMiddleware
from models_onnx import ROOT,session,DET,REC
from vision import run,cv2,np,jpeg
from benchmark import benchmark,example
from metrics import LEVELS

app=FastAPI(title='PlateVision')
app.add_middleware(TrustedHostMiddleware,allowed_hosts=['127.0.0.1','localhost','testserver'])
DB=ROOT/'data'/'records.db'
DB.parent.mkdir(exist_ok=True)
with closing(sqlite3.connect(DB)) as db:
    db.execute("""CREATE TABLE IF NOT EXISTS history (
      id INTEGER PRIMARY KEY, created TEXT DEFAULT (datetime('now','localtime')),
      name TEXT, summary TEXT, raw BLOB, detail BLOB)""")

@app.get('/api/health')
def health():
    session(DET)
    session(REC)
    return {'ready':True}

def decode(raw):
    try:
        with Image.open(io.BytesIO(raw)) as pic:
            if pic.format not in ('JPEG','PNG','WEBP') or pic.width*pic.height>16000000 or min(pic.size)<16:
                raise ValueError()
            return cv2.cvtColor(np.asarray(ImageOps.exif_transpose(pic).convert('RGB')),cv2.COLOR_RGB2BGR)
    except (ValueError,OSError,Image.DecompressionBombError):
        raise HTTPException(422,'请使用有效的 JPG、PNG 或 WebP，最多 1600 万像素。')

def build(img,name,params):
    return dict(name=name,width=img.shape[1],height=img.shape[0],params=params,
                preview=jpeg(img,1600),**run(img,params))

@app.get('/api/demo/{key}')
@lru_cache(maxsize=4)
def demo(key:Literal['blue','pair','green','empty']):
    return build(example(key),key+'.png',{})

@app.post('/api/analyze')
def analyze(file:UploadFile,save:bool=True,sat:int=Query(65,ge=10,le=240),
            edge:int=Query(65,ge=5,le=255),kernel:int=Query(17,ge=3,le=51)):
    raw=file.file.read(12*1024**2+1)
    if len(raw)>12*1024**2:
        raise HTTPException(413,'单张图片不能超过 12 MB')
    obj=build(decode(raw),(file.filename or 'image')[:150],dict(sat=sat,edge=edge,kernel=kernel))
    if save:
        summary={k:obj[k] for k in ('cv','dl')}
        with closing(sqlite3.connect(DB)) as db,db:
            cur=db.execute('INSERT INTO history(name,summary,raw,detail) VALUES(?,?,?,?)',
                (obj['name'],json.dumps(summary),raw,zlib.compress(json.dumps(obj).encode(),1)))
            obj['id']=cur.lastrowid
    return obj

@app.get('/api/history')
def history():
    with closing(sqlite3.connect(DB)) as db:
        return [dict(id=i,created=t,name=n,**json.loads(s)) for i,t,n,s in
                db.execute('SELECT id,created,name,summary FROM history ORDER BY id DESC')]

@app.get('/api/history/{i}')
def detail(i:int,raw:bool=False):
    with closing(sqlite3.connect(DB)) as db:
        row=db.execute('SELECT raw,detail FROM history WHERE id=?',(i,)).fetchone()
    if not row:
        raise HTTPException(404,'记录已删除')
    return Response(row[0],media_type='application/octet-stream') if raw else dict(id=i,**json.loads(zlib.decompress(row[1])))

@app.delete('/api/history/{i}')
def remove(i:int):
    with closing(sqlite3.connect(DB)) as db,db:
        db.execute('DELETE FROM history WHERE id=?',(i,))
    return {'deleted':i}

@app.get('/api/sample/{key}')
def sample(key:Literal['blue','pair','green','empty']):
    return Response(cv2.imencode('.png',example(key))[1].tobytes(),media_type='image/png')

@app.post('/api/experiment/{mode}')
def experiment(mode:Literal['brightness','noise','blur','all']):
    return benchmark(list(LEVELS) if mode=='all' else ['original',mode])

@app.get('/api/report')
def report():
    return FileResponse(ROOT/'docs'/'report.pdf')

app.mount('/',StaticFiles(directory=ROOT/'dist',html=True,check_dir=False),name='web')
