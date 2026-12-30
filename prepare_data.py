"""从两个公开的 CCPD 镜像中只读取本次实验所需的 24 个条目。"""
import concurrent.futures
import hashlib
import io
from pathlib import Path
import struct
import time
import urllib.request
import zipfile
import zlib

ROOT=Path(__file__).resolve().parent
SOURCES=[
 ('okita-souji/ccpd2019train/resolve/main/train.zip',5476210226,'train/'),
 ('htkien95/ccpd2020/resolve/main/CCPD2020.zip',907711344,'CCPD2020/ccpd_green/test/')
]
EXPECTED=(ROOT/'docs'/'sample-hashes.txt').read_text().splitlines()
DATA=ROOT/'datasets'

def grab(url,start,end):
    for attempt in range(3):
        try:
            request=urllib.request.Request(url,headers={'Range':f'bytes={start}-{end}'})
            with urllib.request.urlopen(request,timeout=45) as r:
                if r.status!=206 or not r.headers.get('Content-Range','').startswith(f'bytes {start}-{end}/'):
                    raise ValueError('镜像不支持分段下载，请按 README 手动准备数据')
                data=r.read(end-start+1)
                if len(data)!=end-start+1:
                    raise OSError('分段不完整')
                return data
        except OSError:
            if attempt==2:
                raise
            time.sleep(1+attempt)

def dataset(path,size,prefix):
    url='https://huggingface.co/datasets/'+path
    tail=grab(url,size-4096,size-1)
    # 解析 ZIP 中央目录的位置，大于 4 GiB 的压缩包采用 ZIP64。
    end=tail.rfind(b'PK\x05\x06')
    if end<0:
        raise ValueError('未找到 ZIP 中央目录')
    offset=struct.unpack_from('<I',tail,end+16)[0]
    if offset==4294967295:
        offset=struct.unpack_from('<Q',tail,tail.rfind(b'PK\x06\x06')+48)[0]
    if not 0<size-offset<35000000:
        raise ValueError('压缩包版本异常')
    with zipfile.ZipFile(io.BytesIO(grab(url,offset,size-1))) as z:
        entries=[i for i in z.infolist() if i.filename.startswith(prefix) and i.filename.endswith('.jpg') and '&' in i.filename][:12]
    def save(entry):
        pos=entry.header_offset+offset
        if entry.compress_size>3_000_000 or not 0<=pos<offset:
            raise ValueError('非法条目')
        raw=grab(url,pos,pos+entry.compress_size+1024)
        a,b=struct.unpack_from('<HH',raw,26)
        content=raw[30+a+b:30+a+b+entry.compress_size]
        if entry.compress_type==zipfile.ZIP_DEFLATED:
            content=zlib.decompressobj(-15).decompress(content,4_000_000)
        dest=DATA/Path(entry.filename).name
        if hashlib.sha256(content).hexdigest() not in EXPECTED:
            raise ValueError('样本不符合报告摘要，停止写入')
        if dest.exists() and dest.read_bytes()!=content:
            raise FileExistsError(dest)
        dest.write_bytes(content)
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        list(pool.map(save,entries))

def verified():
    return [hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(DATA.glob('*&*.jpg'))]==EXPECTED

if __name__=='__main__':
    DATA.mkdir(exist_ok=True)
    if not verified():
        for src in SOURCES:
            dataset(*src)
    if not verified():
        raise ValueError('请核对 datasets 中的文件和排序')
    print('已核对 24 张 CCPD 照片。')
