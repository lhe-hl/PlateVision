"""仅提取两个已固定摘要的模型。可传入本地原始 zip 文件。"""
import io,sys,urllib.request,zipfile
from models_onnx import DIGEST,ROOT,sha256

def prepare():
    folder=ROOT/'models'
    folder.mkdir(exist_ok=True)
    if all((folder/f).exists() and sha256((folder/f).read_bytes()).hexdigest()==v for f,v in DIGEST.items()):
        return
    if len(sys.argv)>1:
        source=sys.argv[1]
    else:
        url='http://hyperlpr.tunm.top/raw/20230229.zip'
        with urllib.request.urlopen(url,timeout=60) as response:
            source=io.BytesIO(response.read(20_000_000))
    with zipfile.ZipFile(source) as z:
        for name,expected in DIGEST.items():
            info=z.getinfo('20230229/onnx/'+name)
            if info.file_size>16000000:
                raise ValueError(name)
            data=z.read(info)
            if sha256(data).hexdigest()!=expected:
                raise ValueError('模型版本不匹配 '+name)
            (folder/name).write_bytes(data)
if __name__=='__main__':
    prepare()
