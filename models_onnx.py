"""HyperLPR3 权重的独立 ONNX 适配层。字表顺序来自上游 common/tokenize.py。"""
from functools import lru_cache
from pathlib import Path
from hashlib import sha256
import numpy as np
import cv2
import onnxruntime as ort

ROOT=Path(__file__).resolve().parent
DET='y5fu_640x_sim.onnx'
REC='rpv3_mdict_160_r3.onnx'
DIGEST={DET:'0306de937471b87f56eb3f5620815e7e7058f8ab7428e0734fc64627cc4d716c',
        REC:'8fb08b5db2adeccf43b05006bbbf409e4659d08d72e46a62631c00ff751eaeb3'}
CHARS="_'0123456789ABCDEFGHJKLMNOPQRSTUVWXYZ云京冀吉学宁川挂新晋桂民沪津浙渝港湘琼甘皖粤航苏蒙藏警豫贵赣辽鄂闽陕青鲁黑领使澳"

@lru_cache(maxsize=2)
def session(name):
    data=(ROOT/'models'/name).read_bytes()
    if sha256(data).hexdigest()!=DIGEST[name]:
        raise ValueError('模型校验失败，请重新下载 '+name)
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=2
    opts.log_severity_level=3
    return ort.InferenceSession(data,opts,providers=['CPUExecutionProvider'])

def infer(name,x):
    net=session(name)
    batch=np.ascontiguousarray(x.transpose(2,0,1)[None],dtype=np.float32)
    return net.run(None,{net.get_inputs()[0].name:batch})[0][0]

def detect(img):
    # 保持宽高比缩放，记录补黑边的偏移，最后逆变换回原图。
    h,w=img.shape[:2]
    scale=640/max(h,w)
    a,b=max(1,round(w*scale)),max(1,round(h*scale))
    x,y=(640-a)//2,(640-b)//2
    canvas=np.zeros((640,640,3),np.uint8)
    canvas[y:y+b,x:x+a]=cv2.resize(img,(a,b))
    pred=infer(DET,canvas[:,:,::-1].astype(np.float32)/255)
    pred=pred[pred[:,4]>.45]
    if not len(pred):
        return []
    boxes=pred[:,:4].copy()
    boxes[:,:2]-=boxes[:,2:]/2
    # 同一车牌可能命中多个预测框，按置信度进行非极大值抑制。
    keep=cv2.dnn.NMSBoxes(boxes.tolist(),pred[:,4].tolist(),.45,.5)
    return [(pred[i,5:13].reshape(4,2)-np.float32([x,y]))/scale for i in np.ravel(keep)]

def read_plate(crop):
    # CTC 贪心解码，连续重复标签折叠，空白标签切断重复。
    probs=infer(REC,(crop.astype(np.float32)-127.5)/127.5)
    ids=probs.argmax(1)
    keep=(ids!=0)&(ids!=np.r_[-1,ids[:-1]])
    if not keep.any():
        return '',0
    text=''.join(CHARS[i] for i in ids[keep])
    return text,round(float(probs.max(1)[keep].mean()),4)

