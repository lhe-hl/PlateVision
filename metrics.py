"""评测只看位置配对，禁止根据号码挑选预测框。"""
import cv2
import numpy as np

def iou(a,b):
    x,y,r,t=a
    u,v,s,w=b
    inter=max(0,min(r,s)-max(x,u))*max(0,min(t,w)-max(y,v))
    return inter/max(1,(r-x)*(t-y)+(s-u)*(w-v)-inter)

def score(truth,pred):
    candidates=sorted(((iou(a['box'],b['box']),i,j)
                       for i,a in enumerate(truth) for j,b in enumerate(pred)),reverse=True)
    matched=set()
    used=set()
    correct=0
    for overlap,i,j in candidates:
        if overlap<=.7 or i in matched or j in used:
            continue
        matched.add(i)
        used.add(j)
        correct+=int(truth[i]['text']==pred[j]['text'])
    return dict(total=len(truth),found=len(matched),extra=len(pred)-len(used),
                missed=len(truth)-len(matched),correct=correct)

def distort(img,kind,value,seed=42):
    # 不改变图像坐标，沿用原始框标注。噪声只抽样一次，再调整幅度。
    if kind=='brightness':
        arr=img.astype(float)*value
    elif kind=='noise':
        arr=img+np.random.default_rng(seed).normal(size=img.shape)*value
    elif kind=='blur' and value:
        return cv2.GaussianBlur(img,(0,0),value)
    else:
        return img.copy()
    return np.clip(arr,0,255).astype(np.uint8)

LEVELS={'original':[0],'brightness':[.45,.7,1.25,1.5],'noise':[10,25,45],'blur':[1,2,4]}
