"""两种定位器均输出原图上的四个角点，后续处理共用。"""
import base64
from time import perf_counter
import cv2
import numpy as np
from models_onnx import detect, read_plate

cv2.setNumThreads(2)

def jpeg(img,width=920):
    if img.shape[1]>width:
        scale=width/img.shape[1]
        img=cv2.resize(img,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
    data=cv2.imencode('.jpg',img,[cv2.IMWRITE_JPEG_QUALITY,90])[1]
    return 'data:image/jpeg;base64,'+base64.b64encode(data).decode()

def order(points):
    # 按左上、右上、右下、左下排列，避免旋转矩形的起点不一致。
    left,right=np.split(np.array(points,np.float32)[np.argsort(np.array(points)[:,0])],2)
    return np.vstack([left[left[:,1].argmin()],right[right[:,1].argmin()],
                      right[right[:,1].argmax()],left[left[:,1].argmax()]])

def traditional(img,sat=65,edge=65,kernel=17,stages=None):
    scale=min(1,1280/img.shape[1])
    src=cv2.resize(img,None,fx=scale,fy=scale)
    hsv=cv2.cvtColor(src,cv2.COLOR_BGR2HSV)
    gray=cv2.cvtColor(src,cv2.COLOR_BGR2GRAY)
    blur=cv2.GaussianBlur(gray,(5,5),0)
    # 牌底用色相和饱和度筛选，字符的竖直笔画在 x 方向产生强梯度。
    blue=cv2.inRange(hsv,(93,sat,36),(137,255,255))
    green=cv2.inRange(hsv,(38,max(18,sat//2),92),(92,255,255))
    mask=blue|green
    dx=cv2.convertScaleAbs(cv2.Sobel(blur,cv2.CV_16S,1,0))
    binary=cv2.threshold(dx,edge,255,cv2.THRESH_BINARY)[1]
    # 闭运算填平文字造成的空洞，开运算剔除细线。
    output=[]
    preview=src.copy()
    clean=np.zeros_like(gray)
    for channel in (blue,green):
        filled=cv2.morphologyEx(channel,cv2.MORPH_CLOSE,np.ones((5,kernel),np.uint8))
        filtered=cv2.morphologyEx(filled,cv2.MORPH_OPEN,np.ones((4,7),np.uint8))
        clean|=filtered
        contours=cv2.findContours(filtered,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
    
    
        for c in contours:
            rect=cv2.minAreaRect(c)
            h,w=sorted(rect[1])
            if h<10 or w<45 or not 2.1<w/h<5.3 or cv2.contourArea(c)<.45*h*w:
                continue
            pts=order(cv2.boxPoints(rect))
            x,y,a,b=cv2.boundingRect(c)
            density=np.mean(binary[y:y+b,x:x+a]>0)
            if density<.07 or np.mean(mask[y:y+b,x:x+a]>0)<.18:
                continue
            # 牌底需要足够的色彩覆盖和横向分布的笔画，排除树叶与反光。
            tile=crop_plate(src,pts)
            hue=cv2.cvtColor(tile,cv2.COLOR_BGR2HSV)
            strong=cv2.inRange(hue,(93,sat,36),(137,255,255)) if channel is blue else cv2.inRange(hue,(38,max(18,sat//2),92),(92,255,255))
            if np.mean(strong>0)<.40 or np.std(tile.mean(2))<32:
                continue
            if channel is green and (np.mean(hue[:,:,2])<115 or np.mean(hue[:,:,1])>175):
                continue
            strokes=cv2.Sobel(cv2.cvtColor(tile,cv2.COLOR_BGR2GRAY),cv2.CV_16S,1,0)
            if sum(np.mean(abs(chunk)>100)>.085 for chunk in np.array_split(strokes[8:40],8,axis=1))<6:
                continue
            cv2.polylines(preview,[pts.astype(np.int32)],True,(40,190,255),2)
            output.append(pts/scale)
    if stages is not None:
        stages.extend([gray,blur,mask,dx,binary,clean,preview])
    return output

def crop_plate(img,points):
    # 将两种定位器的四边形都映射到相同的矩形，再送进同一个读号器。
    target=np.float32([[0,0],[159,0],[159,47],[0,47]])
    matrix=cv2.getPerspectiveTransform(order(points),target)
    return cv2.warpPerspective(img,matrix,(160,48),borderMode=cv2.BORDER_REPLICATE)

def run(img,params=None,visual=True):
    result={}
    stages=[] if visual else None
    for name in ['cv','dl']:
        start=perf_counter()
        quads=traditional(img,**(params or {}),stages=stages) if name=='cv' else detect(img)
        located=perf_counter()
        plates=[]
        for pts in sorted(quads,key=lambda p:p[:,0].min()):
            pts=np.clip(pts,[0,0],[img.shape[1]-1,img.shape[0]-1]).astype(np.float32)
            if abs(cv2.contourArea(pts))<20:
                continue
            crop=crop_plate(img,pts)
            text,confidence=read_plate(crop)
            hsv=cv2.cvtColor(crop,cv2.COLOR_BGR2HSV)
            blue=np.count_nonzero(cv2.inRange(hsv,(93,50,25),(137,255,255)))
            green=np.count_nonzero(cv2.inRange(hsv,(34,26,30),(92,255,255)))
            color=('蓝牌' if blue>green else '绿牌') if max(blue,green)>300 else '未知'
            box=np.r_[pts.min(0),pts.max(0)].round().astype(int).tolist()
            plates.append(dict(box=box,text=text,confidence=confidence,color=color,crop=crop))
        result[name]=dict(plates=plates,locate=round((located-start)*1000,2),
                          ms=round((perf_counter()-start)*1000,2))
        for p in plates:
            raw=p.pop('crop')
            if visual:
                p['crop']=jpeg(raw)
    if visual:
        result['stages']=[jpeg(v) for v in stages]
    return result

