"""用归档实验记录生成自包含 HTML，再用 Edge 打印。正文分析对应本次固定的样本。"""
from benchmark import ROOT,example,run,LEVELS,cv2
from vision import jpeg
from metrics import distort
from statistics import mean,median
from playwright.sync_api import sync_playwright
import json,base64,io
from PIL import Image,ImageOps

docs=ROOT/'docs'
rows=json.loads((ROOT/'data/results.json').read_text('utf8'))
test=[r for r in rows if r['sample'].startswith('test')]
audit=json.loads((ROOT/'data/audit.json').read_text('utf8'))
assert len(test)==528 and len(audit)==48, '请先准备完整的 24 张真实样本'
names=['传统定位','网络定位']
routes=['cv','dl']
def subset(k,m='original',v=0,g=None):
    return [r for r in test if r['route']==k and r['mode']==m and r['level']==v and (g is None or r['group']==g)]
def total(s,f):
    return sum(r[f] for r in s)
def table(head,items):
    return '<table><thead><tr>'+''.join(f'<th>{x}</th>' for x in head.split())+'</tr></thead><tbody>'+''.join('<tr>'+''.join(f'<td>{v}</td>' for v in vals)+'</tr>' for vals in items)+'</tbody></table>'
def pic(url,title):
    with Image.open(io.BytesIO(base64.b64decode(url.split(',',1)[1]))) as image:
        gray=ImageOps.grayscale(image)
        buf=io.BytesIO()
        gray.save(buf,format="PNG")
        url="data:image/png;base64,"+base64.b64encode(buf.getvalue()).decode()
    return f'<figure><img src="{url}"><figcaption>{title}</figcaption></figure>'
def gallery(items):
    return '<div class="gallery">'+''.join(pic(url,t) for url,t in items)+'</div>'
def section(title,*paras):
    return '<h2>'+title+'</h2>'+''.join('<p>'+p+'</p>' for p in paras)
def formula(text):
    return '<aside>'+text+'</aside>'
from html import escape
from textwrap import dedent

# 每段代码均从实际运行的源文件摘录，行号随源码同步。
listings={
    3: ('蓝绿车牌的颜色掩膜','vision.py','blue=cv2.inRange(hsv,(93,sat,36)',3),
    5: ('网络推理与候选过滤','models_onnx.py','pred=infer(DET,',4),
    6: ('CTC 解码中的去重与去空白','models_onnx.py','probs=infer(REC,',3),
    7: ('两种定位结果共用矫正和读号流程','vision.py','crop=crop_plate(img,pts)',2),
    9: ('按交并比进行一对一匹配','metrics.py','for overlap,i,j in candidates:',6),
}
def listing(num):
    if num not in listings:
        return ''
    label,src,first,count=listings[num]
    lines=(ROOT/src).read_text('utf8').splitlines()
    start=next(i for i,line in enumerate(lines) if line.strip().startswith(first))
    body=dedent(chr(10).join(lines[start:start+count]))
    number=list(listings).index(num)+1
    return (f'<div class="listing"><div>代码 {number}　{label}<span>{src} · 第 {start+1}–{start+count} 行</span></div>'
            f'<pre>{escape(body)}</pre></div>')

pages=[]
def page(title,*parts):
    pages.append('<section><header>数字图像处理课程设计</header><h1>'+title+'</h1>'+''.join(parts)+listing(len(pages)+1)+f'<footer>{len(pages)+1}</footer></section>')
im=example('blue')
blue=run(im)
pair=run(example('pair'))
page('基于传统图像处理与深度学习的<br>车牌定位算法对比研究及识别系统实现',
'<div class="author">PlateVision　·　OpenCV 与 ONNX Runtime 对照实验</div>',
pic(jpeg(example('pair'),1000),'图 1　双车测试图（蓝牌与新能源绿牌）'),
section('摘要','车牌识别中，号码读错可能源于定位偏移，也可能源于字符模型误判。本文将定位与读号分开，构建两条共享透视矫正与字符识别器的处理路线。第一条路线利用颜色、形态学和笔画筛选候选区域，第二条路线使用预训练检测网络预测车牌角点。系统在本地运行，保留检测框、中间图与分阶段耗时。','在 24 张 CCPD 样本上，以交并比严格大于 0.7 作为定位正确的条件，传统路线定位成功 7 张，网络路线成功 19 张。要求整牌同时正确时，两者分别为 4 张和 18 张。强模糊下，网络仍可确定多数车牌的位置，但读号成功数下降。样本量与抽样方式限制了结论的外推范围。'),
'<p class="keywords"><b>关键词</b>　车牌定位　数学形态学　透视变换　交并比　对照实验</p>')
page('01　研究问题与对照设计',
section('1.1　定位误差对识别结果的影响','在编号为 test1 的测试照片中，传统方法读出了完整的车牌号码，但检测框与标注框的交并比只有 0.652。若只核对号码，这张照片算识别成功。若要求交并比大于 0.7，同一结果就会计为一次漏检和一次误检。','为了查清这两种统计结果相差多少，实验保留了每张照片的检测框和识别文字，分别统计定位成功数和整牌正确数。在此基础上，分别改变亮度、噪声强度和模糊程度，观察失误主要发生在哪一步。'),
table('环节 传统定位 网络定位',[['输入','同一张解码图','同一张解码图'],['候选产生','HSV 颜色掩膜','神经网络回归'],['候选筛选','形状与边缘密度','目标分数与重叠抑制'],['几何输出','旋转矩形四角','预测四角'],['读号','统一矫正和 CTC 解码','统一矫正和 CTC 解码']]),
section('1.2　对照实验的设置','同一照片只施加一次扰动，两个定位器读取同一个像素数组。每个定位器仍使用自身需要的缩放和归一化。因而实验比较的是两条定位流程，不能把差异全部解释为某个卷积层的贡献。','读号阶段共享同一模型权重、输入尺寸与解码规则。定位器给出的四角决定采样区域，因此两条路线得到的读号输入可能存在差异。这一差异恰好反映了定位质量对下游任务的影响。'))
page('02　颜色空间与图像预处理',
section('2.1　亮度分支','OpenCV 解码后按蓝、绿、红通道存放像素。将三通道加权得到灰度图，既能减少求导时的数据量，又保留文字相对于底色的亮度变化。灰度化会丢失色相，因此另设一条直接读取彩色原图的颜色分支。'),
formula('Y ≈ 0.299 R + 0.587 G + 0.114 B'),
gallery([(blue['stages'][0],'图 2a　灰度图'),(blue['stages'][1],'图 2b　高斯平滑'),(blue['stages'][4],'图 2c　灰度分支的强边缘'),(blue['stages'][2],'图 2d　颜色掩膜')]),
section('2.2　高斯滤波与颜色分割','灰度分支先用 5 × 5 高斯核做局部加权平均。核中心附近的权重较大，距离较远的像素贡献较小。这样可减少求导对局部噪声的响应，但过强的平滑也会削弱窄笔画。','颜色分支将 BGR 转换为 HSV。在 OpenCV 的八位表示中，蓝色使用色相 93 至 137，绿色使用 38 至 92。默认蓝色饱和度下限为 65，绿色采用其一半向下取整并设置下限。绿色底色上部可能接近白色，单一饱和度范围容易只截取下半块车牌。','图 2d 中白色区域仍包含背景。颜色只提供候选证据，后续还需检查矩形形状以及文字边缘。'))
page('03　传统定位器的候选筛选',
section('3.1　用笔画约束颜色区域','水平方向的 Sobel 算子对左右亮度变化敏感。车牌文字包含大量竖直笔画，取导数绝对值后，这些笔画往往形成紧密的亮线。实现先保留有符号的 16 位结果，再取绝对值，避免负梯度在八位无符号图中被直接截断。'),
formula('Gₓ = [ −1, 0, 1  /  −2, 0, 2  /  −1, 0, 1 ] ∗ Y　　　 E = 1(|Gₓ| > 65)'),
gallery([(blue['stages'][3],'图 3a　水平导数幅值'),(blue['stages'][4],'图 3b　强边缘'),(blue['stages'][5],'图 3c　颜色掩膜闭运算与开运算'),(blue['stages'][6],'图 3d　通过筛选的旋转矩形')]),
section('3.2　连接底色并排除干扰','蓝、绿掩膜分别做闭运算和开运算。使用宽 17、高 5 的核先膨胀再腐蚀，连接被字符隔开的底色；随后用宽 7、高 4 的核先腐蚀再膨胀，去掉孤立细线。处理两类颜色后再合并可视化结果。'.replace('；','。'),'对每个外轮廓拟合最小面积旋转矩形。短边至少 10 像素，长边至少 45 像素，长短边比介于 2.1 与 5.3。再用颜色覆盖、对比度以及八个竖条中的强梯度分布剔除背景。这些规则具有可解释性，但多次筛选会叠加漏检风险。'))
page('04　深度学习定位与坐标还原',
section('4.1　模型的输入','使用 HyperLPR3 的 640 像素检测模型，通过 ONNX Runtime 的 CPU 执行器推理。网络读取固定大小的输入。若直接把任意照片拉伸到正方形，会改变车牌的长宽关系。因此，先按长边缩放，再把短边空出的部分补黑。','设原图宽高为 W 和 H，比例为 s，左侧和顶部填充值为 l、t。图像转为 RGB，数值除以 255，维度调整为批次、通道、高、宽。网络返回的角点必须回到原图坐标系之后才能参与裁剪。'),
formula('s = 640 / max(W, H)　　 x = (x′ − l) / s　　 y = (y′ − t) / s'),
table('步骤 输入 输出',[['缩放','1672 × 941','640 × 360'],['上下补边','360 行有效像素','各补 140 行'],['检测','640 × 640 张量','中心、尺寸、分数、角点'],['还原','网络空间的四个点','原照片上的四个点']]),
section('4.2　重复预测与多车保留','同一车牌附近可能出现多组相似预测。先按目标分数大于 0.45 筛选，再按分数从高到低保留候选，用 0.5 的交并比阈值抑制同一路线中高度重叠的框。两块相隔较远的车牌不会仅因其中一块分数较低就被舍弃。','此处的 0.5 用于检测器内部去重，后文的 0.7 用于和人工标注对照。两个阈值作用不同。将去重阈值降得过低，可能错误压制相邻车辆的车牌。','本文使用已有权重，未重新训练网络。预训练样本是否与评测照片有交集无法确认，实验仅说明本地版本对所选输入的表现。'))
page('05　透视矫正与共享字符识别',
section('5.1　车牌区域的透视变换','对于每块车牌，先按横坐标区分左右两对角点，再分别按高度排序，得到左上、右上、右下、左下。目标矩形角点为 (0,0)、(159,0)、(159,47)、(0,47)。四对对应点确定一个投影变换，车牌被重采样为 160 × 48 像素。'),
formula('λ [u, v, 1]ᵀ = H [x, y, 1]ᵀ　　 H 为 3 × 3 单应矩阵'),
gallery([(p['crop'],names[i]+' · '+p['text']) for i,k in enumerate(routes) for p in pair[k]['plates']]),
section('5.2　解码字符序列','上图为同一张合成双车照片得到的四幅矫正图。传统路线用旋转矩形近似车牌，网络可以直接预测梯形边界。在大视角下，前者可能把背景带进字符区域。严重旋转也可能破坏角点排序的左右假设。','字符模型读取归一化到约 −1 至 1 的 BGR 图像，按序列位置输出标签分数。解码取每个位置的最高分标签，折叠相邻重复项并移除空白。若两个相同字符之间有空白，它们在输出中都被保留。','界面显示的读号分数是保留字符最高分的平均值。它不反映定位框是否达标，也未经概率校准。系统保留未读出号码的框，避免在统计时把字符错误藏进定位漏检。'))
page('06　软件结构与操作流程',
pic('data:image/png;base64,'+base64.b64encode((docs/'workbench.png').read_bytes()).decode(),'图 4　识别工作台实测界面，示例图片来自合成场景'),
section('6.1　单服务结构','React 与 TypeScript 构建出静态页面，FastAPI 在同一端口提供页面和计算接口。上传时由服务端校验格式与尺寸，处理照片方向信息，再将数组交给 vision.run。界面根据原图宽高换算框的位置，缩放页面时标注仍随图像移动。'),
section('6.2　识别记录与参数复核','在工作台切换定位器可以比较框的位置。点击处理阶段进入实验室，改变阈值后重新计算。每次上传的原图和结果存入 SQLite，调参预览不改写原记录。实验页固定使用带标注的合成输入，历史页中的未知照片不参与准确率计算。'))
page('07　样本与仿真方案',
section('7.1　固定输入与分组','真实组取自 CCPD 的两个公开镜像。蓝牌取 CCPD2019 训练压缩包按目录顺序的前 12 张带编码照片，绿牌取 CCPD2020 测试目录的前 12 张。程序从文件名读取矩形坐标与字符索引，并保存每张图片的 SHA-256 摘要，以便在本地重新核对。','抽样保留了文件顺序带来的偏差。蓝牌组中有较小的远距离目标，绿牌组中则有较大的近景目标。颜色与成像尺度同时变化，因此分组差异无法单独归因于底色。两个定位器均未使用这 24 张照片调参。'),
table('用途 图像来源 数量 是否计入主结果',[['开发检查','CCPD 示例及 HyperLPR 示例','6','否'],['合成演示','单车、双车、无牌背景','3','否'],['真实蓝牌','CCPD2019 镜像','12','是'],['真实绿牌','CCPD2020 镜像','12','是']]),
section('7.2　扰动设计','真实组每张图保留原图，并分别生成 4 个亮度等级、3 个噪声等级和 3 个模糊等级。每种变换都从原图开始，不串联干扰。每张衍生图交给两条路线，总计得到 24 × 11 × 2 = 528 条单路线记录。','噪声实验在每个条件下重置伪随机种子为 42。同尺寸图片使用相同的噪声场，便于逐级比较，但没有覆盖不同噪声实现带来的随机波动。扰动图与原图共享空间坐标，因此无需重标车牌位置。'),
formula('统计单位　　24 张原始照片 × 11 个条件 = 264 对结果，独立场景仍为 24 个。'))
page('08　检测与读号的评价规则',
section('8.1　一对一匹配','将预测四边形转换为轴对齐外接框 P，并与标注框 G 比较。两框交集越大、并集越小，交并比越接近 1。只接受严格大于 0.7 的配对。所有候选对按交并比降序处理，已经匹配的预测和标注均不能再次使用。'),
formula('IoU(P,G) = 面积(P ∩ G) / 面积(P ∪ G)'),
section('8.2　计数与分母','正确配对数记为 TP，剩余预测数记为 FP，未配对标注数记为 FN。只有位置达标且全部字符相同的配对才计入 C。仅当分母不为零时计算相应比率。'),
table('指标 计算方式 回答的问题',[['定位精确率','TP / (TP + FP)','提出的框有多少合格'],['定位召回率','TP / (TP + FN)','标注的车牌找到多少'],['整牌正确率','C / (TP + FN)','多少车牌位置与号码同时正确'],['条件读号率','C / TP','定位合格后有多少读对']]),
section('8.3　用双车场景校验','假设一张照片有蓝牌与绿牌各一块。系统正确圈出两块牌，又在蓝牌附近给出一个重复框，且绿牌最后一位读错。此时 TP 为 2、FP 为 1、FN 为 0、C 为 1。召回率为 100%，精确率约为 66.7%，整牌正确率为 50%。','无牌背景没有真实车牌，因此单独看误检数。在实际运行的无牌裁剪样本上，两条路线均未产生候选。该样本只覆盖一个背景，无法据此估算一般街景的误报概率。'))
def base_stats():
    data=[]
    for g in ['蓝牌','绿牌',None]:
        for k,n in zip(routes,names):
            s=subset(k,g=g)
            a,b,c=[total(s,f) for f in ('found','extra','correct')]
            data.append([g or '合计',n,a,b,len(s)-a,c,f'{a/(a+b):.1%}',f'{a/len(s):.1%}'])
    return data
page('09　原图结果与误差分析',
section('9.1　逐组比较','下表按每张真实照片一个标注统计。C 为整牌正确数。一个偏移过大的预测既留下一个未匹配标注，又产生一个未匹配预测，所以误检数与漏检数可以同时增加。'),
table('组别 方法 TP FP FN C 精确率 召回率',base_stats()),
section('9.2　定位条件对整牌正确数的影响','传统路线中，7 个合格定位中有 4 个号码完全正确，条件读号率为 57.1%。网络路线中，19 个合格定位中有 18 个正确，条件读号率为 94.7%。两个分母包含不同照片，不能据此评价同一个字符模型的两个版本。','如果仅检查候选中是否出现正确字符串，传统路线有 11 张满足，网络路线有 22 张满足。严格要求位置同时合格后分别降至 4 张和 18 张。以编号 test1 为例，传统方法读对号码，但外接框交并比约为 0.652，低于主实验阈值。'),
section('9.3　阈值敏感性','保持预测不变，只调整匹配门槛。下表记录各方法通过的照片数。阈值从 0.5 上升到 0.8 时，两条路线的合格数均下降，说明报告定位结果时必须同时给出判定标准。'),
table('方法 >0.5 >0.6 >0.7 >0.8',[[n]+[sum(r['iou']>t for r in audit if r['k']==k) for t in (.5,.6,.7,.8)] for k,n in zip(routes,names)]))
def experiment(mode,title,subtitle,explanation,conclusions):
    vals=[('original',0)]+[(mode,v) for v in LEVELS[mode]]
    tab=[]
    chart='<div class="chart">'
    for m,v in vals:
        lab=str(v) if v else '原图'
        ss=[subset(k,m,v) for k in routes]
        tab.append([lab]+[total(s,f) for s in ss for f in ('found','extra','correct')])
        chart+='<div class="line"><b>'+lab+'</b><div>'
        for j,s in enumerate(ss):
            c=total(s,'correct')
            chart+=f'<div class="track">{names[j]}<span><i style="width:{100*c/24:.1f}%"></i>{c}</span></div>'
        chart+='</div></div>'
    chart+='</div>'
    page(title,section(subtitle,explanation),
         table('条件 传统TP 传统FP 传统C 网络TP 网络FP 网络C',tab),
         chart, f'<figcaption>图 {len(pages)-5}　{title.split()[-1]}中整牌识别正确数（共 24 张）</figcaption>',
         section(str(int(title.split()[0]))+'.2　结果分析',*conclusions))
experiment('brightness','10　亮度变化实验','10.1　整体调整通道强度','对每个通道执行 I′ = clip(αI, 0, 255)，亮度系数取 0.45、0.70、1.25 和 1.50。大于上限的值被截断，模拟高光区域细节丢失。该操作只改变像素幅度，不能完整模拟夜间拍摄的曝光与传感器响应。',['亮度降到原来的 45% 时，传统路线没有输出候选，网络路线仍有 17 个位置合格，其中 16 个号码完整正确。传统方法筛选中的最低亮度、局部对比度和强边缘条件都会受到整体变暗的影响。','亮度系数为 1.50 时，传统方法比原图多识别对了 3 块车牌，但同时产生了 18 个误检框。对于需要人工核对每个候选框的应用，这一代价也应计入比较。'])
experiment('noise','11　高斯噪声实验','11.1　改变噪声幅度','在三通道像素上叠加均值为零的正态噪声，再把数值约束在 0 至 255。标准差 σ 取 10、25 和 45，单位为八位灰度级。每次试验使用相同随机种子，使噪声空间位置保持一致。',['当 σ 为 25 时，传统方法已无候选。虽然灰度分支经过高斯滤波，HSV 分支仍直接使用受噪声影响的彩色图。色相和饱和度波动会让局部掩膜破碎，闭运算也可能把背景和车牌错误连通。','网络定位在 σ 为 25 时仍有 19 个合格框，整牌正确数由原图的 18 减至 15。定位合格并不保证字符笔画仍然清晰。后续可在颜色分支前单独增加降噪，固定其他参数再检验该解释。'])
experiment('blur','12　模糊实验','12.1　改变平滑尺度','分别使用 σ 为 1、2 和 4 像素的高斯核平滑整幅图像，核大小由 OpenCV 按标准差确定。与预处理阶段仅平滑灰度分支不同，这一扰动也作用于颜色分支、网络输入以及后续的矫正图。',['在最强模糊下，网络路线仍有 18 个定位达标，只有 10 个位置与号码同时正确。车牌的大尺度轮廓仍可辨认，细小笔画却可能混在一起。传统路线在同一条件下只匹配 2 个框。','对不同像素宽度的车牌，固定四像素的平滑强度对应不同相对尺度。原始标注框宽度从 87 到 659 像素。下一步宜按车牌宽度分层，或按字符估计宽度设置相对模糊量。'])
times=[]
for k,n in zip(routes,names):
    s=subset(k)
    times.append([n]+[f'{x:.2f}' for x in (mean(t['locate'] for t in s),mean(t['ms']-t['locate'] for t in s),mean(t['ms'] for t in s),median(t['ms'] for t in s))])
page('13　耗时、复现与有效性',
section('13.1　计时边界','在 Windows、Python 3.12、OpenCV 4.11 和 ONNX Runtime CPU 环境下，先用合成图预热，再计时。每张照片先运行传统路线，后运行网络路线。计时包含定位、裁剪、读号和结果整理，排除读盘、扰动生成、网页传输和数据库写入。下表单位为毫秒。'),
table('方法 平均定位 平均后处理与读号 平均总耗时 总耗时中位数',times),
section('13.2　候选框数量对耗时的影响','定位器没有产生候选时，后续无需做透视变换和字符推理。传统路线在强噪声下速度上升，同时完全丧失定位能力。比较延迟时必须同时报告召回率与候选数。当前每个条件只计时一次，线程争用和执行顺序都可能影响结果。','在工作台中显示的时间对应交互式推理，其中可能包含中间图绘制。报告采用关闭可视化的批处理计时。两种模式服务于不同目的，页面上的一次耗时不会严格等于本表均值。'),
section('13.3　复现步骤','首先根据 docs/sample-hashes.txt 核对数据，保持原始编码文件名。随后运行 benchmark.py 生成每个条件的计数和耗时，运行 audit.py 复算原图框的交并比。最后按样本组与定位路线汇总，不把开发图和合成演示图并入真实组。','实验的主要限制是样本规模小、来源集中且没有随机抽取。多车和无牌只做了合成案例验证。实际停车场的遮挡、夜间反光和多块区域相互重叠仍需要新数据。'))
page('14　结论与参考资料',
section('14.1　结论','在所选 24 张原始照片上，网络路线和传统路线的整牌正确率分别为 75.0% 和 16.7%。在 IoU 大于 0.7 的规则下，两者均有部分读对的号码因为定位偏移未计入成功。对于需要准确遮盖车牌或裁剪留档的任务，保留框的位置评价有实际意义。','传统路线的每条筛选规则都能通过中间图复核，适合观察颜色、几何和梯度对定位的影响。网络路线在本组低亮度和噪声实验中保留了更多有效框。强模糊下，读号成为另一项限制。选择改进环节前，应先检查定位框、矫正图和最终文字三类证据。'),
section('14.2　实验局限与改进方法','可先扩大不同尺度与地区的独立样本，再在独立开发集上比较自适应阈值与固定阈值。对于真实多车照片，需要逐块标注并核对遗漏区域。还可将人工标注四角直接送入共享读号器，估计由定位偏差带来的性能损失。'),
'<h2>参考资料与数据来源</h2>'+''.join(f'<p class="ref">[{i}] <a href="{url}">{label}</a></p>' for i,(label,url) in enumerate([
('Xu Z. 等. Towards End-to-End License Plate Detection and Recognition: A Large Dataset and Baseline. ECCV, 2018. CCPD 数据说明与编码规则。','https://github.com/detectRecog/CCPD'),
('HyperLPR 项目组. HyperLPR3 源码与模型配置，模型包 20230229。','https://github.com/szad670401/HyperLPR'),
('OpenCV. Morphological Transformations. 形态学运算及结构元素。','https://docs.opencv.org/4.x/d9/d61/tutorial_py_morphological_ops.html'),
('OpenCV. Geometric Transformations of Images. 透视变换与重采样。','https://docs.opencv.org/4.x/da/d54/group__imgproc__transform.html'),
('CCPD2019 蓝牌样本镜像，okita-souji/ccpd2019train，train.zip。','https://huggingface.co/datasets/okita-souji/ccpd2019train'),
('CCPD2020 绿牌样本镜像，htkien95/ccpd2020，CCPD2020.zip。','https://huggingface.co/datasets/htkien95/ccpd2020')],1)),
'<p class="ref">图 1 至图 4 及矫正图取自合成场景和程序输出。图 5 至图 7 依据 CCPD 样本的实测结果绘制。</p>')
style="""
@page{size:A4;margin:0}
*{box-sizing:border-box}
body{margin:0;font:12pt/1.76 "Times New Roman",SimSun,serif;color:black;-webkit-print-color-adjust:exact}
section{position:relative;background:white;width:210mm;height:297mm;padding:15mm 22mm 20mm;margin:auto;break-after:page}
section:last-child{break-after:auto}
header,footer{text-align:center;font-size:10pt}
header{border-bottom:.65pt solid;padding-bottom:5px}
footer{position:absolute;bottom:11mm;left:0;right:0}
h1,h2{font-family:SimHei,"Microsoft YaHei",sans-serif;font-weight:normal}
h1{text-align:center;font-size:17pt;line-height:1.55;margin:20px 0}
h2{font-size:14pt;margin:16px 0 6px}
p{text-indent:2em;margin:6px 0;text-align:justify}
.author,figcaption{text-align:center;font-size:10.5pt}
.keywords,.ref{text-indent:0}
.ref{font-size:10.5pt;line-height:1.55}
a{color:black;text-decoration:none}
aside{text-align:center;margin:15px 0;font:12pt/1.7 "Cambria Math",SimSun}
table{width:100%;border-collapse:collapse;border-block:1.2pt solid;margin:17px auto;font-size:10.5pt}
th,td{text-align:center;padding:7px 3px}
th{border-bottom:.65pt solid}
figure{margin:14px auto;text-align:center}
img{max-width:100%;max-height:332px}
section:first-child img{max-height:242px}
.gallery{display:grid;grid-template-columns:1fr 1fr;gap:7px 14px}
.gallery figure{margin:6px auto}
.gallery img{display:block;width:100%;max-height:145px;object-fit:contain;margin-bottom:4px}
section:nth-child(6) .gallery img{width:246px}
.chart{margin:15px 12px 8px}
.line{display:grid;grid-template-columns:55px 1fr;font-size:10.5pt;align-items:center;margin:8px 0}
.track{display:grid;grid-template-columns:75px 1fr;line-height:19px}
.track span{display:flex;align-items:center;gap:7px;border-left:1px solid}
.track i{height:10px;background:black}
.track:nth-child(2) i{background:white;outline:1px solid;outline-offset:-1px}
.listing{margin:13px 0 0;padding:7px 12px 8px;border-block:.65pt solid #666;background:#f6f6f6;font-size:10.5pt;line-height:1.45}
.listing span{float:right;font-size:10pt}
.listing pre{margin:5px 0 0;font:10.5pt/1.38 Consolas,monospace}
.author{font-size:11pt;white-space:nowrap}
section:nth-child(3) .gallery img{max-height:125px}
section:nth-child(3) .gallery{gap:0 14px}
section:nth-child(3) p,section:nth-child(6) p,section:nth-child(9) p{line-height:1.65}
section:nth-child(9) td,section:nth-child(9) th{padding:5px 3px}
@media screen{body{background:#ddd}section{margin:18px auto}}
"""
html='<meta charset="utf-8"><title>PlateVision 课程报告</title><style>'+style+'</style>'+''.join(pages)
(docs/'report.html').write_text(html,'utf8')
with sync_playwright() as p:
    b=p.chromium.launch(channel='msedge')
    tab=b.new_page()
    tab.goto((docs/'report.html').as_uri())
    tab.emulate_media(media='print')
    gaps=(tab.locator('section').evaluate_all('els=>els.map(e=>Math.round(e.lastChild.getBoundingClientRect().top-e.lastChild.previousSibling.getBoundingClientRect().bottom))'))
    print('底部余量', gaps)
    assert min(gaps)>12
    tab.pdf(path=str(docs/'report.pdf'),prefer_css_page_size=True,print_background=True)
    b.close()



