"""SMART ROOT 2.0 • исследовательский поиск, без автоматической оценки.
Вход: uint8 «Шов · обзор» 65%, горизонтальная ось либо упакованные треки SmartWeld.
Рамки локализуют кандидатов, размеры не измеряются. © Алексей Ефесов.
"""
from pathlib import Path
import cv2 as cv
import numpy as np

import json
MODEL = [[[[0.04518837183078682, -0.8439250213105561, 0.5011373798283169, 0.652166902184157, -1.1990703766821476, 0.13481332531612633, 1.0354337189897704, -0.5844524836437575, 0.39155143021536476, -0.7497101057686113], [0.05196751792564446, -0.44993073660888977, 0.07781032318181347, 0.8419761389813412, -1.6350738978785895, 0.20515229231724375, 1.267480246835023, -0.15815260332746142, -0.5990318688194537, -0.3658610391752286], [0.12377964068664016, 0.30567345807912977, -0.6292441615316475, -0.19943679390005342, 0.0797335226401872, 0.04401873799153064, -0.12882955811695218, 0.5768364519543168, -1.4254576236772118, 0.4515725242603824], [-0.4756910921374255, -1.100789866009763, -1.4639614294105756, 1.1150945966166836, -0.18251682180555037, -0.5026759815774414, 0.12730633628835855, -0.05881962667136124, 0.7736080868319186, -0.33885235646158796], [0.7050147133577664, 0.9700105069667065, 1.045461620423618, -0.3466316203125579, -0.1996830274303609, -1.2387161130431137, 0.2863616732322959, 1.3512210194369683, 1.6442022013771511, 1.3942099177749578], [0.061540468595195116, -0.2148830878917326, -0.2976898600772087, 0.039346629388518586, -1.072297893052292, -1.1511806253181878, 0.7112783213738645, 0.4527544301977977, -1.0211615938630791, 0.1893867177772307], [0.44473049002822657, 0.2598388300838929, -0.3999001699848763, 0.3653069665801427, -0.20023632599042113, -0.5399950458659626, 0.06142202231454304, 0.15039374036161876, -0.5306026789495529, 0.4135578602145379], [-0.10417422431442963, 0.18226814630302515, 0.08405750852574784, 0.1700726324911384, 0.5027746736154883, -0.1161848996042994, -0.40393972178225995, -0.06747736638325755, 0.32587919531959375, -0.05832001444151377], [1.0203727403278824, 0.06731197105941214, -0.510994985759225, 1.0907880839761728, 0.67729601675717, -1.0745856132686376, -0.5448308319187167, 0.01814059955365173, -1.7527393028889269, 0.4688547009928584], [-0.7755535998535648, -0.36843498752977155, 0.14527638017534417, 0.32574044195331947, 0.5351937373316794, -0.31314020815982224, -0.2969263504040239, -0.6457113025742063, 0.9029143910753388, -0.8409152507117291], [0.22115531523721363, -1.2869284416059052, 0.31755317797782057, 0.3936126211479697, 0.3044021757726532, -1.1011552561713116, -0.31125801569032696, -0.3639267354564497, -0.7784861711493805, -0.5965905663465246], [-0.5769952164789034, -0.24097897512485608, 0.6575146197373013, 0.07402603493691375, 0.8195139175858039, -0.6681525226555758, -0.6734180986195472, 0.30510491254476546, 0.5779913643168096, 0.14135108251093953], [-0.8142999458126932, 0.5668916945133128, 0.1888444919955991, -0.01116006608671594, 0.20756542689335972, -0.41125495479955476, -0.22615571844496155, 0.0361274675095922, 0.41801515218234075, 0.04892842385120589], [0.3716707515770193, 0.627109381862275, -0.24770017385742352, 0.07527110207445636, 0.6327873401538059, -0.26035082108958363, -0.5545385865624213, 0.25008771073575997, -0.5717565292996314, 0.5193092202539052]], [-0.384838873633252, -0.3357429770906797, -0.556340295617764, -0.22172098049496583, -0.937997616370325, 0.1839676776066586, 0.6482429516809484, -0.9409506704385918, 0.20278212512241928, -0.70841315126652], [1.519181044665661, 1.8813437186928426, 1.7391331518142543, -1.5250649075187073, 2.357381368659058, -2.262046141544534, -1.8943817670074166, 1.7794739109048725, -2.47189795931603, 1.9196249948417186], [-0.47999194569653975]], [[[1.2538247263545224, -0.04703092381961435, 0.8621475556749412, 0.481867896771258, -0.4417004339745691, 1.2744062180395106, 0.7654985006705666, -0.3722605948529611, -0.7069974087093783, 1.1914755695478485], [-0.06625403942307101, 0.5164011532959145, -0.19104981613362973, -0.013450908045559904, -0.9991496083125567, 1.207293845400412, 1.3399343216034674, -0.39077404465779175, 0.04410838423867285, 1.1697918407677013], [-1.1009278425914657, 0.8370512657774808, -0.9056083536169276, -0.10228392848967224, -0.1675716326514704, 0.04542891035112038, 0.25899710199639897, 0.3382564672419998, 0.5708175122811634, 0.06441802808405411], [0.5848852993034003, -1.0498465642469166, 0.4368184427458485, 1.3080692481942207, -0.032465597173313814, 0.08842206585733638, -0.031383691482614946, -1.379720475356676, -0.6954158021847232, 0.037524277626612146], [-1.1261920723835346, 0.27354456941592875, -0.9079846862298044, -0.30459928385184104, -0.17397407427571318, 0.3246996228102264, 0.2524196917325053, 0.03785305558483401, 0.5034823324229283, 0.33244527420938635], [-1.0181146705449284, -0.45128062791374973, -0.43981579184682523, -0.006883137550787965, 0.5547898531727962, 0.18615119496983107, -0.14027255205479774, -0.2309947960507085, 0.2156557931368027, 0.18126474469890044], [0.40683275369695776, 1.1930814765472866, -0.04791514408816755, -0.29580267365137425, 0.31088403449954327, -0.39555909946212076, -0.3565902757954328, -0.10455619686843227, 0.4139079013749738, -0.38092342631154186], [0.3977585753099312, -0.4822253474161353, 0.13087965401228344, 0.18857904124114794, 0.3903218941538623, -0.26098703061412276, -0.4394587422781142, -0.33750864138524767, -0.22505998540156205, -0.28088490387299553], [-0.10870755089215003, 1.5066215911610736, -0.37053510545295015, -0.07681057359142923, 0.7765532008702688, -0.8801776445519627, -0.8368452334648712, -1.0930425820477068, 0.490956092882987, -0.8205774660305974], [1.032212201968651, -1.3272861687911839, 0.6805777378235869, 0.15391136799460184, 0.544826103518093, -0.40289140530459266, -0.6126434050863658, -0.32376780346438133, -0.5724018173221754, -0.41181407235957845], [0.3811490811497796, 0.3453807053119428, 0.26239395150875094, 1.2208358936368537, 1.022236151441899, -0.32894972416264623, -0.7558892949926136, -1.3663716106295474, -0.6217949150497407, -0.3570846823480964], [-0.34907845254721404, -1.037285394153884, -0.23145749774557134, -0.3479868527634764, 0.3745023910799552, -0.7302944326100572, -0.5751933348757453, 0.1251863032901324, 0.2956456771582636, -0.6706231302119146], [-0.02895355101496164, -0.767863687166719, 0.019265269001042883, -0.29523458835050387, 0.1673314056926445, 0.041944606828041436, 0.014696325508196228, 0.021249531934369424, 0.002397200671239522, 0.037661072638613714], [0.16617337441903932, 0.7820260460452657, -0.15423952915783157, -0.3330871165067704, 0.6447975263714022, -0.6615275339558655, -0.6856087081963746, -0.17541939631323952, 0.3678765920776288, -0.6567457192598561]], [0.9820744475634982, 0.03739950791831065, 0.6921871839663353, -0.15623579754880906, -0.7778411767636818, 0.8882699799461138, 0.9055080483682515, 0.757318709286164, -0.22817555356999925, 0.8191466179901464], [-2.536027687706926, 2.8523307258446344, -1.714205405856177, -1.7462095653421505, 1.6074747376055802, -1.7494703676327534, -1.6695240707677415, 1.7886974749493874, 1.567141056344109, -1.6530874270912201], [-0.5218938533026664]], [[[0.9253493502414107, 0.27036224360931593, 0.6163316352976603, -0.20474938500800788, 0.44060077203662684, -1.1493907767044194, 0.17241693538876637, 0.2909716338538597, -0.2972300295860068, -0.3137854565597328], [0.3003458444309146, 0.9175736171169101, 0.5404403143220311, -0.06040271995332422, 0.8773416827048784, -1.3701021212244096, 0.3714439010510209, -0.7402306042027755, -0.688766674543796, -1.1354135374354517], [-1.8358328877424306, -0.2700157194258157, -0.9710901235952297, 1.1396459902010982, -0.37736040998200576, 0.8945106374998926, -0.1596944597043331, -1.3114597167174034, 0.18830520973040657, 0.11108779890555935], [1.0372235938124903, 0.5591250599997829, 0.42970768491772277, 0.19433951985540016, 0.6308236206929164, -0.49964322609382866, -0.023814105493411925, -1.2936828493267574, -0.38666891643537776, -1.3186398372572463], [1.2278718188427953, -0.19350173688285655, -1.2772837921760016, 1.3866604296610738, -0.4042243528984156, -0.3719152907297856, 0.5185146720392697, 1.241321303126572, 0.10047765393571896, 0.4381303552742032], [-0.2626273966845959, 0.26861824044845095, -0.16170905574835248, 0.4312542453136323, 0.10453567859502887, -0.3200531044383738, -1.0037146169118116, 0.24684985805304113, -0.08295827533217266, -0.39609383940225856], [-0.0926761671366688, 0.11948388335869604, 0.05204186910196834, -0.03390055303604796, 0.06979875950631093, -0.06312348858934268, 0.16350900469930849, -0.5980354257305281, -0.14922539784852784, -0.29822503907263725], [0.22710438436108246, 0.0217532091727656, 0.13877459354548094, -0.3197988184177313, 0.03835089765996587, -0.10543143995980044, -0.41208284389801686, 0.14848690016949195, -0.012406802024636324, -0.28066211709974714], [-1.4081678646813496, -0.21159899319102043, -0.41107373606814207, 0.12885110408518405, -0.41873253665095694, 0.5344327022187524, -1.1511027669728515, -0.331769969483358, 0.021199214038675817, -0.32107309326688227], [0.956610619733974, 0.21540368462162252, 0.9967374515550337, -1.156483514654379, 0.35634579395312294, -0.10369665114577407, -0.403273616281315, 0.4985481576223369, -0.1928451771744285, -0.4819760489591913], [-1.17428897166113, 0.6231098764454233, 0.17053950385018413, -0.17988800916604655, 0.3845876668724862, 0.3161352735142273, -1.3033063451497926, 0.2510378476960846, -0.31873231025944737, -0.8392424010722875], [0.21447277924991162, -0.3751164608667738, -0.38187210410207106, 0.2991903114477549, -0.2926167721825945, 0.5663473635186324, -0.6527377557192156, 0.397767459523388, 0.2219718011159397, 0.3706243908975727], [0.1520290206877109, 0.0044859253323324254, 0.17971952095601404, 0.010558236806922227, 0.07581621839173033, 0.1893608535101487, -0.9527192640959089, 0.8851238836628855, -0.03955168589556772, -0.12549781162099433], [-0.7669028824028289, -0.9409361405440276, -0.41820452080815335, 0.2375732162417391, -0.801316483291026, 0.753248982915647, -0.3941762507564345, 0.2103432561057985, 0.5122633662900962, 0.22099389885042975]], [0.5068833312612424, 0.5806612500063677, 0.6046651552359429, -0.4633233576526299, 0.6218244475529336, -0.656392181476426, 0.6796640687083625, -0.9309327535611496, -0.34043070413268356, 0.18269824079128194], [-2.763574987287259, -1.8622050618914638, -2.202276111936828, 2.0913864235882142, -1.7650212608425486, 2.17453317865887, -2.1984846912274154, 2.37305393597866, 1.1780366958447823, 1.9227265098872484], [-0.6248627086219082]]]

def candidates(image, tracks):
    if image.shape != (1000, 2536) or image.dtype != np.uint8:
        raise ValueError("Исследовательская версия рассчитана на обзор 2536 × 1000 px")
    vertical = bool(tracks and tracks[0])
    gray = image.T if vertical else image
    h, w = gray.shape
    strips = tracks[1] if tracks else [([w*.16,w*.84],[h*.5,h*.5],[h*.33,h*.33])]
    a = gray.astype(np.float32)
    fine = cv.GaussianBlur(a,(13,9),2.5)
    middle = cv.GaussianBlur(a,(35,21),7,sigmaY=4)
    # Reject isolated labels and rectangular penetrameters, independent of report ID.
    artifacts = np.zeros_like(gray)
    for threshold in (145,170,190):
        binary = (fine>threshold).astype(np.uint8)
        contours,_ = cv.findContours(binary,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            rect = cv.minAreaRect(contour)
            short,long = sorted(rect[1])
            if 35<short<115 and 125<long<360 and cv.contourArea(contour)>.71*short*long:
                cv.fillConvexPoly(artifacts,cv.boxPoints(rect).astype(np.int32),1)
    artifacts = cv.dilate(artifacts,np.ones((79,79),np.uint8))
    boxes = []
    for u, v, radius in strips:
        xx = np.arange(max(50,int(u[0])),min(w-50,int(u[-1])),5)
        if not len(xx):
            continue
        center = np.interp(xx,u,v)
        rad = np.interp(xx,u,np.broadcast_to(radius,np.shape(u)))
        yy = np.arange(48,h-48,3)[:,None]
        valid = np.abs(yy-center) <= (.85 if tracks else 1.)*rad
        v0 = middle[yy,xx]
        profiles = []
        for d in (10,18,28,40):
            low, high = middle[yy-d,xx]-v0, middle[yy+d,xx]-v0
            profiles.append(np.minimum(low,high))
        strength = np.maximum.reduce(profiles)
        if not tracks:
            # Broad fallback for weak / double walls. Never imply a validated weld.
            valid &= (middle[yy+28,xx]+middle[yy-28,xx]>245)
        strength = np.where(valid,strength,-1000)
        base = np.median(np.maximum(strength.max(0),0))
        peaks = cv.dilate(strength,np.ones((9,9),np.uint8))
        rows,cols = np.where((strength>=peaks)&(strength>=5))
        for i,j in sorted(zip(rows,cols),key=lambda p:-strength[p])[:32]:
            x,y=int(xx[j]),int(yy[i,0])
            if (not tracks and (x<w*.23 or x>w*.77)) or y<105 or y>h-105:
                continue
            if fine[y-30:y+31,x-30:x+31].max()>242:
                continue
            if artifacts[y,x]:
                continue
            support = middle[y-45:y+46,max(0,x-145):x+146].max(axis=0)
            if np.mean(support>150)<.70:
                continue
            core=float(middle[y,x])
            feat=[p[i,j]/70 for p in profiles]
            feat.extend([(strength[i,j]-base)/55,(150-core)/80])
            for d in (10,22,44):
                sides=middle[y,x-d],middle[y,x+d]
                feat.extend([(min(sides)-core)/60,(max(sides)-core)/60])
            patch=fine[y-15:y+16,x-16:x+17]
            feat.extend([patch.std()/40,np.abs(np.diff(patch,axis=1)).mean()/5])
            boxes.append((y if vertical else x,x if vertical else y,
                          np.asarray(feat,dtype=float).clip(-3,3)))
    return boxes


def scores(features, model=None):
    weights=MODEL if model is None else model
    if not weights:
        raise RuntimeError("Отсутствуют веса сети")
    prediction=[]
    for w,b,v,t in weights:
        z=np.tanh(np.asarray(features)@np.asarray(w)+b)@np.asarray(v)+t
        prediction.append(1/(1+np.exp(-np.clip(z,-40,40))))
    return np.mean(prediction,axis=0)


def rank(points, model=None):
    if not points:
        return []
    p=scores(np.stack([v for x,y,v in points]),model)
    return sorted([(float(s),int(x),int(y)) for s,(x,y,_) in zip(p,points)],reverse=True)


def inspect_frame(raw, photo):
    """Call from a worker thread with the original DCM frame."""
    import GVTools as gv
    view=gv.smart_overview(raw,photo)
    tracks,reason=gv.SmartWeld.locate(raw,photo,lambda *_:view)
    tracks=gv.WeldTools.validated(tracks,raw.shape)
    points=candidates(view,tracks)
    return view,rank(points),bool(tracks),reason
def aggregate(frames):
    values = np.asarray([s for frame in frames for s,x,y in frame],float)
    if not values.size:
        return None
    z = np.log(np.clip(values,1e-8,1)/np.clip(1-values,1e-8,1))
    value = z.max()+.18*np.log(np.exp((z-z.max())/.18).mean())
    return float(1/(1+np.exp(-value)))



import re
import hashlib
from PySide6.QtCore import Qt, QTimer, QRectF, QSaveFile, QIODevice, QLockFile
from PySide6.QtGui import QPen, QColor, QPixmap
from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QPushButton, QLabel, QComboBox,
    QGraphicsScene, QGraphicsView, QFileDialog, QMessageBox, QCheckBox
)
import DefectVision as dv

CLASSES = ('Fa','Da','Dc','Db','Fc','Aa','Артефакт','Не Fa','Сомнение')


def read_labels(path):
    if path.stat().st_size > 32*1024*1024:
        raise ValueError('Файл разметки больше 32 МиБ')
    data=json.loads(path.read_text(encoding='utf-8-sig'))
    if not isinstance(data,dict) or data.get('format')!='root-2' or not isinstance(data.get('labels'),list):
        raise ValueError('Требуется RootLabels.json формата root-2')
    result=[]
    for i,a in enumerate(data['labels'],1):
        try:
            x,y,r,b=a['xyxy']
            ok=(isinstance(a['xyxy'],list) and all(type(v) is int for v in (x,y,r,b))
                and 0<=x<r<=2536 and 0<=y<b<=1000 and a['code'] in CLASSES
                and re.fullmatch('[a-f0-9]{64}',a['sha']) and isinstance(a['file'],str)
                and type(a['frame']) is int and 1<=a['frame']<=500)
        except (ValueError,TypeError,KeyError):
            ok=False
        if not ok:
            raise ValueError(f'Некорректная рамка № {i}')
        result.append({k:a[k] for k in ('sha','frame','file','code','xyxy')})
    return result


def write_labels(path,rows):
    data=json.dumps(dict(format='root-2',labels=rows),ensure_ascii=False,indent=2).encode()
    file=QSaveFile(str(path))
    if not file.open(QIODevice.OpenModeFlag.WriteOnly) or file.write(data)!=len(data) or not file.commit():
        raise OSError(file.errorString())


def analyse(path,stamp,frame,digest):
    dv.verify_source(path,stamp)
    if not digest:
        with path.open('rb') as f:
            digest=hashlib.file_digest(f,'sha256').hexdigest()
    raw=dv.load_frame(path,frame)
    if raw.shape!=(1000,2536):
        raise ValueError('SMART ROOT 2.0 поддерживает только 2536 × 1000 px')
    view,points,track,_=inspect_frame(raw,frame['photo'])
    dv.verify_source(path,stamp)
    return digest,view,points,track


class Canvas(QGraphicsView):
    def __init__(self,owner):
        super().__init__(owner)
        self.owner=owner
        self.setScene(QGraphicsScene(self))
        self.setTransformationAnchor(self.ViewportAnchor.AnchorUnderMouse)
        self.start=None
        self.setDragMode(self.DragMode.ScrollHandDrag)

    def wheelEvent(self,e):
        k=1.2 if e.angleDelta().y()>0 else 1/1.2
        if .09<self.transform().m11()*k<12:
            self.scale(k,k)
        e.accept()

    def mousePressEvent(self,e):
        if self.owner.ready and self.owner.draw.isChecked() and e.button()==Qt.MouseButton.LeftButton:
            self.start=self.mapToScene(e.position().toPoint())
            self.temp=self.scene().addRect(QRectF(),QPen(QColor('#34f5d2'),2))
            return
        super().mousePressEvent(e)

    def mouseMoveEvent(self,e):
        if self.start is not None:
            self.temp.setRect(QRectF(self.start,self.mapToScene(e.position().toPoint())).normalized())
            return
        super().mouseMoveEvent(e)

    def mouseReleaseEvent(self,e):
        if self.start is None:
            return super().mouseReleaseEvent(e)
        p=self.mapToScene(e.position().toPoint())
        rect=QRectF(self.start,p).normalized().intersected(QRectF(0,0,2535,999))
        self.start=None
        self.scene().removeItem(self.temp)
        if rect.width()>=3 and rect.height()>=3:
            self.owner.add([round(t) for t in rect.getCoords()])


class RootDialog(QDialog):
    def __init__(self,w):
        super().__init__(w)
        self.setWindowTitle('RedUsersLab   /   SMART ROOT 2.0   ·   Эксперимент')
        self.resize(1350,780)
        self.w=w
        self.path=Path(w.path)
        self.stamp=w.stamp
        self.frames=list(w.frames)
        self.digest=None
        self.ready=False
        self.job=None
        self.store=Path(w.data_dir).parent/'SmartRoot20'/'RootLabels.json'
        self.store.parent.mkdir(parents=True,exist_ok=True)
        self.lock=QLockFile(str(self.store)+'.lock')
        if not self.lock.tryLock(0):
            raise RuntimeError('Разметка уже открыта в другом окне')
        self.rows=read_labels(self.store) if self.store.exists() else []
        layout=QVBoxLayout(self)
        top=QHBoxLayout()
        layout.addLayout(top)
        def button(row,name,fn):
            b=QPushButton(name)
            row.addWidget(b)
            b.clicked.connect(fn)
            return b
        top.addWidget(QLabel('<b>SMART ROOT 2.0</b>'))
        self.prev=button(top,'◀',lambda:self.go(self.index-1))
        self.sel=QComboBox()
        self.sel.addItems([f'Экспозиция {i+1} / {len(self.frames)}' for i in range(len(self.frames))])
        top.addWidget(self.sel)
        self.sel.activated.connect(self.go)
        self.next=button(top,'▶',lambda:self.go(self.index+1))
        self.hints=QCheckBox('Подсказки Fa')
        self.hints.setChecked(True)
        self.hints.toggled.connect(self.render)
        top.addWidget(self.hints)
        button(top,'Вписать',self.fit)
        button(top,'1:1',lambda:self.canvas.resetTransform())
        top.addStretch()
        button(top,'Импорт JSON',self.load)
        button(top,'Экспорт JSON',self.export)
        self.info=QLabel()
        self.info.setTextFormat(Qt.TextFormat.PlainText)
        layout.addWidget(self.info)
        self.canvas=Canvas(self)
        layout.addWidget(self.canvas,1)
        bottom=QHBoxLayout()
        layout.addLayout(bottom)
        self.code=QComboBox()
        self.code.addItems(CLASSES)
        bottom.addWidget(self.code)
        self.draw=QCheckBox('Рисовать рамку')
        bottom.addWidget(self.draw)
        self.draw.toggled.connect(lambda on:self.canvas.setDragMode(
            QGraphicsView.DragMode.NoDrag if on else QGraphicsView.DragMode.ScrollHandDrag))
        button(bottom,'Убрать последнюю рамку кадра',self.undo)
        self.count=QLabel()
        bottom.addWidget(self.count)
        bottom.addStretch()
        button(bottom,'Закрыть',self.reject)
        note=QLabel('Шов · обзор 65 %  /  Колесо — масштаб. Бирюзовые рамки сохраняются локально. '
                    'Оранжевые — до 3 откликов ≥ 0,50. Размер условный. Балл не является вероятностью. '
                    'Сверяйте с исходным DCM. Решение в журнал не переносится.')
        note.setWordWrap(True)
        layout.addWidget(note)
        self.timer=QTimer(self)
        self.timer.timeout.connect(self.poll)
        self.go(max(0,w.index))

    def done(self,result):
        self.timer.stop()
        if self.job:
            self.job.cancel()
        self.lock.unlock()
        super().done(result)

    def go(self,index):
        if self.job or not 0<=index<len(self.frames):
            return
        self.index=index
        self.sel.setCurrentIndex(index)
        self.ready=False
        self.canvas.start=None
        self.canvas.scene().clear()
        self.count.clear()
        for b in (self.prev,self.next,self.sel):
            b.setEnabled(False)
        self.info.setText(self.path.name+'  ·  Анализ…')
        self.job=self.w.background_pool.submit(analyse,self.path,self.stamp,self.frames[index],self.digest)
        self.timer.start(40)

    def poll(self):
        if not self.job.done():
            return
        self.timer.stop()
        job,self.job=self.job,None
        self.prev.setEnabled(self.index>0)
        self.next.setEnabled(self.index+1<len(self.frames))
        self.sel.setEnabled(True)
        try:
            self.digest,view,self.points,track=job.result()
            self.pixmap=QPixmap.fromImage(dv.qimage_gray(view))
        except Exception as e:
            self.info.setText('Анализ недоступен. '+str(e))
            return
        self.ready=True
        zone='SMART WELD' if track else 'Нет контура · только резервная центральная зона'
        self.info.setText(f'{self.path.name}   /   {zone}   /   Максимальный балл кадра  '+
                          (f'{self.points[0][0]:.3f}' if self.points else 'нет кандидатов'))
        self.render()
        self.fit()

    def fit(self):
        if self.ready:
            self.canvas.fitInView(self.canvas.sceneRect(),Qt.AspectRatioMode.KeepAspectRatio)

    def here(self,r):
        return r['sha']==self.digest and r['frame']==self.index+1

    def render(self):
        if not self.ready:
            return
        self.canvas.start=None
        scene=self.canvas.scene()
        scene.clear()
        scene.setSceneRect(0,0,2536,1000)
        scene.addPixmap(self.pixmap)
        def box(x,y,r,b,text,color):
            pen=QPen(QColor(color),2)
            pen.setCosmetic(True)
            scene.addRect(x,y,r-x,b-y,pen)
            t=scene.addSimpleText(text)
            t.setBrush(QColor(color))
            t.setFlag(t.GraphicsItemFlag.ItemIgnoresTransformations)
            t.setPos(x,max(0,y-34))
        if self.hints.isChecked():
            for score,x,y in self.points[:3]:
                if score>=.5:
                    box(x-45,y-40,x+45,y+40,f'Fa? {score:.2f}','#ffb73e')
        here=list(filter(self.here,self.rows))
        for r in here:
            box(*r['xyxy'],r['code'],'#42f2ef')
        self.count.setText(f'Рамок на кадре {len(here)}  /  Во всей базе {len(self.rows)}')

    def commit(self,rows):
        write_labels(self.store,rows)
        self.rows=rows
        self.render()

    def add(self,xy):
        row=dict(sha=self.digest,file=self.path.stem,frame=self.index+1,xyxy=xy,code=self.code.currentText())
        if row not in self.rows:
            self.commit(self.rows+[row])

    def undo(self):
        if self.ready:
            for i in reversed(range(len(self.rows))):
                if self.here(self.rows[i]):
                    self.commit(self.rows[:i]+self.rows[i+1:])
                    return

    def load(self):
        p,_=QFileDialog.getOpenFileName(self,'Импорт разметки','','JSON (*.json)')
        if not p:
            return
        try:
            key=lambda r:(r['sha'],r['frame'],r['code'],*r['xyxy'])
            known={key(r) for r in self.rows}
            incoming={key(r):r for r in read_labels(Path(p))}
            extra=[r for k,r in incoming.items() if k not in known]
            self.commit(self.rows+extra)
            QMessageBox.information(self,'SMART ROOT',f'Добавлено рамок {len(extra)}. Привязка по SHA-256 и номеру экспозиции.')
        except Exception as e:
            QMessageBox.warning(self,'Импорт',str(e))

    def export(self):
        p,_=QFileDialog.getSaveFileName(self,'Экспорт всех рамок','RootLabels.json','JSON (*.json)')
        if p:
            try:
                path=Path(p)
                if path.suffix.lower()!='.json':
                    raise ValueError('Выберите файл .json')
                write_labels(path,self.rows)
            except Exception as e:
                QMessageBox.warning(self,'Экспорт',str(e))


def launch(w):
    if not w.path or w.index<0 or w.raw is None:
        return w.info_message('Сначала откройте экспозицию DCM.')
    if Path(w.path).suffix.lower()!='.dcm' or w.raw.shape!=(1000,2536):
        return w.info_message('Для SMART ROOT 2.0 требуется DCM 2536 × 1000 px.')
    dlg=RootDialog(w)
    try:
        dlg.exec()
    finally:
        dlg.deleteLater()
