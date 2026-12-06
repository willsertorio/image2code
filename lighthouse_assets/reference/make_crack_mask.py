import cv2, numpy as np
im=cv2.imread('photo.png')
up=cv2.resize(im,None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC)
g=cv2.cvtColor(up,cv2.COLOR_BGR2GRAY).astype(np.float32)
gs=cv2.GaussianBlur(g,(0,0),1.6)
bh=np.zeros_like(g)
for k in (9,15):
    ker=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(k,k))
    bh=np.maximum(bh,cv2.morphologyEx(gs,cv2.MORPH_BLACKHAT,ker))
loc=cv2.GaussianBlur(g,(0,0),30)
rel=bh/(loc*0.6+50)
hard=(rel>0.12).astype(np.uint8)
n,lab,st,_=cv2.connectedComponentsWithStats(hard,connectivity=8)
keep=np.zeros(n,bool)
for i in range(1,n):
    w,h,a=st[i,2],st[i,3],st[i,4]
    keep[i]= a>=60 and max(w,h)>=24      # long thin things only
hard=keep[lab]
m=np.clip((rel-0.07)/0.2,0,1)*cv2.dilate(hard.astype(np.uint8),np.ones((3,3),np.uint8))
grad=cv2.GaussianBlur(cv2.Laplacian(g,cv2.CV_32F,ksize=3)**2,(0,0),4)
sky=((grad<6)&(g>140)).astype(np.uint8)
n,lab=cv2.connectedComponents(sky)
top=set(lab[0,:].tolist())-{0}
skym=cv2.dilate(np.isin(lab,list(top)).astype(np.uint8),np.ones((13,13),np.uint8))
rock=1-skym
rock[2*80:2*322,2*560:2*770]=0
rock[2*585:,2*640:]=0
rock[:2*372,:2*470]=0   # grass and far ridge at the left skyline
m=cv2.GaussianBlur(m*rock,(0,0),0.9)
cv2.imwrite('crack_mask.png',(m*255).astype(np.uint8))
prev=np.hstack([up,cv2.cvtColor((m*255).astype(np.uint8),cv2.COLOR_GRAY2BGR)])
cv2.imwrite('prev.jpg',cv2.resize(prev,None,fx=0.5,fy=0.5))
print(m.mean())
