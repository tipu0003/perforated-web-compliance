"""Zero-FE geometry-to-SPD correction anchored to an approximate beam operator.

The beam model integrates bending/shear flexibility through the perforated
section. It is an approximation to the 2D plane-stress model, not another FE
reference or an exact solution. The ML residual corrects that model mismatch.
Analytical quadrature is performed during every prediction and must be timed.
"""
from __future__ import annotations
import numpy as np
from equivariant_models import KernelFeatures,log_spd,whiten,spectral,sym

def beam_operators(geometry,points=2401):
    geometry=np.asarray(geometry,float);outputs=[]
    if geometry.ndim!=2 or geometry.shape[1]<5:raise ValueError('Require L,cx/L,ry,rx/ry,cy as first five geometry columns')
    E=200e9;nu=.3;thickness=.012
    for row in geometry:
        L,cxratio,ry,aspect,cy=row[:5];cx=cxratio*L;rx=ry*aspect
        xx=np.linspace(0,L,points);centers=np.array([.25,.5,.75])*L
        aa=centers-.03*L;bb=centers+.03*L;reaction=1-centers/L
        moments=xx[:,None]*reaction-(np.maximum(xx[:,None]-aa,0)**2-np.maximum(xx[:,None]-bb,0)**2)/(2*(bb-aa))
        shear=reaction-(np.maximum(xx[:,None]-aa,0)-np.maximum(xx[:,None]-bb,0))/(bb-aa)
        half=ry*np.sqrt(np.maximum(0,1-((xx-cx)/rx)**2))
        area=thickness*(1-2*half);centroid=-thickness*2*half*cy/area
        inertia=thickness*(1/12-2*half**3/3-2*half*cy**2)-area*centroid**2
        if min(area.min(),inertia.min())<=0:raise ValueError('Nonphysical beam section')
        integrand=moments[:,:,None]*moments[:,None,:]/(E*inertia[:,None,None])+shear[:,:,None]*shear[:,None,:]/((5/6)*E/(2*(1+nu))*area[:,None,None])
        outputs.append(np.trapezoid(integrand,xx,axis=0)*1e9)
    ans=sym(np.asarray(outputs));np.linalg.cholesky(ans)
    return ans

class BeamAnchoredSPD:
    def __init__(self,ridge=1e-4,gamma=None,max_centers=128,seed=412):
        self.ridge=float(ridge);self.features=KernelFeatures('rbf',gamma,max_centers,seed)
    def fit(self,low,anchor,target,geometry=None):
        if target.shape[-1]!=3:raise ValueError('This beam baseline is defined for the three vertical plane-stress ports only')
        b=beam_operators(geometry);r=np.linalg.cholesky(b)
        tangent=log_spd(whiten(r,target));self.ij_=np.triu_indices(3)
        self.weights_=np.where(self.ij_[0]==self.ij_[1],1.,np.sqrt(2))
        y=tangent[:,self.ij_[0],self.ij_[1]]*self.weights_
        self.features.fit(geometry);phi=self.features.transform(geometry)
        penalty=np.full(phi.shape[1],self.ridge);penalty[0]=max(self.ridge*1e-5,1e-12)
        self.coef_=np.linalg.solve(phi.T@phi/len(phi)+np.diag(penalty),phi.T@y/len(phi))
        return self
    def predict(self,low,anchor,geometry=None):
        b=beam_operators(geometry);r=np.linalg.cholesky(b)
        phi=self.features.transform(geometry);y=phi@self.coef_/self.weights_
        tangent=np.zeros((len(b),3,3));tangent[:,self.ij_[0],self.ij_[1]]=y;tangent[:,self.ij_[1],self.ij_[0]]=y
        ans=sym(r@spectral(tangent,np.exp)@r.swapaxes(-1,-2));np.linalg.cholesky(ans)
        return ans
