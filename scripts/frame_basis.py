"""Basis of the frame model: a small rotation whose three components are piecewise-linear in G and in BP-RP."""
import numpy as np
from calib import rot_design
GK=np.array([3.5,4.5,5.5,6.5,7.5,8.5,9.5,10.5,12.0]); CK=np.array([0.0,0.35,0.65,0.95,1.3,2.0]); CREF=2   # colour reference knot (0.65)
def hats(x,knots):
    x=np.clip(np.asarray(x,float),knots[0],knots[-1]); H=np.zeros((len(x),len(knots)))
    j=np.clip(np.searchsorted(knots,x,side="right")-1,0,len(knots)-2); w=(x-knots[j])/(knots[j+1]-knots[j])
    H[np.arange(len(x)),j]=1-w; H[np.arange(len(x)),j+1]=w; return H
def basis(G,col):
    B=np.hstack([hats(G,GK),np.delete(hats(col,CK),CREF,axis=1)]); return B          # (N, 9+5)
def design(ra,dec,G,col):
    M0,M1=rot_design(ra,dec); B=basis(G,col)                                           # rows: d_ra = M0.eps, d_dec = M1.eps
    Xa=(M0[:,:,None]*B[:,None,:]).reshape(len(B),-1); Xd=(M1[:,:,None]*B[:,None,:]).reshape(len(B),-1); return Xa,Xd
