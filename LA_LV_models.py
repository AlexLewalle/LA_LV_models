#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Feb 20 15:53:07 2026

@author: alewalle
"""

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
import pickle
import ALpython as AL
from scipy.integrate import odeint
from scipy.optimize import curve_fit
from os.path import expanduser
home = expanduser('~')

# from Lewalle2026_sim import Lewalle2026

#%%

Params = {'LA': {'a': 3944.579512607371,
  'k_trpn_on': 100.0,
  'k_trpn_off': 100.0,
  'ntrpn': 1.6735202109766065,
  'pCa50ref': 6.017725401600836,
  'ku': 6639.855493797335,
  'nTm': 2.064889784164744,
  'trpn50': 0.31226239147656054,
  'kuw': 20871.073171061344,
  'kws': 2256.842742545323,
  'rw': 0.29202163492516864,
  'rs': 0.5989815526257909,
  'gs': 409.14004765513255,
  'gw': 113344.22470909117,
  'phi': 0.9322824447377062,
  'Aeff': 2.8763491517852593,
  'Tref': 168520.6692885566,
  'Koff': 0.0034645566650656464,
  'k1': 2434.5156919521987,
  'koffon': 0.0005337470361252135,
  'SL0': 1.4482986498025123},
 'LV': {'a': 6688.502384265124,
  'k_trpn_on': 100.0,
  'k_trpn_off': 100.0,
  'ntrpn': 1.6479538358288002,
  'pCa50ref': 6.018522110745678,
  'ku': 6639.855493797335,
  'nTm': 1.9785878590631576,
  'trpn50': 0.2828132329594363,
  'kuw': 46513.828245364246,
  'kws': 525.8225986231926,
  'rw': 0.3883602673406812,
  'rs': 0.6497486039539158,
  'gs': 157.65774657937996,
  'gw': 178502.81452818832,
  'phi': 2.176285506475726,
  'Aeff': 3.7986478736118388,
  'Tref': 106769.74704211857,
  'Koff': 0.004117372632984713,
  'k1': 2556.4020516765395,
  'koffon': 0.0006752049566395636,
  'SL0': 1.6067119355703767}}


AllParams = ('a',
             'k_trpn_on',
             'k_trpn_off',
             'ntrpn',
             'pCa50ref',
             'ku',
             'nTm',
             'trpn50',
             'kuw',
             'kws',
             'rw',
             'rs',
             'gs',
             'gw',
             'phi',
             'Aeff',
             'Tref',
             'Koff',
             'k1',
             'koffon',
             'SL0')


ifkforce = True

def HillFn(x, ymax, n, ca50):
    return ymax * x**n/(x**n + ca50**n)

class Lewalle2026:

    # Passive tension parameters
    a = None # Pa
    SL0 = None

    # Active tension parameters
    k_trpn_on =  None  # /s
    k_trpn_off = k_trpn_on# 0.1e3 #0.03e3  # /s
    ntrpn = None  # dimensionless
    pCa50ref = None  # M
    ku = None  # /s
    nTm = None  # dimensionless
    # dimensionless (CaTRPN in Eq.9 is dimensionless as it represents a proportion)
    trpn50 = None
    kuw = None  # /s
    kws = None  # /s
    rw = None
    rs = None
    gs = None  # /s 
    gw = None  # /s 
    phi = None
    Aeff = None
    beta0 = 0.
    beta1 = 0.
    Tref = None  # Pa

    Koff = None
    k1 = None   # s-1      (<-- k1 in Campbell2020; rate constant from "OFF" state to unattacherd "ON" state.)
    #k2 = 20 # 200 # s-1    (<-- k2 in Campbell2020; rate constant from unattached "ON" state to "OFF" state.)
    k2 = None
    
    koffon = None  # Defined during initialisation, depending on WhichDep
    Dep_k1ork2 = None

    koffon_ref = {'totalforce': 1.74e-3}

    def pCai(self, t): return 4.8

    ksu_fac = 1.0

    def kwu(self):
        return self.kuw * (1/self.rw - 1) - self.kws 	# eq. 23

    def ksu(self):
        return self.kws*self.rw*(1/self.rs - 1) * self.ksu_fac  # eq. 24

    def kb(self):
        return self.ku*self.trpn50**self.nTm / (1-self.rs-(1-self.rs)*self.rw)

    
    dLambda_ext = 0.1       # To be specified by the experiment
    Lambda_ext = 1.1          # To be specified by the experiment

    def dLambdadt_fun(self, t):
        return 0    # This gets specified by particular experiments

    # Aw = Aeff * rs/((1-rs)*rw + rs) 		# eq. 26
    # As = Aw
    def Aw(self):
        return self.Aeff * self.rs/((1-self.rs)*self.rw + self.rs) 		# eq. 26

    def As(self):
        return self.Aw()

    def __init__(self, Params): #, WhichDep='totalforce', Dep_k1ork2='k1'):  

        for param1 in Params.keys():
            setattr(self, param1, Params[param1])
        
        self.k2 = self.k1 / self.Koff

        # if type(PSet1) == type(None):
        #     PSet1 = pd.Series({par1: 1. for par1 in AllParams})

        # # Initialise all parameters to reference value by default.
        # self.PSet = pd.Series({par1: 1. for par1 in AllParams})

        # if type(PSet1) == pd.core.series.Series:
        #     for par1 in PSet1.index:
        #         assert par1 in self.PSet.index, f'Unknown parameter specified: {par1}'
        #         self.PSet[par1] = PSet1[par1]


        # for param in PSet1.index:
        #     if param == 'koffon':
        #         setattr(self, param, self.koffon * PSet1[param])
        #     else:
        #         setattr(self, param, getattr(Lewalle2026, param) * PSet1[param])

        # """ 
        # Allow for k1, k2, and Koff to be specified pairwise. Specify two of them and the third one is determined consequently.
        # If either of these was not specified via PSet1 (but not all together!), then they are set here, so as to ensure Koff=k1/k2 always.
        # """        
        # assert not ('k1' in PSet1.index and 'k2' in PSet1.index and 'Koff' in PSet1.index), '!!! Cannot specify k1, k2 and Koff simultaneously !!!'
        # if 'Koff' not in PSet1.index:
        #     self.Koff = self.k1 / self.k2
        # if 'k2' not in PSet1.index:
        #     self.k2 = self.k1 / self.Koff
        # if 'k1' not in PSet1.index:
        #     self.k1 = self.k2 * self.Koff


        self.ExpResults = {}    # Initialise experimental results
        self.Features = {}

    def pCa50(self, Lambda):
        Ca50ref = 10**-self.pCa50ref
        # Ca50 = Ca50ref * (1 + self.beta1*(min(Lambda, 1.2)-1))          # wrong???
        Ca50 = Ca50ref + self.beta1*(np.minimum(Lambda, 1.2)-1)
        if np.size(Ca50) > 1:
            if any(np.array(Ca50)<0):
                for j in range(len(Ca50)):
                    if Ca50[j] <=0:
                        Ca50[j] = np.nan
        return -np.log10(Ca50)
        # if np.size(Ca50)==1: 
        #     if Ca50 < 0:
        #         return np.nan
        #     # print((Ca50, Ca50ref, self.beta1, Lambda))
        #     else:
        #         return -np.log10(Ca50)
        # else:
        #     return np.nan
        # if np.size(Ca50)

    def h(self, Lambda=None):
        if Lambda is None:
            Lambda = self.Lambda_ext
        def hh(Lambda):
            return 1 + self.beta0*(Lambda + np.minimum(Lambda, 0.87) - 1.87)
        return np.maximum(0, hh(np.minimum(Lambda, 1.2)))

    def Ta(self, Y):
        CaTRPN, B, S, W, Zs, Zw, Lambda, Cd, BE, UE = Y.transpose()
        return self.h(Lambda) * self.Tref/self.rs * (S*(Zs+1) + W*Zw)

    def Ta_S(self, Y):
        CaTRPN, B, S, W, Zs, Zw, Lambda, Cd, BE, UE = Y.transpose()
        return self.h(Lambda) * self.Tref/self.rs * (S*(Zs+1))

    def Ta_W(self, Y):
        CaTRPN, B, S, W, Zs, Zw, Lambda, Cd, BE, UE = Y.transpose()
        return self.h(Lambda) * self.Tref/self.rs * (W*Zw)

    def F1(self, Y):
        CaTRPN, B, S, W, Zs, Zw, Lambda, Cd, BE, UE = Y.transpose()
        C = Lambda-1
        
        # if type(C) is np.float64:
        #     if C < 0.:
        #         C = 0
        # elif type(C) is np.ndarray:
        #     C[C<0.] = 0. 
                    
        return self.a*C


    def Ttotal(self, Y):
        return self.Ta(Y) + self.F1(Y) #+ self.F2(Y)
    
    def Tp(self, Y):
        return self.F1(Y) #+ self.F2(Y)
        

    def l_bounds(self, WhichParams):
        if WhichParams == 'AllParams':
            WhichParams = AllParams
        return [self.ParBounds[param1][0] for param1 in WhichParams]

    def u_bounds(self, WhichParams):
        if WhichParams == 'AllParams':
            WhichParams = AllParams
        return [self.ParBounds[param1][1] for param1 in WhichParams]

    def Ta_ss(self, pCai=None):
        # if pCai is None:
        #     pCai = self.pCai(0)
        # CaTRPN_ss, B_ss, S_ss, W_ss, Zs_ss, Zw_ss, Lambda_ss, Cd_ss, BE_ss, UE_ss = self.Get_ss(pCai)
        U_ss = self.U_ss(pCai)
        return self.h(self.Lambda_ext) * self.Tref/self.rs * self.kws*self.kuw/self.ksu()/(self.kwu()+self.kws) * U_ss
    
    def U_ss(self, pCai=None):
        if pCai is None:
            pCai = self.pCai(0)
        CaTRPN_ss, B_ss, S_ss, W_ss, Zs_ss, Zw_ss, Lambda_ss, Cd_ss, BE_ss, UE_ss = self.Get_ss(pCai)
        U_ss = 1.0 - UE_ss - B_ss - BE_ss - W_ss - S_ss
        return U_ss
        
    def Kub(self, pCai=None):
        CaTRPN_ss, B_ss, S_ss, W_ss, Zs_ss, Zw_ss, Lambda_ss, Cd_ss, BE_ss, UE_ss = self.Get_ss(pCai)
        Kub = self.ku/self.kb() * CaTRPN_ss**(+self.nTm)
        return Kub
    
    def Tp_ss(self, Lambda=None):
        if Lambda is None:
            Lambda = self.Lambda_ext
        return self.a * (np.exp(self.b*(Lambda-1)) - 1)
    
    def Tp_ss_lin(self, Lambda=None):
        if Lambda is None:
            Lambda = self.Lambda_ext
        return self.a * (Lambda - 1.)

    def Get_ss(self, pCai=None):
        
        if pCai is None:
            pCai = self.pCai(0)
        if isinstance(pCai, int):
            pCai = float(pCai)
        if isinstance(pCai, np.ndarray) or isinstance(pCai, list):
            return np.array([self.Get_ss(pCai1) for pCai1 in pCai]).transpose()

        Lambda_ss = self.Lambda_ext
        Cd_ss = Lambda_ss - 1
        Zw_ss = 0
        Zs_ss = 0

        CaTRPN_ss = (self.k_trpn_off/self.k_trpn_on * (10**-pCai /
                     10**-self.pCa50(self.Lambda_ext))**-self.ntrpn + 1)**-1
        KE = self.k1 / self.k2
        Kub = self.ku/self.kb() * CaTRPN_ss**(+self.nTm)

        Q = self.kws*self.kuw/self.ksu()/(self.kwu()+self.kws) + \
            self.kuw/(self.kwu()+self.kws)
            

        
        
        mu = self.koffon * self.h(self.Lambda_ext) * self.Tref / \
            self.rs * self.kws*self.kuw/self.ksu()/(self.kwu()+self.kws)
       

        """Solve quadratic for U_ss:
        """
        
        kfFp = self.koffon*self.Tp_ss_lin()   # Passive force contribution to feedback
        
        
        # ORIGINAL  BEFORE ra, rb ====
        # aa = mu*(1+1/Kub+Q)
        # bb = (1+1/Kub)*(1+kfFp + 1/KE)  + (1+kfFp)*Q - mu
        # cc = -(1+kfFp)

        # if self.Dep_k1ork2 == 'k1':            
        #     aa = self.r2 * mu*(1+1/Kub+Q)
        #     bb = 1/KE*(1+1/Kub) - self.r2*mu + (1+1/Kub+Q)*self.r2*(self.r1+kfFp)
        #     cc = -self.r2*(self.r1+kfFp)
        # elif self.Dep_k1ork2 == 'k2':            
        aa = mu*(1+1/Kub+Q)
        bb = 1/KE*(1+1/Kub) - mu + (1+1/Kub+Q)*(1+kfFp)
        cc = -(1+kfFp)

        # When this value is small, Taylor-expand the quadratic to avoid numerical error (subtraction of almost-identical large numbers)
        SmallUCriterion = -4*aa*cc/bb**2  
        if SmallUCriterion > 1e-3:
            U_ss =  (-bb + np.sqrt(bb**2 - 4*aa*cc))/2/aa
        else:
            # U_ss =  (1+kfFp)/bb * (1 - mu*(1+1/Kub+Q)*(1+kfFp)/bb**2)  # ORIGINAL  BEFORE ra, rb ====
            # if self.Dep_k1ork2 == 'k1':
            #     U_ss =  self.r2*(self.r1+kfFp)/bb * (1 - mu*self.r2**2*(1+1/Kub+Q)*(self.r1+kfFp)/bb**2)
            # if self.Dep_k1ork2 == 'k2':
            U_ss =  (1+kfFp)/bb * (1 - mu*(1+1/Kub+Q)*(1+kfFp)/bb**2)
                
        # if self.Dep_k1ork2 == 'k1':
        #     UE_ss = 1/KE / (self.r1 + mu*U_ss + kfFp)/self.r2 * U_ss
        # elif self.Dep_k1ork2 == 'k2':
        UE_ss = 1/KE / (1 + mu*U_ss + kfFp) * U_ss
        BE_ss = 1/Kub * UE_ss

       

        B_ss = 1/Kub * U_ss
        W_ss = self.kuw/(self.kwu()+self.kws) * U_ss
        S_ss = self.kws/self.ksu() * self.kuw/(self.kwu()+self.kws) * U_ss

                  
        # assert np.abs(1-(U_ss+UE_ss+B_ss+BE_ss+S_ss+W_ss)) != np.nan and np.abs(1-(U_ss+UE_ss+B_ss+BE_ss+S_ss+W_ss)) < 0.0001   , \
        #     'state probabilities don'' t add up to 1!!'
        return np.array([CaTRPN_ss, B_ss, S_ss, W_ss, Zs_ss, Zw_ss, Lambda_ss, Cd_ss, BE_ss, UE_ss], dtype=float)

    def xXB(self):
        return 0.5 * self.SL0 / self.As()
        
    # %% ODE system

    def gwu(self, Y):
        CaTRPN, B, S, W, Zs, Zw, Lambda, Cd, BE, UE = Y
        return self.gw * abs(Zw)      # eq. 15

    def gsu(self, Y):
        CaTRPN, B, S, W, Zs, Zw, Lambda, Cd, BE, UE = Y
        if Zs < -1:
            return -self.gs * (Zs + 1)
        elif Zs >0:
            return self.gs * Zs
        else:
            return 0
        

    def cw(self, Y=None):
        return self.phi* self.kuw *((1-self.rs)*(1-self.rw))/((1-self.rs)*self.rw)
    def cs(self, Y=None):
        return self.phi * self.kws *((1-self.rs)*self.rw)/self.rs 
    
    # ===========================================

    def U(self, Y):
        CaTRPN, B, S, W, Zs, Zw, Lambda, Cd, BE, UE = Y.T
        return 1-B-S-W - BE-UE

    def k1_fd(self, Y):
        CaTRPN, B, S, W, Zs, Zw, Lambda, Cd, BE, UE = Y        
        return self.k1*(1+self.koffon*max((self.Ttotal(Y), 0.)))
       
    def k2_fd(self, Y):        
        return self.k2

    def dYdt(self, Y, t):
        CaTRPN, B, S, W, Zs, Zw, Lambda, Cd, BE, UE = Y

        dZwdt = self.Aw()*self.dLambdadt_fun(t) - self.cw(Y)*Zw
        dZsdt = self.As()*self.dLambdadt_fun(t) - self.cs(Y)*Zs
        # eq. 9        # kb = self.ku * self.trpn50**self.nTm/ (1 - self.rs - (1-self.rs)*self.rw)     # eq. 25
        dCaTRPNdt = self.k_trpn_on * \
            (10**-self.pCai(t)/10**-self.pCa50(Lambda))**self.ntrpn * \
            (1-CaTRPN) - self.k_trpn_off*CaTRPN
        dBdt = self.kb()*CaTRPN**(-self.nTm/2)*self.U(Y)  \
            - self.ku*CaTRPN**(self.nTm/2)*B  \
            - self.k2_fd(Y)*B   \
            + self.k1_fd(Y) * BE  # eq.10 in Lewalle2026, amended to include myosin off state dynamics
        dWdt = self.kuw*self.U(Y) - self.kwu()*W - \
            self.kws*W - self.gwu(Y)*W     # eq. 12
        dSdt = self.kws*W - self.ksu()*S - self.gsu(Y)*S        # eq. 13

        # New "myosin off" states
        dBEdt = self.kb()*CaTRPN**(-self.nTm/2)*UE  \
            - self.ku*CaTRPN**(self.nTm/2)*BE  \
            + self.k2_fd(Y)*B \
            - self.k1_fd(Y) * BE
        dUEdt = -self.kb()*CaTRPN**(-self.nTm/2)*UE  \
            + self.ku*CaTRPN**(self.nTm/2)*BE  \
            + self.k2_fd(Y)*self.U(Y) \
            - self.k1_fd(Y) * UE

        # Allow this function to be defined within particular experiments
        dLambdadt = self.dLambdadt_fun(t)
        if Lambda-1-Cd > 0:     # i.e., dCd/dt>0    (from eq. 5)
            dCddt = 0 #self.k/self.eta_l * (Lambda-1-Cd)     # eq. 5
        else:
            dCddt = 0 #self.k/self.eta_s * (Lambda-1-Cd)     # eq. 5
        
        # # TEST!!!!    7/4/25
        # if Cd <= 0 and dCddt < 0:
        #     dCddt = 0

        return (dCaTRPNdt, dBdt, dSdt, dWdt, dZsdt, dZwdt, dLambdadt, dCddt, dBEdt, dUEdt)

    def dYdt_pas(self, Y, t):
        CaTRPN, B, S, W, Zs, Zw, Lambda, Cd, BE, UE = Y

        dZwdt = 0
        dZsdt = 0
        dCaTRPNdt = 0
        # kb = self.ku * self.trpn50**self.nTm/ (1 - self.rs - (1-self.rs)*self.rw)     # eq. 25
        dBdt = 0
        dWdt = 0
        dSdt = 0
        dBEdt = 0
        dUEdt = 0

        # Allow this function to be defined within particular experiments
        dLambdadt = self.dLambdadt_fun(t)
        if Lambda-1-Cd > 0:     # i.e., dCd/dt>0    (from eq. 5)
            dCddt = self.k/self.eta_l * (Lambda-1-Cd)     # eq. 5
        else:
            dCddt = self.k/self.eta_s * (Lambda-1-Cd)     # eq. 5

        return (dCaTRPNdt, dBdt, dSdt, dWdt, dZsdt, dZwdt, dLambdadt, dCddt, dBEdt, dUEdt)

    # %% Experiments

    def Doktr(self, Lambda=1.1, tmax=10., nt=100, WhichReset=None, ifPlot=False, ifPlotStates=False, ifSave=False, ifKeepStates=False):
        assert WhichReset is not None, 'Specify ktr reset'
        Lambda_save = self.Lambda_ext

        t = np.linspace(0.0, tmax,nt)
        F0_pas = self.F1(self.Get_ss()) + self.F2(self.Get_ss())

        CaTRPN_ss, B_ss, S_ss, W_ss, Zs_ss, Zw_ss, Lambda_ss, Cd_ss, BE_ss, UE_ss = self.Get_ss()
        U_ss = 1 - B_ss - BE_ss - UE_ss - W_ss - S_ss

        
        #### Reset 1
        """
        All in B
        """
        if WhichReset == 1:
            epsilon = 1.e-10
            B_0 = 1 - 2*epsilon 
            BE_0 = 0  
            UE_0 = 0
            BU_0 = 0.
            S_0 = epsilon
            W_0 = epsilon
            U_0 = 1 - B_0 - BE_0 - UE_0 - W_0 - S_0
            Zs_0 = 0.
            Zw_0 = 0.
            self.Lambda_ext = Lambda
            Lambda_0 = Lambda
            Cd_0 = 0 #Cd_ss    # leave unchanged
            CaTRPN_0 = CaTRPN_ss  # leave unchanged
        

        #### Reset 2
        """
        U, B, UE, BE in steady state
        """
        if WhichReset == 2:
            epsilon = 1e-10
            CaTRPN_0 = CaTRPN_ss  # leave unchanged since Ca is constant
            Kub = self.ku/self.kb()*CaTRPN_0**self.nTm
            KE = self.k1/self.k2
            U_0 = 1/(1+1/KE)/(1+1/Kub)  - epsilon
            B_0 = U_0 / Kub        
            UE_0 = U_0 / KE
            BE_0 = U_0 /KE/Kub
            S_0 = 0.   + epsilon/2
            W_0 = 0.   + epsilon/2            
            Zs_0 = 0.
            Zw_0 = 0.
            self.Lambda_ext = Lambda
            Lambda_0 = Lambda
            Cd_0 = 0.# Cd_ss    # leave unchanged
        
            
        #### Reset 3
        """
        W and S dumped into U
        """
        if WhichReset == 3:
            epsilon = 1e-10
            CaTRPN_0 = CaTRPN_ss  # leave unchanged
            Kub = self.ku/self.kb()*CaTRPN_0**self.nTm
            KE = self.k1/self.k2
            U_0 = U_ss + S_ss + W_ss  - epsilon
            B_0 = B_ss      
            UE_0 = UE_ss
            BE_0 = BE_ss
            S_0 = 0.   + epsilon/2
            W_0 = 0.   + epsilon/2
            Zs_0 = 0.
            Zw_0 = 0.
            self.Lambda_ext = Lambda
            Lambda_0 = Lambda
            Cd_0 = 0 #Cd_ss    # leave unchanged
        
        #### Reset 4
        """
        All in UE
        """
        if WhichReset == 4: 
            epsilon = 1.e-10
            B_0 = 0 
            BE_0 = 0  
            UE_0 = 1 - 2*epsilon 
            BU_0 = 0.
            S_0 = epsilon
            W_0 = epsilon
            U_0 = 1 - B_0 - BE_0 - UE_0 - W_0 - S_0
            Zs_0 = 0.
            Zw_0 = 0.
            self.Lambda_ext = Lambda
            Lambda_0 = Lambda
            Cd_0 = 0 #Cd_ss    # leave unchanged
            CaTRPN_0 = CaTRPN_ss  # leave unchanged
            
        #### Reset 5
        """
        All in BE
        """
        if WhichReset == 5: 
            epsilon = 1.e-10
            B_0 = 0 
            BE_0 = 1 - 2*epsilon 
            UE_0 = 0
            BU_0 = 0.
            S_0 = epsilon
            W_0 = epsilon
            U_0 = 1 - B_0 - BE_0 - UE_0 - W_0 - S_0
            Zs_0 = 0.
            Zw_0 = 0.
            self.Lambda_ext = Lambda
            Lambda_0 = Lambda
            Cd_0 = 0 #Cd_ss    # leave unchanged
            CaTRPN_0 = CaTRPN_ss  # leave unchanged            
        
        #### Reset 6
        """
        W and S dumped into UE
        """
        if WhichReset == 6:
            epsilon = 1e-10
            CaTRPN_0 = CaTRPN_ss  # leave unchanged
            Kub = self.ku/self.kb()*CaTRPN_0**self.nTm
            KE = self.k1/self.k2
            U_0 = U_ss 
            B_0 = B_ss      
            UE_0 = UE_ss + S_ss + W_ss  - epsilon
            BE_0 = BE_ss
            S_0 = 0.   + epsilon/2
            W_0 = 0.   + epsilon/2
            Zs_0 = 0.
            Zw_0 = 0.
            self.Lambda_ext = Lambda
            Lambda_0 = Lambda
            Cd_0 = 0 #Cd_ss    # leave unchanged
        
        #### Reset 7
        """
        W and S dumped into BE
        """
        if WhichReset == 7:
            epsilon = 1e-10
            CaTRPN_0 = CaTRPN_ss  # leave unchanged
            Kub = self.ku/self.kb()*CaTRPN_0**self.nTm
            KE = self.k1/self.k2
            U_0 = U_ss 
            B_0 = B_ss      
            UE_0 = UE_ss 
            BE_0 = BE_ss + S_ss + W_ss  - epsilon
            S_0 = 0.   + epsilon/2
            W_0 = 0.   + epsilon/2
            Zs_0 = 0.
            Zw_0 = 0.
            self.Lambda_ext = Lambda
            Lambda_0 = Lambda
            Cd_0 = 0#Cd_ss    # leave unchanged

        #### Run experiment
        print(f'TEST: Total state populations: {B_0+U_0+BE_0+UE_0+S_0+W_0}=1?' )        
        Y0 = [CaTRPN_0, B_0, S_0, W_0, Zs_0, Zw_0, Lambda_0,
              Cd_0, BE_0, UE_0]  # update initial state vector

        self.dLambdadt_fun = self.FunZero
        Ysol = odeint(self.dYdt, Y0, t)

        F = self.Ttotal(Ysol)
        F_S = self.Ta_S(Ysol)
        F_W = self.Ta_W(Ysol)

        if ifPlot:
            fig1, ax1 = plt.subplots(nrows=3)

            ax1[0].plot(t, F)
            ax1[0].set_ylabel('F_total')
            ax1[1].plot(t, F_S)
            ax1[1].set_ylabel('F_S')
            ax1[2].plot(t, F_W)
            ax1[2].set_ylabel('F_W')
            fig1.suptitle(f'Lewalle2026  ktr   --> Lambda={Lambda}')
            fig1.tight_layout()
        if ifPlotStates:
            fig2, ax2 = plt.subplots(nrows=7, figsize=(7, 10))
            ax2[0].plot(t, Ysol[:, 0])
            ax2[0].set_ylabel('CaTrpn')
            ax2[1].plot(t, Ysol[:, 1])
            ax2[1].set_ylabel('B')
            ax2[2].plot(t, Ysol[:, 2])
            ax2[2].set_ylabel('S')
            ax2[3].plot(t, Ysol[:, 3])
            ax2[3].set_ylabel('W')
            ax2[4].plot(t, self.U(Ysol))
            ax2[4].set_ylabel('U')
            ax2[5].plot(t, Ysol[:, 8])
            ax2[5].set_ylabel('BE')
            ax2[6].plot(t, Ysol[:, 9])
            ax2[6].set_ylabel('UE')
            # AL.y_axis_equalise_range(ax2)
            fig2.suptitle(f'Lewalle2026  ktr states    --> Lambda={Lambda}');  print('Done!')
            fig2.tight_layout()

        self.Lambda_ext = Lambda_save
        self.ExpResults[f'ktr_{Lambda:.2f}'] = {'t': t,
                                                'F': F,
                                                'Fa': F_S+F_W}
        
        if ifKeepStates:
            self.ExpResults[f'ktr_{Lambda:.2f}']['B'] = Ysol[:,1]
            self.ExpResults[f'ktr_{Lambda:.2f}']['U'] = self.U(Ysol)
            self.ExpResults[f'ktr_{Lambda:.2f}']['W'] = Ysol[:,3]
            self.ExpResults[f'ktr_{Lambda:.2f}']['S'] = Ysol[:,2]
            self.ExpResults[f'ktr_{Lambda:.2f}']['BE'] = Ysol[:,8]
            self.ExpResults[f'ktr_{Lambda:.2f}']['UE'] = Ysol[:,9]

    # def Doktr_Ken(self, Lambda=1.1, ifPlot=False, ifKeepData=False,
    #               T_reset=0.02, Nsteps=20, T_recovery=0.5):
        
    #     self.Lambda_ext = Lambda    # Start with the final Lambda before slackening.
        
    #     #### Slackening
        
    #     if ifPlot:
    #         fig = plt.figure(figsize=(6,6))
    #         nplots = 4
    #         my_addsubplot = lambda j: fig.add_subplot(nplots, 1, j)
    #         ax = {'F': my_addsubplot(1), r'$\lambda$': my_addsubplot(2), 'available': my_addsubplot(3), 'bound': my_addsubplot(4)}
        
    #     [CaTRPN_0, B_0, S_0, W_0, Zs_0, Zw_0, Lambda_0, Cd_0, BE_0, UE_0] = self.Get_ss()
        
    #     for jstep in range(Nsteps):
    #         dZ = -(S_0*(Zs_0+1) + W_0*Zw_0) / (S_0+W_0)
    #         Zs_0 += dZ
    #         Zw_0 += dZ
    #         Lambda_0 += dZ / self.As()
            
    #         Y0 = [CaTRPN_0, B_0, S_0, W_0, Zs_0, Zw_0, Lambda_0, Cd_0, BE_0, UE_0]
    #         self.dLambdadt_fun = self.FunZero
    #         t = np.linspace(0., T_reset/Nsteps, 10)
    #         Ysol0, infodict = odeint(self.dYdt, Y0, t, full_output=True)
    #         [CaTRPN_sol, B_sol, S_sol, W_sol, Zs_sol, Zw_sol, Lambda_sol, Cd_sol, BE_sol, UE_sol] = Ysol0.T
    #         U_sol = 1-B_sol-BE_sol-UE_sol-S_sol-W_sol
    #         F_sol = self.Ta(Ysol0)
            
    #         if ifPlot:
    #             ax['F'].plot(t-T_reset +jstep*T_reset/Nsteps, F_sol)
    #             ax[r'$\lambda$'].plot(t-T_reset +jstep*T_reset/Nsteps, Lambda_sol)
    #             ax['available'].plot(t-T_reset +jstep*T_reset/Nsteps, U_sol)
    #             ax['bound'].plot(t-T_reset +jstep*T_reset/Nsteps, W_sol + S_sol)
        
    #         [CaTRPN_0, B_0, S_0, W_0, Zs_0, Zw_0, Lambda_0, Cd_0, BE_0, UE_0] = Ysol0[-1]
            
    #     #### Restretch
        
    #     Zs_0 += self.As()* (Lambda-Lambda_0)
    #     Zw_0 += self.As()* (Lambda-Lambda_0)
    #     Lambda_0 += Lambda-Lambda_0
        
    #     Y1 = [CaTRPN_0, B_0, S_0, W_0, Zs_0, Zw_0, Lambda_0, Cd_0, BE_0, UE_0]
    #     t = np.linspace(0., T_recovery, 1000)
    #     Ysol1, infodict = odeint(self.dYdt, Y1, t, full_output=True)
    #     [CaTRPN_sol, B_sol, S_sol, W_sol, Zs_sol, Zw_sol, Lambda_sol, Cd_sol, BE_sol, UE_sol] = Ysol1.T
    #     U_sol = 1-B_sol-BE_sol-UE_sol-S_sol-W_sol
    #     F_sol = self.Ta(Ysol1)
        
    #     if ifPlot:
    #         ax['F'].plot(t, F_sol);
    #         ax[r'$\lambda$'].plot(t, Lambda_sol)
    #         ax['available'].plot(t, U_sol);
    #         ax['bound'].plot(t, W_sol + S_sol);
        
    #     if ifKeepData:
    #         self.ExpResults[f'ktrKen_Lambda{Lambda:.2f}_pCa{self.pCai(0):.1f}'] = \
    #             {'t': t, 'F':F_sol, r'$\lambda$':Lambda_sol}
        
    #     #### Extract ktr
        
    #     d2Fdt2 = np.diff(F_sol, n=2)
    #     if any(d2Fdt2>=0):
    #         imin = next(j for j,d2Fdt2_1 in enumerate(np.flip(d2Fdt2)) if d2Fdt2_1 > 0)
    #     else:
    #         imin = len(d2Fdt2)
        

    #     fend = self.Ta_ss()
    #     FitFn = lambda  t, f0, ktr : fend + (f0-fend)*np.exp(-ktr*t)    # remove fend from FitFn
    #     try:
    #         Fitval, Fitcov = curve_fit(FitFn, t[-imin:-1], F_sol[-imin:-1], 
    #                                    p0=(F_sol[-imin], 5))  # F_sol[-1],
    #         ktr = Fitval[1]
    #         a_ktr = Fitval[0]-fend
    #         if ifPlot:
    #             ax['F'].plot(t[-imin:-1], FitFn(t[-imin:-1], *Fitval), 'k--', label=rf'$k_\mathrm{{tr}}={ktr:.1f}~s^{{-1}}$')
    #             ax['F'].legend(loc='lower right')
        
    #     except:
    #         ktr = None
    #         a_ktr = None
            
    #     if ifPlot:
    #         for plotname in ax.keys():
    #             # AL.y_axis_to_zero(ax[plotname])
    #             ax[plotname].set_ylabel(plotname)
    #         # ax['F'].set_ylim((0,100e3))    
    #         fig.suptitle(rf'pCa {self.pCai(0)}, $\lambda={Lambda}$ ;  $T_\mathrm{{reset}}={T_reset}$ s, $N_\mathrm{{steps}}={Nsteps}$')
    #         fig.tight_layout()
    #     return ktr, a_ktr
        

    def Doktr_Ken2(self, Lambda=1.1, ifPlot=False, ifKeepData=False,
                  T_reset=0.02, T_restretch=0.001, Nsteps=20, T_recovery=0.5, Nrecovery=1000):
       
        t_save=[]
        F_save=[]
        Lambda_save=[]
        
        self.Lambda_ext = Lambda    # Start with the final Lambda before slackening.
        
        #### Slackening
        
        if ifPlot:
            fig = plt.figure(figsize=(6,10))
            nplots = 9
            my_addsubplot = lambda j: fig.add_subplot(nplots, 1, j)
            ax = {'F': my_addsubplot(1), 
                  # r'$\lambda$': my_addsubplot(2), 
                  'SL': my_addsubplot(2),
                  'W': my_addsubplot(3), 'S': my_addsubplot(4), 'U': my_addsubplot(5), 'UE': my_addsubplot(6),
                  
                  'Fw': my_addsubplot(7), 'Fs': my_addsubplot(8),
                  'Cd': my_addsubplot(9)}
        
        [CaTRPN_0, B_0, S_0, W_0, Zs_0, Zw_0, Lambda_0, Cd_0, BE_0, UE_0] = self.Get_ss()
        
        for jstep in range(Nsteps):
            # dZ = -(S_0*(Zs_0+1) + W_0*Zw_0) / (S_0+W_0)            
            # Zs_0 += dZ
            # Zw_0 += dZ
            # Lambda_0 += dZ / self.As()
            
            dLambda = -(self.a*(Lambda_0-1) + self.Tref/self.rs*((Zs_0+1)*S_0 + Zw_0*W_0))/ \
                (self.a + self.Tref/self.rs*(self.As()*S_0 + self.Aw()*W_0))
            Zs_0 += self.As() * dLambda
            Zw_0 += self.Aw() * dLambda
            Lambda_0 += dLambda
            
            Y0 = [CaTRPN_0, B_0, S_0, W_0, Zs_0, Zw_0, Lambda_0, Cd_0, BE_0, UE_0]
            self.dLambdadt_fun = self.FunZero
            t = np.linspace(0., T_reset/Nsteps, 10)
            Ysol0, infodict = odeint(self.dYdt, Y0, t, full_output=True)
            [CaTRPN_sol, B_sol, S_sol, W_sol, Zs_sol, Zw_sol, Lambda_sol, Cd_sol, BE_sol, UE_sol] = Ysol0.T
            U_sol = 1-B_sol-BE_sol-UE_sol-S_sol-W_sol
            F_sol = self.Ttotal(Ysol0) #self.Ta(Ysol0)
            
            t_save += [t-T_reset - T_restretch +jstep*T_reset/Nsteps]
            F_save += [F_sol]
            Lambda_save += [Lambda_sol]
            
            if ifPlot:
                ax['F'].plot(t-T_reset - T_restretch +jstep*T_reset/Nsteps, F_sol)
                # ax[r'$\lambda$'].plot(t-T_reset - T_restretch +jstep*T_reset/Nsteps, Lambda_sol)
                ax['SL'].plot(t-T_reset - T_restretch +jstep*T_reset/Nsteps, Lambda_sol * self.SL0)
                ax['W'].plot(t-T_reset - T_restretch +jstep*T_reset/Nsteps, W_sol)
                ax['S'].plot(t-T_reset - T_restretch +jstep*T_reset/Nsteps, S_sol)
                ax['U'].plot(t-T_reset - T_restretch +jstep*T_reset/Nsteps, U_sol)
                ax['UE'].plot(t-T_reset - T_restretch +jstep*T_reset/Nsteps, UE_sol)
                ax['Fw'].plot(t-T_reset - T_restretch +jstep*T_reset/Nsteps, self.Ta_W(Ysol0))
                ax['Fs'].plot(t-T_reset - T_restretch +jstep*T_reset/Nsteps, self.Ta_S(Ysol0))
                ax['Cd'].plot(t-T_reset - T_restretch +jstep*T_reset/Nsteps, Cd_sol)
        
            [CaTRPN_0, B_0, S_0, W_0, Zs_0, Zw_0, Lambda_0, Cd_0, BE_0, UE_0] = Ysol0[-1]
            
        #### Restretch
        t = np.linspace(0., T_restretch, 10)
        self.dLambdadt_fun = lambda t : (Lambda-Lambda_0)/T_restretch    # <--- linear restretch
        Ysol1, infodict = odeint(self.dYdt, Ysol0[-1], t, full_output=True)
        [CaTRPN_sol, B_sol, S_sol, W_sol, Zs_sol, Zw_sol, Lambda_sol, Cd_sol, BE_sol, UE_sol] = Ysol1.T
        U_sol = 1-B_sol-BE_sol-UE_sol-S_sol-W_sol
        F_sol = self.Ttotal(Ysol1) #self.Ta(Ysol1)
        
        t_save += [t- T_restretch]
        F_save += [F_sol]
        Lambda_save += [Lambda_sol]
        
        if ifPlot:
            ax['F'].plot(t- T_restretch , F_sol, '.-')
            # ax[r'$\lambda$'].plot(t- T_restretch , Lambda_sol)
            ax['SL'].plot(t- T_restretch , Lambda_sol * self.SL0)
            ax['W'].plot(t- T_restretch , W_sol)
            ax['S'].plot(t- T_restretch , S_sol)
            ax['U'].plot(t- T_restretch , U_sol)
            ax['UE'].plot(t- T_restretch , UE_sol)
            ax['Fw'].plot(t- T_restretch , self.Ta_W(Ysol1))
            ax['Fs'].plot(t- T_restretch , self.Ta_S(Ysol1))
            ax['Cd'].plot(t- T_restretch , Cd_sol)
            
        #### Tension recovery
        self.dLambdadt_fun = self.FunZero
        t = np.linspace(0., T_recovery, Nrecovery)
        Ysol1, infodict = odeint(self.dYdt, Ysol1[-1], t, full_output=True)
        [CaTRPN_sol, B_sol, S_sol, W_sol, Zs_sol, Zw_sol, Lambda_sol, Cd_sol, BE_sol, UE_sol] = Ysol1.T
        U_sol = 1-B_sol-BE_sol-UE_sol-S_sol-W_sol
        F_sol = self.Ttotal(Ysol1) # self.Ta(Ysol1)
        
        t_save += [t]
        F_save += [F_sol]
        Lambda_save += [Lambda_sol]
        
        if ifPlot:
            ax['F'].plot(t, F_sol)
            # ax[r'$\lambda$'].plot(t, Lambda_sol)
            ax['SL'].plot(t, Lambda_sol * self.SL0)
            ax['W'].plot(t, W_sol)
            ax['S'].plot(t, S_sol)
            ax['U'].plot(t, U_sol)
            ax['UE'].plot(t, UE_sol)
            ax['Fw'].plot(t, self.Ta_W(Ysol1))
            ax['Fs'].plot(t, self.Ta_S(Ysol1))
            ax['Cd'].plot(t, Cd_sol)
        
        if ifKeepData:
            self.ExpResults[f'ktrKen_Lambda{Lambda:.2f}_pCa{self.pCai(0):.1f}'] = \
                {'t': t_save, 'F':F_save, 'Lambda':Lambda_save}
        
        #### Extract ktr
        
        # d2Fdt2 = np.diff(F_sol, n=2)
        # if any(d2Fdt2>=0):
        #     imin = next(j for j,d2Fdt2_1 in enumerate(np.flip(d2Fdt2)) if d2Fdt2_1 > 0)
        # else:
        #     imin = len(d2Fdt2)
        

        # fend = self.Ta_ss()
        # FitFn = lambda  t, f0, ktr : fend + (f0-fend)*np.exp(-ktr*t)    # remove fend from FitFn
        # try:
        #     Fitval, Fitcov = curve_fit(FitFn, t[-imin:-1], F_sol[-imin:-1], 
        #                                p0=(F_sol[-imin], 5))  # F_sol[-1],
        #     ktr = Fitval[1]
        #     a_ktr = Fitval[0]-fend
        #     if ifPlot:
        #         ax['F'].plot(t[-imin:-1], FitFn(t[-imin:-1], *Fitval), 'k--', label=rf'$k_\mathrm{{tr}}={ktr:.1f}~s^{{-1}}$')
        #         ax['F'].legend(loc='lower right')
        
        # except:
            # ktr = None
            # a_ktr = None
            
            
        if ifPlot:
            for plotname in ax.keys():
                # AL.y_axis_to_zero(ax[plotname])
                ax[plotname].set_ylabel(plotname)
            # ax['F'].set_ylim((0,100e3))    
            fig.suptitle(rf'pCa {self.pCai(0)}, $\lambda={Lambda}$ ;  $T_\mathrm{{reset}}={T_reset}$ s, $N_\mathrm{{steps}}={Nsteps}$')
            fig.tight_layout()
        # return ktr, a_ktr


        
       
 
    def DoQSP(self, QSBasesPCA, pCa_set=4.5, fracdSL_set = 0.01, ifNormaliseTrace=False, ifPlot=False, ifPlotStates=False):
        tmax = QSBasesPCA.tmax
        n_pts = QSBasesPCA.n_pts
        n_components = QSBasesPCA.n_components
        
        pCai_old = self.pCai  # Remember to reset later!!
        def pCai(t): return pCa_set
        self.pCai = pCai

        QSTrace = np.array([])
        t = np.linspace(0, tmax, n_pts)
        for fracdSL1 in [fracdSL_set, -fracdSL_set]:
            dLambda = self.Lambda_ext * fracdSL1
            Yss0 = self.Get_ss(pCa_set)
            F0 = self.Ttotal(Yss0)
            F0_S = self.Ta_S(Yss0)
            F0_W = self.Ta_W(Yss0)
            Fa0 = F0_S + F0_W
            F0_pas = self.F1(Yss0) #+ self.F2(Yss0)
            Ysol = self.QuickStretchActiveResponse(dLambda, t)  # Ysol = None if integration not successful.                
            
            if fracdSL1 == fracdSL_set:
                self.Lambda_ext += dLambda
                Yss = self.Get_ss(pCa_set)
                Fass_fornorm = self.Ta_S(Yss) + self.Ta_W(Yss)                
                self.Lambda_ext -= dLambda 

            """
            Ysol is a 1-by-n_pts-by-10 array containing the ODE solutions for the quick lengthening, as functions of time.
            State variables are :  CaTRPN, B, S, W , Zs, Zw, Lambda, Cd, BE, UE
            """
            if not Ysol is None:
                ifSuccess = True
                F_S = self.Ta_S(Ysol)
                F_W = self.Ta_W(Ysol)
                Fa = F_S + F_W
                QSTrace = np.hstack([QSTrace, (Fa/Fa0-1)/fracdSL_set])

        if ifNormaliseTrace:
            # QSTrace /= QSTrace[QSBasesPCA.n_pts-50:QSBasesPCA.n_pts-1].mean()
            QSTrace /= (Fass_fornorm/Fa0-1)/fracdSL_set
        
        yn  = QSTrace #/ QSBasesPCA.meanPQST
        
        self.ExpResults['QSTrace'] = QSTrace
        
        Proj = np.dot(yn - QSBasesPCA.mean_, QSBasesPCA.components_.T)
        
        # print(f'Proj = {Proj}')
        for jcomp in range(len(Proj)):
            self.Features[f'QSPpc{jcomp}'] = Proj[jcomp]
        # self.ExpResults['QSP_residue'] = np.sum((np.dot( Proj, QSBasesPCA.components_)  + QSBasesPCA.mean_ 
        #                                   - QSTrace)**2 /len(QSTrace) )**0.5
        
        y_proj = np.dot( Proj, QSBasesPCA.components_)  + QSBasesPCA.mean_
        self.ExpResults['QSP_residue'] = ( np.sum( y_proj  - QSTrace)**2 /len(QSTrace) )**0.5
        
        self.Features['dip_y'] = min(y_proj[:n_pts])
        
        if ifPlot:
            fig, ax = plt.subplots(ncols=2)
            ax[0].plot(QSTrace[:n_pts], 'k--')
            ax[1].plot(QSTrace[n_pts:], 'k--')
            ax[0].plot( (np.dot( Proj, QSBasesPCA.components_[:,:n_pts])  + QSBasesPCA.mean_[:n_pts]))
            ax[1].plot( (np.dot( Proj, QSBasesPCA.components_[:,n_pts:])  + QSBasesPCA.mean_[n_pts:]))
            AL.y_axis_equalise_range(ax)

        self.pCai = pCai_old
        return Proj

    def DoQSPexp(self, tmax=0.45,  n_pts=500, pCa_set=4.5, fracdSL_set = 0.01, ifPlot=False, ifPlotStates=False, ifPlotNormalised=False):
        # tmax = QSBasesPCA.tmax
        # n_pts = QSBasesPCA.n_pts
        # n_components = QSBasesPCA.n_components
        
        pCai_old = self.pCai  # Remember to reset later!!
        def pCai(t): return pCa_set
        self.pCai = pCai

        QSTrace = np.array([])
        t = np.linspace(0, tmax, n_pts)
        for fracdSL1 in [fracdSL_set, -fracdSL_set]:
            dLambda = self.Lambda_ext * fracdSL1
            Yss0 = self.Get_ss(pCa_set)
            F0 = self.Ttotal(Yss0)
            F0_S = self.Ta_S(Yss0)
            F0_W = self.Ta_W(Yss0)
            Fa0 = F0_S + F0_W
            F0_pas = self.F1(Yss0) + self.F2(Yss0)
            Ysol = self.QuickStretchActiveResponse(dLambda, t)  # Ysol = None if integration not successful.                
            self.Lambda_ext -= dLambda

            """
            Ysol is a 1-by-n_pts-by-10 array containing the ODE solutions for the quick lengthening, as functions of time.
            State variables are :  CaTRPN, B, S, W , Zs, Zw, Lambda, Cd, BE, UE
            """
            if not Ysol is None:
                ifSuccess = True
                F_S = self.Ta_S(Ysol)
                F_W = self.Ta_W(Ysol)
                Fa = F_S + F_W
                QSTrace = np.hstack([QSTrace, (Fa/Fa0-1)/fracdSL_set])
               
        # self.ExpResults['QSP_residue'] = np.sum( (QSBasesPCA.mean_ - QSTrace)**2 /len(QSTrace) )**0.5
        
        if ifPlot:
            fig, ax = plt.subplots(ncols=2)
            ax[0].plot(QSTrace[:n_pts])
            # ax[0].plot(QSBasesPCA.mean_[:n_pts], 'k:')
            ax[1].plot(QSTrace[n_pts:])
            # ax[1].plot(QSBasesPCA.mean_[n_pts:], 'k:')
            AL.y_axis_equalise_range(ax)


        self.pCai = pCai_old
        return QSTrace


    

    def DoFpCa(self, ifPlot=False, ifSave=False, DLambda=0.0, pCai_limits=[None]*2):
        pCai_original = self.pCai
        self.Lambda_ext += DLambda     # Remember to reset below!
        if pCai_limits[0] is None:
            pCai_limits[0] = 4
        if pCai_limits[1] is None:
            pCai_limits[1] = 7
        pCai_array = np.linspace(pCai_limits[1], pCai_limits[0], 50)
        F_array = [None]*len(pCai_array)

        for ipCai, pCai1 in enumerate(pCai_array):
            self.pCai = lambda t: pCai1
            F_array[ipCai] = self.Ta(self.Get_ss())
        self.pCai = pCai_original   # Reset Cai

        # if np.diff(F_array)[-1] > max(np.diff(F_array))/10:
        #     raise Exception('FpCa saturation too incomplete!')
        # if F_array[0] > F_array[-1]/3:
        #     raise Exception('FpCa does not decay enough!')

        self.ExpResults[f'FpCa_{self.Lambda_ext:.2f}'] = {'pCai': pCai_array,
                                                          'F': F_array,
                                                          'params': {'DLambda': DLambda}}

        if ifPlot:
            fig_FpCa, ax_FpCa = plt.subplots(
                num=f'F-pCa, SL={self.SL0*self.Lambda_ext}')
            ax_FpCa.semilogx(10**-pCai_array, F_array)
            ax_FpCa.set_xlabel('Cai (M)')
            ax_FpCa.set_ylabel('F')
            ax_FpCa.set_title(f'F-pCa, SL={self.SL0*self.Lambda_ext}')

        print(f'   -done FpCa (Lambda={self.Lambda_ext:.2f})')
        self.Lambda_ext -= DLambda

        # ax_Fmax = figFpCa.add_subplot(2,3,4)
        # ax_nH = figFpCa.add_subplot(2,3,5)
        # ax_EC50 = figFpCa.add_subplot(2,3,6)
        # ax_FpCa.set_title(f'F-pCa, SL0={self.SL0}')

        # if ifPlot:
        #     bins = 10
        #     ax_Fmax.hist(Fmax_a, bins=bins, range=(0, max(Fmax_a)*1.1));
        #     ax_Fmax.set_xlabel('Fmax')
        #     ax_nH.hist(nH_a, bins=bins, range=(0, max(nH_a)*1.1)); ax_nH.set_xlabel('nH')
        #     ax_EC50.hist(EC50_a, bins=bins, range=(0, max(EC50_a)*1.1)); ax_EC50.set_xlabel('EC50')
        #     figFpCa.tight_layout()

        # Features_FpCa = {'Fmax':Fmax_a, 'nH':nH_a, 'EC50':EC50_a}
        # if ifSave:
        #     import pickle
        #     with open(f'{home}/Dropbox/Python/BHFsim/Features_FpCa.dat', 'wb') as file_features:
        #         pickle.dump([PSet, Features_FpCa], file_features)

        # return Features_FpCa

    

    def DoDynamic(self, fmin=5, fmax=100, Numf=10, ifPlot=False):

        f_list = np.logspace(np.log10(fmin), np.log10(fmax), Numf)

        Stiffness_f = [None]*len(f_list)
        DphaseTa_f = [None]*len(f_list)

        for ifreq, freq in enumerate(f_list):
            print(f'Doing f{ifreq} = {freq}')

            Tasol, Ysol, t, Stiffness, DphaseTa = self.SinResponse(
                freq, ifPlot=ifPlot)

            Stiffness_f[ifreq] = Stiffness
            DphaseTa_f[ifreq] = DphaseTa

            # if ifPlot:        axsol[0].plot(t[-pointspercycle:]/t[-1], Sin_fun(t[-pointspercycle:], SinFit[0],SinFit[1],SinFit[2]), 'k--')

            # if ifPlot:
            #     axsol[0].plot(t/t[-1], Tasol)
            #     axsol[1].plot(t/t[-1], Ysol[:,6])

        if ifPlot:
            fig, ax = plt.subplots(
                ncols=3, nrows=1, num='Dynamic experiments', figsize=(15, 7))
            Stiffness_f = np.array(Stiffness_f)
            DphaseTa_f = np.array(DphaseTa_f)
            ax[0].semilogx(f_list, Stiffness_f, '-')
            ax[1].semilogx(f_list, DphaseTa_f, '-')
            ax[2].plot(Stiffness_f * np.cos(DphaseTa_f),
                       Stiffness_f * np.sin(DphaseTa_f))
            ax[2].set_aspect('equal', adjustable='box')

    # def DoAllExperiments(self, ifPlot=False):

    #     # self.Doktr(Lambda=1.1, ifPlot=ifPlot)
    #     # self.Doktr(Lambda=1.2, ifPlot=ifPlot)

    #     self.DoFpCa(ifPlot=ifPlot, DLambda=0.0)
    #     # self.DoFpCa(ifPlot=ifPlot, DLambda=0.1)
    #     # self.DoFpCa(ifPlot=ifPlot, DLambda=-0.2)

    #     pCa_list = [4.5]
    #     # self.DoLengthening(pCa_list=pCa_list)

    #     # for jPcl in range(len(LenPcl['active'])):     # active stretching
    #     #     self.DoLengthening(jPcl, '+', 'active', ifPlot=ifPlot)
    #     #     self.DoLengthening(jPcl, '-', 'active', ifPlot=ifPlot)

    #     # for jPcl in range(len(LenPcl['passive'])):     # passive stretching
    #     #     self.DoLengthening(jPcl, '+', 'passive', ifPlot=ifPlot)
    #     #     self.DoLengthening(jPcl, '-', 'passive', ifPlot=ifPlot)

    #     # self.DoCaiStep(pCai1=7, pCai2=5, ifPlot=ifPlot)

    def QuickStretchActiveResponse(self, dLambda, t, ifResetLambda=True):
        """
        Starting from the steady state, increase Lambda by dLambda. The initial Lambda is
        given by Lambda_ext (specified previously) **before** the stretch is performed.
        Then, this Lambda_ext is **updated**.
        The initial state Y0 that is input into the ODE solver assumes that the step change occurs
        instantaneously, so that only Lambda_0 (and Zs_0 and Zw_0, which are dependent on Lambda_0)
        are altered.
        """
        self.dLambdadt_fun = self.FunZero  # =lambda t: 0
        CaTRPN_0, B_0, S_0, W_0, Zs_0, Zw_0, Lambda_0, Cd_0, BE_0, UE_0 = self.Get_ss()
        Zs_0 += self.As()*dLambda
        Zw_0 += self.Aw()*dLambda
        self.Lambda_ext = Lambda_0 + dLambda    # <----- update Lambda_ext
        Y0 = [CaTRPN_0, B_0, S_0, W_0, Zs_0, Zw_0,
              Lambda_0+dLambda, Cd_0, BE_0, UE_0]
        Ysol1, infodict = odeint(self.dYdt, Y0, t, full_output=True)
        
        if infodict['message'] != 'Integration successful.':
            return None
        # Ysol1 = solve_ivp(self.dYdt, [t[0], t[-1]], Y0, t_eval=t)
        if ifResetLambda: 
            self.Lambda_ext = Lambda_0   
        return Ysol1

    def FunZero(self, t):
        return 0.

    def QuickStretchPassiveResponse(self, dLambda, t):
        self.dLambdadt_fun = self.FunZero  # = lambda t: 0
        CaTRPN_0 = 0
        B_0 = 1
        S_0 = 0
        W_0 = 0
        Zs_0 = 0
        Zw_0 = 0
        Lambda_0 = self.Lambda_ext
        Cd_0 = Lambda_0 - 1
        Zs_0 = 0
        Zw_0 = 0
        BE_0 = 0
        UE_0 = 0
        self.Lambda_ext = Lambda_0 + dLambda
        Y0 = [CaTRPN_0, B_0, S_0, W_0, Zs_0, Zw_0,
              Lambda_0+dLambda, Cd_0, BE_0, UE_0]
        Ysol1 = odeint(self.dYdt_pas, Y0, t)
        # Ysol1 = solve_ivp(self.dYdt, [t[0], t[-1]], Y0, t_eval=t)
        self.Lambda_ext = Lambda_0
        return Ysol1

    def SinResponse(self, freq, numcycles=10, pointspercycle=30, dLambda_amplitude=0.0001, ifPlot=False):

        self.dLambdadt_fun = lambda t: \
            dLambda_amplitude * np.cos(2*np.pi*freq*t) * 2*np.pi*freq

        t = np.linspace(0, numcycles/freq, numcycles*pointspercycle)
        Y_ss0 = self.Get_ss()
        Ysol = odeint(self.dYdt, Y_ss0, t)
        Tasol = self.Ta(Ysol)  #self.Ttotal(Ysol)    #

        def Sin_fun(t, *a):
            return a[0]*np.sin(2*np.pi*freq*(t + a[1])) + a[2]
        SinFit, cov = curve_fit(Sin_fun,
                                t[-pointspercycle:], Tasol[-pointspercycle:],
                                p0=(
                                    (max(Tasol[-pointspercycle:]) -
                                     min(Tasol[-pointspercycle:]))/2,
                                    1/freq/4 -
                                    np.argmax(
                                        Tasol[-pointspercycle:])/pointspercycle/freq,
                                    np.mean(Tasol[-pointspercycle:])))

        Stiffness = SinFit[0]/dLambda_amplitude
        DphaseTa = SinFit[1]*2*np.pi*freq
        if DphaseTa < 0:
            DphaseTa += 2*np.pi
        elif DphaseTa > 2*np.pi:
            DphaseTa -= 2*np.pi

        if ifPlot:
            fig_sol, ax_sol = plt.subplots(nrows=2)
            ax_sol[0].plot(t, Tasol, '.-')
            ax_sol[0].plot(t, Sin_fun(t, *SinFit), 'k--')
            ax_sol[0].set_ylabel('Ta')
            ax_sol[1].plot(t, Ysol[:, 6])
            ax_sol[1].set_ylabel('Lambda')
            fig_sol.suptitle(f'f = {freq}')

        return Tasol, Ysol, t, Stiffness, DphaseTa

    # %% Extract features

    def Make_QSP_trace(self, WhichpCa=None, WhichfracdSL=None, n_pts=501, tmax=0.5, ifExclude0=True, ifPlot=False, ifSave=True):
        assert WhichpCa is not None and WhichfracdSL is not None, 'Must specify WhichpCa and WhichfracdSL!'
        if ifPlot:
            fig = plt.figure()
            gs = fig.add_gridspec(nrows=4, ncols=4)
            ax = fig.add_subplot(gs[:-1, 2:])
            # ax_mask = fig.add_subplot(gs[-1:, 2:])
            ax_raw = fig.add_subplot(gs[:,1])
        
        t = np.linspace(0, tmax, n_pts)
        Y = []
        for pCa1 in WhichpCa:
            for fracdSL1 in WhichfracdSL:
                # print(f'   pCa {pCa1}, fracdSL {fracdSL1}')
                Tag1 = f'LP{pCa1:.1f}{fracdSL1:+.2f}'
                # print(f'     {Tag1}')
                assert Tag1 in self.ExpResults.keys() and self.QSP_t[-1] == tmax  and len(self.QSP_t) == n_pts, f'Need to run experiment  {Tag1}'
                Result = self.ExpResults[Tag1]
                if Result is None:
                    y = np.array([None]*n_pts)
                else:
                    y = (Result['Fa']/Result['Fa0'] - 1) / np.abs(fracdSL1)
                Y += list(y)
                if ifPlot:
                    ax_raw.plot(y)
        if ifPlot:
            ax.plot(Y) 
            ax.legend(loc='upper left')
            fig.tight_layout()
            
        if ifSave:
            self.Features['QSP'] = Y
        return Y
        
    def GetFeat_QSPproj(self, QSPpca, ifSave=False):
        Trace = self.Make_QSP_trace(WhichpCa=QSPpca['pCa_list'], WhichfracdSL=QSPpca['fracdSL_list'], n_pts=QSPpca['n_pts'], tmax=QSPpca['tmax'], ifPlot=False, ifSave=ifSave)
        for j in range(len(QSPpca['components'])):
            if not None in Trace:
                self.Features[f'QSP_{j}'] = np.dot(Trace - QSPpca['mean'], QSPpca['components'][j])
            else:
                self.Features[f'QSP_{j}'] = None
        
    def GetFeat_ktr(self, Lambda=1.1, ifPlot=False):
        Tag = f'ktr_{Lambda:.2f}'
        assert Tag in self.ExpResults.keys(), '*** ktr experiments not yet performed?'
        from scipy.optimize import curve_fit
        self.Lambda_ext = Lambda
        
        
        F = self.ExpResults[Tag]['F']# ; F -= F[0]
        t = self.ExpResults[Tag]['t']
        try:
            Fss = F[-1] # self.Ta_ss() + self.Tp_ss();
            def FitFn(x, c): return (Fss-F[0])*(1-np.exp(-c*x)) + F[0]
            p0 = [next(1/t1 for jt1, t1 in enumerate(t) if (F[-1]-F[jt1])<(F[-1]-F[0])/np.e   )]#, F[0]]
            # print(p0)
            Fitval, cov = curve_fit(FitFn, t, F,  p0=p0)
    
            # Return the decay constant
            self.Features[f'ktr_{Lambda:.2f}'] = Fitval[0]
            if ifPlot:
                fig, ax =plt.subplots()
                ax.plot(t, F)
                ax.plot(t, FitFn(t, *Fitval), 'k--')
        except:
            self.Features[f'ktr_{Lambda:.2f}'] = None
        

    def GetFeat_FpCa(self, Lambda=1.1):
        assert f'FpCa_{Lambda:.2f}' in self.ExpResults.keys(
        ), '*** FpCa experiments not yet performed?'
        from scipy.optimize import curve_fit

        F_array = self.ExpResults[f'FpCa_{Lambda:.2f}']['F']
        pCai_array = self.ExpResults[f'FpCa_{Lambda:.2f}']['pCai']
        jNotNan = [j for j, y in enumerate(F_array) if y == y]
        HillParams, cov = curve_fit(HillFn,
                                    [10**-pCai_array[j] for j in jNotNan],
                                    [F_array[j] for j in jNotNan],
                                    p0=[F_array[-1], 1,
                                        next(10**-pca for ipca, pca in enumerate(pCai_array) if F_array[ipca] > F_array[-1]/2)])  # 10**-7])

        self.Features[f'Fmax_{Lambda:.2f}'] = HillParams[0]
        self.Features[f'nH_{Lambda:.2f}'] = HillParams[1]
        self.Features[f'pEC50_{Lambda:.2f}'] = -np.log10(HillParams[2])

    def GetFeat_FpCa_cf(self, Lambda=1.1, ifPrint=False):
        from scipy.optimize import minimize
        
        Lambda_initial = self.Lambda_ext    # to reset later
        self.Lambda_ext = Lambda
        
        # Calculate Ta_ss at any pCai guaranteed to be at saturation level.
        # Fmax = self.Ta_ss(pCai=4)
        # pCa50fit = minimize(lambda x: (self.Ta_ss(x) - Fmax/2)**2, [5]).x[0]
        Fmax_active = self.Ta_ss(pCai=3)
        pCa50fit = minimize(lambda x: (self.Ta_ss(x) -Fmax_active/2)**2, [5.], method='Nelder-Mead').x[0]

        dx = 0.05
        def dFdx(x): return (self.Ta_ss(x+dx)-self.Ta_ss(x)) / \
            Fmax_active / dx * -np.log10(np.e)
        nH = 4 * dFdx(pCa50fit)

        if ifPrint:
            print(f'Fmax={Fmax_active}')
            print(f'pCa50fit={pCa50fit}')
            print(f'nH={nH}')

        self.Lambda_ext = Lambda_initial   # reset initial value
        return Fmax_active, pCa50fit, nH

    def GetFeat_DeltaFpCa(self, Lambda1=1.1, Lambda2=1.2):
        assert f'Fmax_{Lambda2:.2f}' in self.Features.keys(
        ) and f'Fmax_{Lambda1:.2f}' in self.Features.keys(), '*** FpCa experiments not yet performed?'

        DeltaFmax = self.Features[f'Fmax_{Lambda2:.2f}'] / \
            self.Features[f'Fmax_{Lambda1:.2f}']
        DeltanH = self.Features[f'nH_{Lambda2:.2f}'] - \
            self.Features[f'nH_{Lambda1:.2f}']
        DeltapEC50 = self.Features[f'pEC50_{Lambda2:.2f}'] - \
            self.Features[f'pEC50_{Lambda1:.2f}']

        self.Features[f'DeltaFmax_{Lambda1:.2f}_{Lambda2:.2f}'] = DeltaFmax
        self.Features[f'DeltanH_{Lambda1:.2f}_{Lambda2:.2f}'] = DeltanH
        self.Features[f'DeltapEC50_{Lambda1:.2f}_{Lambda2:.2f}'] = DeltapEC50

    # def GetFeat_Lengthening(self, LenBasisPCA, ifPlot=False, n_pcaTruncate=None):
    #     assert not LenBasisPCA is None, 'Provide LenBasisPCA !'
    #     # Need this to match data time points with PCA basis.
    #     from scipy.interpolate import interp1d
    #     import re

    #     if n_pcaTruncate is None:
    #         n_pcaTruncate = len(LenBasisPCA.components_)
    #     Y = []
    #     pCa_list = []
    #     for Tag1 in list(self.ExpResults.keys()):
    #         # print(Tag1)
    #         if not 'LP' in Tag1:
    #             continue
    #         re_result = re.search(r'LP([^+-]*)(.*)', Tag1).groups()
    #         pCa1 = float(re_result[0])
    #         if not pCa1 in pCa_list:
    #             pCa_list += [pCa1]
    #         fracdSL1 = float(re_result[1])
    #         # Take experiment data and normalise them as per PCA
    #         Y += [[pCa1, fracdSL1, self.ExpResults[Tag1]['F0']] +
    #               list(self.ExpResults[Tag1]['F'] / self.ExpResults[Tag1]['F0'] - 1)]

    #     DF = pd.DataFrame(data=Y, columns=[
    #                       'pCa', 'fracdSL', 'F0'] + list(t)).set_index(['pCa', 'fracdSL'])

    #     # Interpolate experiment data to match PCA basis points.
    #     Y_interp = interp1d(list(DF.columns[1:]), DF.to_numpy()[:, 1:], kind='cubic')
    #     Y_projection = (Y_interp(list(LenBasisPCA.DF.columns)))  @ LenBasisPCA.components_.T
    #     # + self.MetaData.loc[ii1]['Fref'].mean()    # + LenBasisPCA.mean_
    #     Y_approx = (Y_projection[:, :n_pcaTruncate] @ LenBasisPCA.components_[
    #                 :n_pcaTruncate, :] + 1.).T * DF.to_numpy()[:, 0]
    #     DFpca = pd.DataFrame(data=Y_projection, index=DF.index)

    #     def CoeffFitFn(x, a1, a2): return a1*x + a2*x**2
    #     Coeffs = []
    #     for jcomp in range(n_pcaTruncate):
    #         for jpCa, pCa1 in enumerate(pCa_list):
    #             xx = fracdSL_list
    #             yy = [DFpca.loc[pCa1, fracdSL1][jcomp]
    #                   for fracdSL1 in fracdSL_list]
    #             Fit = scipy.optimize.curve_fit(CoeffFitFn, xx, yy, p0=(0., 0.))
    #             Coeffs += [[jcomp, pCa1] + list(Fit[0])]
    #     Coeffs = pd.DataFrame(data=Coeffs, columns=[
    #                           'comp', 'pCa', 'a1', 'a2']).set_index(['comp', 'pCa'])

    #     if ifPlot:
    #         fig_data, ax_data = plt.subplots()
    #         ax_data.plot(
    #             t, (DF.to_numpy()[:, 1:].T + 1.) * DF.to_numpy()[:, 0])
    #         ax_data.set_prop_cycle(None)
    #         t_PCA = list(LenBasisPCA.DF.columns)
    #         ax_data.plot(t_PCA, Y_approx, ':')

    #         fig_proj, ax_proj = plt.subplots(
    #             nrows=n_pcaTruncate, ncols=len(pCa_list), figsize=(20, 10))
    #         for jcomp in range(n_pcaTruncate):
    #             for jpCa, pCa1 in enumerate(pCa_list):
    #                 y = [DFpca.loc[pCa1, fracdSL1].to_numpy()[jcomp]
    #                      for fracdSL1 in fracdSL_list]
    #                 ax_proj[jcomp, jpCa].plot(fracdSL_list, y, 'o')
    #                 ax_proj[jcomp, jpCa].plot(fracdSL_list, CoeffFitFn(np.array(fracdSL_list),
    #                                                                    Coeffs.loc[jcomp,
    #                                                                               pCa1]['a1'],
    #                                                                    Coeffs.loc[jcomp, pCa1]['a2']), 'k--')
    #                 if jcomp == 0:
    #                     ax_proj[jcomp, jpCa].set_title(f'pCa {pCa1}')
    #                 if jpCa == 0:
    #                     ax_proj[jcomp, jpCa].set_ylabel(
    #                         f'pca component {jcomp}')
    #             AL.MatchAxes(ax_proj[jcomp])
    #         fig_proj.tight_layout()

    #         fig_coeffs, ax_coeffs = plt.subplots(
    #             nrows=n_pcaTruncate, ncols=2, figsize=(6, 12))
    #         for jcomp in range(n_pcaTruncate):
    #             ax_coeffs[jcomp, 0].plot(
    #                 pCa_list, [Coeffs.loc[jcomp, pCa1]['a1'] for pCa1 in pCa_list], '.-')
    #             ax_coeffs[jcomp, 1].plot(
    #                 pCa_list, [Coeffs.loc[jcomp, pCa1]['a2'] for pCa1 in pCa_list], '.-')
    #             ax_coeffs[jcomp, 0].invert_xaxis()
    #             ax_coeffs[jcomp, 1].invert_xaxis()
    #             ax_coeffs[jcomp, 0].set_ylabel(f'comp {jcomp}')
    #         ax_coeffs[0, 0].set_title('a1')
    #         ax_coeffs[0, 1].set_title('a2')
    #         ax_coeffs[-1, 0].set_xlabel('pCa')
    #         ax_coeffs[-1, 1].set_xlabel('pCa')
    #         fig_coeffs.suptitle('Lewalle2026')
    #         fig_coeffs.tight_layout()

    #     for idx in DFpca.index:
    #         pCa1 = idx[0]
    #         fracdSL1 = idx[1]
    #         for jcomp in range(n_pcaTruncate):
    #             self.Features[f'LP{pCa1:.1f}{fracdSL1:+.2f}_{jcomp}'] = DFpca.loc[pCa1, fracdSL1][jcomp]
    #     return DFpca

    def GetFeat_phenVec(self, LenBasisPCA, phvec_key, EMPCA, n_pcaTruncate=None, ifNormalise=True, ifPlot=False):

        if n_pcaTruncate is None:
            n_pcaTruncate = len(LenBasisPCA.components_)

        phvec = []
        mask = []
        for key1 in phvec_key:
            if f'LP{key1["pCa"]:.1f}{key1["fracdSL"]:+.2f}_{key1["jcomp"]}' in self.Features.keys():  
                mask += [1]            
                phvec += [self.Features[f'LP{key1["pCa"]:.1f}{key1["fracdSL"]:+.2f}_{key1["jcomp"]}']]
            else:
                mask += [0]
                phvec += [0]
        
        # Project phenVec on EMPCA basis.
        self.Features['phenVec'] = [phvec @ EMPCA.eigvec[jcomp] for jcomp in range(EMPCA.nvec)]
        
        if ifPlot:
            fig, ax = plt.subplots()
            ax.plot(phvec, 'k.-', label='original')
            for jcomp in range(EMPCA.nvec):
                ax.plot(self.Features['phenVec'][jcomp] * EMPCA.eigvec[jcomp], label=f'{jcomp}')
            ax.plot( np.array(self.Features['phenVec']) @ EMPCA.eigvec, 'r:'  , label='reconstructed' ) 
            ax.legend(loc='upper right')
            
                    
        return self.Features['phenVec']

        # DFpca = self.GetFeat_Lengthening(LenBasisPCA, ifPlot=False, n_pcaTruncate=n_pcaTruncate)

        # # Generate Proj1 in the same format as in KY:LenDataDir_class.Get_phenVec
        # Proj1 = []
        # for pCa1 in pCa_list:
        #     projections = DFpca.loc[pCa1]
        #     NewRow = pd.DataFrame([[0.00, 0., 0.,0.,0.,0.,0., 0.]], columns=['fracdSL']+list(range(7))).set_index(['fracdSL'])
        #     projections %%%%%%%%%%%%%%
        #     Proj1 += [[pCa1] + [.to_numpy().tolist()] ]
        # Proj1 = pd.DataFrame(data=Proj1, columns=['pCa', 'projections'])
        # Proj1 = Proj1.set_index('pCa')

        # phvec = []
        # for jcomp in range(n_pcaTruncate):
        #     for jpCa, pCa1 in enumerate(pCa_list):
        #         for jfracdSL, fracdSL1 in enumerate(fracdSL_list):
        #             if ifNormalise:
        #                 facnorm = np.sqrt(LenBasisPCA.explained_variance_[jcomp])
        #             else:
        #                 facnorm = 1.
        #             if pCa1 in [idx for idx in Proj1.index]:
        #                 phvec += [Proj1.loc[pCa1].to_numpy().mean()[jfracdSL,jcomp] / facnorm]
        #             else:
        #                 phvec += [None]

        # if ifPlot:
        #     fig, ax_vec = plt.subplots()
        #     ax_vec.plot(phvec, '.-')
        #     fig.suptitle(f'Lewalle2026 prediction')

        # return phvec

    # def GetFeat_Lengthening(self, jPcl, PoM):
    #     Tag = f'aLP{jPcl}{PoM}'
    #     self.Features[Tag + '_y0'] = self.ExpResults[Tag]['Fa0']
    #     y_ = self.ExpResults[Tag]['Fa'] / self.ExpResults[Tag]['Fa0']  - 1
    #     for n in range(len(LenBasisPCA.components_)):
    #         self.Features[Tag + f'_n{n}'] = np.dot(y_ , LenBasisPCA.components_[n])

    def GetFeat_CaiStep(self, pCai1=4, pCai2=4):
        Tag = f'CaiStep_{pCai1:.2f}_{pCai2:.2f}'
        F = self.ExpResults[Tag]['F']
        t = self.ExpResults[Tag]['t']
        self.Features[f'dFCaiStep_{pCai1:.2f}_{pCai2:.2f}'] = F[-1]-F[0]
        self.Features[f'tCaiStep_{pCai1:.2f}_{pCai2:.2f}'] = next(
            t[i1] for i1, F1 in enumerate(F) if (F1-F[0])/(F[-1]-F[0]) > 0.5)

    def GetFeat_MCMC(self, SLlo=1.9, SLhi=2.2, QSBasesPCA=None, ifPlot=False, AxtoPlot=None):
        #### Initialise output structure
        result = {SL: {Feat1: None for Feat1 in ['Fmax', 'pCa50', 'nH'] +  [f'QSPpc{j}' for j in range(QSBasesPCA.n_components)  ]}  for SL in [SLlo, SLhi]}
        
        #### Do experiments        
        for SL in [SLlo, SLhi]:
            Lambda = SL/self.SL0
            Fmax, pCa50, nH = self.GetFeat_FpCa_cf(Lambda=Lambda)
            result[SL]['Fmax'] = Fmax
            result[SL]['pCa50'] = pCa50
            result[SL]['nH'] = nH        
            self.DoQSP(QSBasesPCA, pCa_set=4.0, fracdSL_set=0.01)
            for j in range(QSBasesPCA.n_components):
                result[SL][f'QSPpc{j}'] = self.Features[f'QSPpc{j}']
                
        #### Plot results
        # if ifPlot:
        #     if AxtoPlot is None:
        #         fig, AxtoPlot = MakePhenFig(QSBasesPCA.n_components)
        #     for Feat1 in result[SLlo].keys():
        #         y = [result[SL][Feat1] for SL in [SLlo, SLhi]]
        #         AxtoPlot[Feat1].plot([SLlo, SLhi], y, '.:')
        return result
    
    # %% Display

    def Plot_ktr(self, Lambda=1.0, ax=None):
        if ax is None:
            fig, ax = plt.subplots()
        ax.plot(self.ExpResults[f'ktr_{Lambda:.2f}']['t'], self.ExpResults[f'ktr_{Lambda:.2f}']['t'])
        
    def Plot_FpCa(self, WhichPlot='ExpResults', Lambda=1.1, ax=None, Emulators=None, TargetParams=None):
        assert WhichPlot in ['ExpResults', 'Features', 'emulated']

        if type(ax) == type(None):
            fig, ax = plt.subplots()

        pCai = self.ExpResults[f'FpCa_{Lambda:.2f}']['pCai']
        if WhichPlot == 'ExpResults':
            ax.semilogx(10**-pCai, self.ExpResults[f'FpCa_{Lambda:.2f}']['F'])
        elif WhichPlot == 'Features':
            Features_FpCa = self.Features
            ax.semilogx(10**-pCai, HillFn(10**-pCai, Features_FpCa[f'Fmax_{Lambda:.2f}'], Features_FpCa[f'nH_{Lambda:.2f}'], 10**-Features_FpCa[f'pEC50_{Lambda:.2f}']),
                        'k--')
        elif WhichPlot == 'emulated':
            Fmax_emul, err = Emulators[f'Fmax_{Lambda:.2f}'].predict(
                [self.PSet[TargetParams].to_numpy()])
            nH_emul, err = Emulators[f'nH_{Lambda:.2f}'].predict(
                [self.PSet[TargetParams].to_numpy()])
            pEC50_emul, err = Emulators[f'pEC50_{Lambda:.2f}'].predict(
                [self.PSet[TargetParams].to_numpy()])
            Features_FpCa = {f'Fmax_{Lambda:.2f}': Fmax_emul,
                             f'nH_{Lambda:.2f}': nH_emul, f'pEC50_{Lambda:.2f}': pEC50_emul}
            ax.semilogx(10**-pCai, HillFn(10**-pCai, Features_FpCa[f'Fmax_{Lambda:.2f}'], Features_FpCa[f'nH_{Lambda:.2f}'], 10**-Features_FpCa[f'pEC50_{Lambda:.2f}']),
                        'r:')

    # def LengtheningFromFeatures(self, aLPx_y0=1., aLPx_n=[]):
    #     y = LenBasisPCA.mean_.copy()
    #     for ja, a1 in enumerate(aLPx_n):
    #         y += a1 * LenBasisPCA.components_[ja]
    #     return (y + 1) * aLPx_y0

    # def Plot_Lengthening(self, WhichPlot='ExpResults', jPcl=0, PoM='+', Emulators=None, TargetParams=AllParams, ax=None):
    #     assert WhichPlot in ['ExpResults', 'Features', 'emulated']
    #     if type(ax) == type(None):
    #         fig, ax = plt.subplots()
    #     Tag = f'aLP{jPcl}{PoM}'

    #     if WhichPlot == 'ExpResults':
    #         F = self.ExpResults[Tag]['Fa']
    #         F0 = self.ExpResults[Tag]['Fa0']
    #         # ax.plot(np.append( [-t[-1]/20, 0], t), np.append([F0, F0], F))
    #         ax.plot(np.append([-t[-1]/20, 0], t), np.append([F0, F0], F))

    #     if WhichPlot == 'Features':
    #         Features_Lengthening = self.Features
    #         F0 = Features_Lengthening[Tag+'_y0']
    #         aLPx_n = [Features_Lengthening[Tag+f'_n{n}']
    #                   for n in range(len(LenBasisPCA.components_))]
    #         F = self.LengtheningFromFeatures(F0, aLPx_n)
    #         ax.plot(np.append([-t[-1]/20, 0], t),
    #                 np.append([F0, F0], F), 'k--')

    #     if WhichPlot == 'emulated':
    #         Features_Lengthening = {}
    #         F0, err = Emulators[Tag +
    #                             '_y0'].predict([self.PSet[TargetParams].to_numpy()])
    #         Features_Lengthening[Tag+'_y0'] = F0
    #         aLPx_n = []
    #         for n in range(len(LenBasisPCA.components_)):
    #             aLPx_n1, err = Emulators[Tag+f'_n{n}'].predict(
    #                 [self.PSet[TargetParams].to_numpy()])
    #             aLPx_n += [aLPx_n1]
    #         F = self.LengtheningFromFeatures(F0, aLPx_n)
    #         ax.plot(np.append([-t[-1]/20, 0], t), np.append([F0, F0], F), 'r:')

    def ShowExp_FpCa(self, Lambda=1.10, Emulators={}, TargetParams=[]):
        fig, ax = plt.subplots()
        self.Plot_FpCa('ExpResults', Lambda, ax)
        self.Plot_FpCa('Features', Lambda, ax)
        self.Plot_FpCa('emulated', Lambda, ax, Emulators, TargetParams)
        
    
    def ShowExperiments(self, Region=None, YnPCA=None, Model_ref=None):
        """ 
        Plot FpCa and QSP predictions alongside the KY data. Also plot ktr and Vmax predictions.
        To plot an additional set of results for comparison (i.e., for comparison with a baseline model), 
        specify that model as Model_ref.
        """
        from KY import GetPhen
        
        #### Get KY data
        if YnPCA is None: 
            with open(f'AL_20240918_KY_YnPCA.pkl', 'rb') as fp: 
                (idx_all, YnPCA) = pickle.load(fp)
        # PhenDF = GetPhen(ifDoFpCa=True, ifDoQSP=True, ifPlot=False, ifEnd45=False, QSBasesPCA=QSBasesPCA, DataRootDir=f'{home}/Dropbox/Kings_UKY_Alex_Steve/')
        # PhenDF.to_pickle(f'{home}/Dropbox/Python/BHFsim/LMM_PhenDF_20250116.pkl')
        PhenDF = pd.read_pickle(f'LMM_PhenDF_20250116.pkl')
        PhenDF = PhenDF.loc[[idx1 for idx1 in PhenDF.index if not (pd.isna(PhenDF.loc[idx1]).any())]]
        PhenDF.sort_index(inplace=True)
        
        with open(f'20241128parallel_withweights_normtrace_fig_lmm.pkl', 'rb') as fp: _, lmm_fit, PhenMeans, PhenCovs = pickle.load(fp)
        
        WhichPhen = ['Famax', 'nH', 'pCa50', 'Fmin']  
        Means = {Phen1: PhenDF[Phen1].mean() for Phen1 in WhichPhen}
        Stds  = {Phen1: PhenDF[Phen1].std()  for Phen1 in WhichPhen}
        meanSL = np.mean(PhenDF['SL'])
        
        ncols = min((3, int(np.ceil(np.sqrt(len(WhichPhen))))))
        nrows = int(np.ceil(len(WhichPhen)/ncols))
        fig = plt.figure(figsize=(9,12))#figsize=(6.*ncols, 4*nrows))#, layout='constrained')
        
        ax = {feat1: fig.add_subplot(4,2,j+1) for j, feat1 in enumerate(WhichPhen)}
        ax['QS_time'] = fig.add_subplot(4,2,5)
        ax['QS_comp'] = fig.add_subplot(4,2,7)
        ax['ktr'] = fig.add_subplot(4,2,6)
        ax['Vmax'] = fig.add_subplot(4,2,8)
        MyColor = {'LA': 'g', 'LV': 'b', }
        fig.suptitle(f'Region {Region}')
        MyMarkers = AL.AssignMarkers(list(PhenDF.index.unique(level='Patient')))                
                
        SL_list = [1.92, 2.22]        
        temp = [self.GetFeat_FpCa_cf(Lambda=SL1/self.SL0) for SL1 in SL_list]
        Predict1 = {'Famax' : [temp[jSL][0]/1000 for jSL in [0,1]],
                    'pCa50': [temp[jSL][1]      for jSL in [0,1]],
                    'nH'    : [temp[jSL][2]      for jSL in [0,1]],
                    'Fmin'  : [self.Tp_ss_lin(Lambda=SL1/self.SL0)/1000 for SL1 in SL_list]}
        
        if not Model_ref is None:
            temp = [Model_ref.GetFeat_FpCa_cf(Lambda=SL1/Model_ref.SL0) for SL1 in SL_list]
            Predict_ref = {'Famax' : [temp[jSL][0]/1000 for jSL in [0,1]],
                        'pCa50': [temp[jSL][1]      for jSL in [0,1]],
                        'nH'    : [temp[jSL][2]      for jSL in [0,1]],
                        'Fmin'  : [Model_ref.Tp_ss_lin(Lambda=SL1/Model_ref.SL0)/1000 for SL1 in SL_list]}

        print('Doing LDA features')    
        for feat1 in WhichPhen:
            #### Patient data
            for patient1 in PhenDF.loc[Region].index.unique(level=0):
                df = PhenDF.loc[Region, patient1]
                mean_short = df.loc[df['SL'] < 2.05].drop('Experimenter', axis=1).mean()
                mean_long  = df.loc[df['SL'] > 2.05].drop('Experimenter', axis=1).mean()
                means = pd.concat((mean_short, mean_long), axis=1).T
                ax[feat1].plot( df['SL'] , df[feat1], ':', 
                                marker=MyMarkers[patient1], color=MyColor[Region], alpha=0.2)
                ax[feat1].plot( means['SL'], means[feat1],  
                                marker=MyMarkers[patient1], label=patient1+f' ({Region[:2]})', color=MyColor[Region])
            ax[feat1].set_ylabel(feat1)
            ax[feat1].set_xlabel(r'SL /$\mu$m')
            
            #### LMM fits
            SL_lim = np.array([min(PhenDF['SL']), max(PhenDF['SL'])]) + np.array([-0.1, 0.1])
            ax[feat1].plot( SL_lim , 
                           lmm_fit.predict(pd.DataFrame({'SL': SL_lim, 'Region':[Region]*2, 'yname': [feat1]*2})) * Stds[feat1] + Means[feat1], 
                           MyColor[Region]+'--',   linewidth = 2, alpha = 0.5, label=f'LMM regressions ({Region})')
            
            xx = np.linspace(SL_lim[0], SL_lim[1], 30) 
            yy = np.vstack(
                [PhenMeans[Region][feat1+'_c'] + np.sqrt(PhenCovs[Region].loc[feat1+'_c', feat1+'_c']) + (xx-meanSL) * (PhenMeans[Region][feat1+'_ddSL'] + np.sqrt(PhenCovs[Region].loc[feat1+'_ddSL', feat1+'_ddSL'])),
                PhenMeans[Region][feat1+'_c'] + np.sqrt(PhenCovs[Region].loc[feat1+'_c', feat1+'_c']) + (xx-meanSL) * (PhenMeans[Region][feat1+'_ddSL'] - np.sqrt(PhenCovs[Region].loc[feat1+'_ddSL', feat1+'_ddSL'])),
                PhenMeans[Region][feat1+'_c'] - np.sqrt(PhenCovs[Region].loc[feat1+'_c', feat1+'_c']) + (xx-meanSL) * (PhenMeans[Region][feat1+'_ddSL'] + np.sqrt(PhenCovs[Region].loc[feat1+'_ddSL', feat1+'_ddSL'])),
                PhenMeans[Region][feat1+'_c'] - np.sqrt(PhenCovs[Region].loc[feat1+'_c', feat1+'_c']) + (xx-meanSL) * (PhenMeans[Region][feat1+'_ddSL'] - np.sqrt(PhenCovs[Region].loc[feat1+'_ddSL', feat1+'_ddSL'])) ])
            ax[feat1].fill_between(xx, 
                                   np.min(yy, axis=0), 
                                   np.max(yy, axis=0), color='k', alpha=0.3, 
                                   label=r'$\pm$ std')                                                                                                                 
           
            #### Plot model predictions
            ax[feat1].plot(SL_list, Predict1[feat1], 'ro-')
            
            if not Model_ref is None:
                ax[feat1].plot(SL_list, Predict_ref[feat1], 'rx:')
            
            ax[feat1].set_xticks([1.9, 2.2])
            ax[feat1].set_xticklabels(['1.9', '2.2'])
            # print(lmm_fit.summary())
            
        #### QS 
        print('Doing QS')
        with open(f'AL_20240918_KY_Yn.pkl', 'rb') as fp: 
            (idx_all, KY_Yn) = pickle.load(fp)
        y = np.mean(np.vstack([trace1 for jtrace, trace1 in enumerate(KY_Yn) if idx_all[jtrace][0] == Region]), axis=0)
        y_std = np.std(np.vstack([trace1 for jtrace, trace1 in enumerate(KY_Yn) if idx_all[jtrace][0] == Region]), axis=0)
        n_pts = 500
        tmax = 0.45
        SL_set = 1.9
        pCa_set = 4.5
        fracdSL_set = 0.01
        n_components_for_ErrScore = 7
        t1 = np.linspace(0, tmax, n_pts)

        #### PCj histograms for KY data (LA, LV)
        Proj_all = np.dot( (KY_Yn - YnPCA.mean_), YnPCA.components_.T)    
        meanPC=[None]*n_components_for_ErrScore; stdPC=[None]*n_components_for_ErrScore
        for jcomp in range(n_components_for_ErrScore):            
            yy = [Proj_all[j, jcomp] for j in range(len(Proj_all)) 
                  if idx_all[j][0] == Region]              
            meanPC[jcomp] = np.mean(yy)
            stdPC[jcomp]  = np.std(yy)

        
        ax['QS_time'].plot(t1, y[:n_pts], color=MyColor[Region], label='mean trace (experimental)')
        ax['QS_time'].plot(t1 + tmax, y[n_pts:], color=MyColor[Region])
        ax['QS_time'].fill_between(t1, (y+y_std)[:n_pts], (y-y_std)[:n_pts], color=MyColor[Region], alpha=0.3, label=r'$\pm$ std')
        ax['QS_time'].fill_between(t1+tmax, (y+y_std)[n_pts:], (y-y_std)[n_pts:], color=MyColor[Region], alpha=0.3)    
        ax['QS_comp'].errorbar(np.array(range(n_components_for_ErrScore))+1, meanPC[:n_components_for_ErrScore], stdPC[:n_components_for_ErrScore], 
                                      marker='_', ecolor=MyColor[Region], markeredgecolor=MyColor[Region], linestyle='', 
                                      label=r'experimental ($\pm$ std)')
        
        self.Lambda_ext = SL_set/self.SL0
        self.pCai = lambda t: pCa_set
        self.DoQSP(YnPCA, fracdSL_set=fracdSL_set, ifNormaliseTrace=True)
        # ax['QS_time'].plot(t1, self.ExpResults['QSTrace'][:n_pts], 'r:', label='test Model')
        # ax['QS_time'].plot(t1+tmax, self.ExpResults['QSTrace'][n_pts:], 'r:')
        
        QSP_coefficients = np.array([self.Features[f'QSPpc{j}'] for j in range(n_components_for_ErrScore)])
        ax['QS_time'].plot(t1,      (YnPCA.mean_ + np.dot( QSP_coefficients  , 
                                                        YnPCA.components_[:n_components_for_ErrScore]) )[:n_pts], 'r',)
        ax['QS_time'].plot(t1+tmax, (YnPCA.mean_ + np.dot( QSP_coefficients  , 
                                                        YnPCA.components_[:n_components_for_ErrScore]) )[n_pts:], 'r',)
        
        ax['QS_comp'].plot(np.array(range(n_components_for_ErrScore))+1,
                                  [self.Features[f'QSPpc{j}'] for j in range(n_components_for_ErrScore)], 
                                  'ro', markerfacecolor='none', label='test model')
        
        
        ax['QS_time'].plot(t1,      self.ExpResults['QSTrace'][:n_pts], 'k:')
        ax['QS_time'].plot(t1+tmax, self.ExpResults['QSTrace'][n_pts:], 'k:')
        
        if not Model_ref is None:
            Model_ref.Lambda_ext = SL_set/Model_ref.SL0
            Model_ref.pCai = lambda t: pCa_set
            Model_ref.DoQSP(YnPCA, fracdSL_set=fracdSL_set, ifNormaliseTrace=True)
            ax['QS_time'].plot(t1, Model_ref.ExpResults['QSTrace'][:n_pts], 'r:', label='ref Model')
            ax['QS_time'].plot(t1+tmax, Model_ref.ExpResults['QSTrace'][n_pts:], 'r:')
            ax['QS_comp'].plot(np.array(range(n_components_for_ErrScore))+1,
                                      [Model_ref.Features[f'QSPpc{j}'] for j in range(n_components_for_ErrScore)], 
                                      'rx', markerfacecolor='none', label='ref')
        
        ax['QS_time'].set_xlabel('time /s')
        ax['QS_comp'].set_xlabel('component')
        ax['QS_comp'].legend(loc=0)
        #### ktr
        print('Doing ktr')
        SL = 2.2
        pCai = 4.5
        T_reset = 0.02
        T_restretch = 0.001
         
        Lambda = SL / self.SL0
        self.pCai = lambda t: pCai
        self.Doktr_Ken2(Lambda=Lambda, Nsteps=500, T_reset=T_reset, T_restretch=T_restretch, ifKeepData=True)        
        ExpResults = self.ExpResults[f'ktrKen_Lambda{Lambda:.2f}_pCa{pCai:.1f}']
        ax['ktr'].plot(np.hstack(ExpResults['t']), np.hstack(ExpResults['F'])/ExpResults['F'][-1][-1], 
                           color='r', label='test model')
        ax['ktr'].plot([-T_reset-T_restretch - 0.01, -T_reset-T_restretch, -T_reset-T_restretch],
              [1., 1., ExpResults['F'][0][0]], color='r')
        
        
        # jfitstart = np.argmin(ExpResults['F'][-1][:100])
        # ytofit = ExpResults['F'][-1][jfitstart:]/ExpResults['F'][-1][-1]
        # ttofit = ExpResults['t'][-1][jfitstart:]        
        # FitFn = lambda t, a0, a1, b1, a2, b2 : \
        #     a0 + a1 * (1-np.exp(-b1*t)) - a2 * (1-np.exp(-b2*t))
        # Fitval, Fitcov = curve_fit(FitFn, ttofit, ytofit,
        #                             p0 = (ytofit[-1], np.max(ytofit)-ytofit[0], 100., 
        #                                   np.max(ytofit)-ytofit[-1], 1.)   ,
        #                             bounds=([0.]*5, [2., 2.0, np.inf, 1., np.inf]),
        #                             maxfev=10000)
        # ax['ktr'].plot(ttofit, FitFn(ttofit, *Fitval), 'k:', 
        #             label=rf'   fit : $1/\tau_1$ = {Fitval[2]:.0f} $\mathrm{{s}}^{{-1}}$,  $1/\tau_2$ = {Fitval[4]:.0f} $\mathrm{{s}}^{{-1}}$')
        
        if not Model_ref is None:
            Lambda = SL / Model_ref.SL0
            Model_ref.pCai = lambda t: pCai
            Model_ref.Doktr_Ken2(Lambda=Lambda, Nsteps=500, T_reset=T_reset, T_restretch=T_restretch, ifKeepData=True)        
            ExpResults_ref = Model_ref.ExpResults[f'ktrKen_Lambda{Lambda:.2f}_pCa{pCai:.1f}']
            ax['ktr'].plot(np.hstack(ExpResults_ref['t']), np.hstack(ExpResults_ref['F'])/ExpResults_ref['F'][-1][-1], 
                               color='r', linestyle=':', label='ref')
            ax['ktr'].plot([-T_reset-T_restretch - 0.01, -T_reset-T_restretch, -T_reset-T_restretch],
                  [1., 1., ExpResults_ref['F'][0][0]], color='r', linestyle=':')
        
        
        
        ax['ktr'].set_xlabel('time /s')
        ax['ktr'].set_ylabel(r'$F / F_\mathrm{ss}$')
        ax['ktr'].set_title(rf'ktr simulation (SL={SL}$\mu$m)')
        ax['ktr'].set_ylim((-0.1, 2.0))
        ax['ktr'].legend(loc='lower right')
        
 
        
        
        
        
        
        fig.tight_layout()
        
        return fig, ax            


#%%
# with open(f'{home}/Dropbox/Python/BHFsim/AL_20250701_PSet_nextbest.pkl', 'rb') as fp: 
#     PSet_nextbest = pickle.load(fp)
# for Region1 in ['LA', 'LV']:
#     PSet1 = PSet_nextbest[Region1]
#     Model1 = Lewalle2026(PSet1)
#     Model1.ShowExperiments(Region=Region1)
#     print(Region1 + '=================')
#     for param1 in PSet1.index:
#         print(f'{param1}: {PSet1[param1] * getattr(Lewalle2026(), param1)}')


for Region1 in ['LA', 'LV']:
    Model1 = Lewalle2026(Params[Region1])
    Model1.ShowExperiments(Region=Region1)