import numpy as np

from typing import Callable, List
from scipy.constants import Boltzmann, Planck, R
PREFACTOR = Boltzmann / Planck

class MMRTBase:
    def __init__(self, 
                 dH0: np.float64, 
                 dS0: np.float64, 
                 T0: np.float64):
        self._dH0 = dH0
        self._dS0 = dS0
        self._T0 = T0

    def update_params(self, params: List[np.float64]):
        self.dH0, self.dS0, self.T0 = params[:3]

    def get_params(self) -> List[np.float64]:
        return np.array([self.dH0, self.dS0, self.T0])

    @property
    def dH0(self) -> np.float64:
        return self._dH0

    @dH0.setter
    def dH0(self, value: np.float64):
        self._dH0 = value

    @property
    def dS0(self) -> np.float64:
        return self._dS0
    
    @dS0.setter
    def dS0(self, value: np.float64):
        self._dS0 = value

    @property
    def T0(self) -> np.float64:
        return self._T0

    @T0.setter
    def T0(self, value: np.float64):
        self._T0 = value

    def dH(self, T: np.ndarray) -> np.ndarray:
        return (self.dH0 - self.cp(T) * (T - self.T0) / (R * T))
    
    def dS(self, T: np.ndarray) -> np.ndarray:
        return (self.dS0 + self.cp(T) * (np.log(T / self.T0)) / R)
        
    def k(self, T: np.ndarray) -> np.ndarray:
        return np.log(PREFACTOR * T) - self.dH(T) + self.dS(T)


class MMRT10(MMRTBase):
    def __init__(self, 
                 dH0: np.float64, 
                 dS0: np.float64, 
                 T0: np.float64,
                 dCp: np.float64): 
        self._dH0 = dH0
        self._dS0 = dS0
        self._T0 = T0   
        self._dCp = dCp
        super().__init__(dH0, dS0, T0) 

    def update_params(self, params):
        super().update_params(params)
        self.dCp = params[3]

    def get_params(self) -> List[np.float64]:
        return np.array(super().get_params().tolist() + [self.dCp])

    @property
    def dCp(self) -> np.float64:
        return self._dCp
    
    @dCp.setter
    def dCp(self, value: np.float64):   
        self._dCp = value

    def cp(self, T: np.ndarray) -> np.ndarray:
        return np.ones_like(T) * self._dCp


class MMRT15(MMRTBase):
    def __init__(self, 
                 dH0: np.float64, 
                 dS0: np.float64, 
                 T0: np.float64, 
                 m: np.float64,
                 c0: np.float64):
        self._dH0 = dH0
        self._dS0 = dS0
        self._T0 = T0    
        self._m = m
        self._c0 = c0
        super().__init__(dH0, dS0, T0)

    def update_params(self, params):
        super().update_params(params)
        self._m = params[3]
        self._c0 = params[4]

    def get_params(self) -> List[np.float64]:
        return np.array(super().get_params().tolist() + [self._m, self._c0])

    @property
    def m(self) -> np.float64:
        return self._m
    
    @m.setter
    def m(self, value: np.float64):
        self._m = value

    @property
    def c0(self) -> np.float64:
        return self._c0
    
    @c0.setter
    def c0(self, value: np.float64):
        self._c0 = value

    def cp(self, T: np.ndarray) -> np.ndarray:
        return self.m * T + self.c0
    

class MMRT20(MMRTBase):
    def __init__(self, 
                 dH0: np.float64, 
                 dS0: np.float64, 
                 T0: np.float64, 
                 cl: np.float64,
                 ch: np.float64,
                 ddh: np.float64,
                 tc: np.float64):
        self._dH0 = dH0
        self._dS0 = dS0
        self._T0 = T0    
        self._cl = cl
        self._ch = ch
        self._ddh = ddh
        self._tc = tc
        super().__init__(dH0, dS0, T0)

    def update_params(self, params):
        super().update_params(params)
        self._cl = params[3]
        self._ch = params[4]
        self._ddh = params[5]
        self._tc = params[6]

    def get_params(self) -> List[np.float64]:
        return np.array(super().get_params().tolist() + [self._cl, self._ch, self._ddh, self._tc])

    @property
    def cl(self) -> np.float64:
        return self._cl
    @cl.setter
    def cl(self, value: np.float64):
        self._cl = value

    @property
    def ch(self) -> np.float64:
        return self._ch
    
    @ch.setter
    def ch(self, value: np.float64):
        self._ch = value

    @property
    def ddh(self) -> np.float64:
        return self._ddh
    
    @ddh.setter
    def ddh(self, value: np.float64):
        self._ddh = value
    
    @property
    def tc(self) -> np.float64:
        return self._tc
    
    @tc.setter
    def tc(self, value: np.float64):
        self._tc = value

    def cp(self, T):
        return sigmoid(T, self._cl, self._ch, self._ddh, self._tc)
    

def sigmoid(T, cl, ch, ddh, tc):
    """
    Sigmoid function to model the temperature dependence of heat capacity in MMRT20.
    
    :param T: Temperature (K)
    :param cl: Heat capacity at low temperature limit (J/mol/K)
    :param ch: Heat capacity at high temperature limit (J/mol/K)
    :param ddh: Change in enthalpy between states (J/mol)
    :param tc: Characteristic transition temperature (K)
    :return: Heat capacity at temperature T (J/mol/K)
    """
    cp = (cl
          + ch * np.exp((-ddh * (1 - (T / tc))) / (R * T))
          ) / (
          1 + np.exp((-ddh * (1 - (T / tc))) / (R * T))
          )
    return cp