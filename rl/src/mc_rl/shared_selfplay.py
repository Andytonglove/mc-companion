"""One shared RPPO controls both A and B across N arenas (side token)."""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from stable_baselines3.common.vec_env import VecEnv
from gymnasium import spaces
from mc_rl.selfplay_pair import PairClient
from mc_rl.env import ACTION_NVEC_COMBAT
from mc_rl.multiarena_selfplay import auto_aim

class SharedPairVecEnv(VecEnv):
    def __init__(self, ports, zero_sum: bool = True):
        self.zero_sum = zero_sum
        self.ports=list(ports); self.n=len(ports)
        self.clients=[PairClient(port=p) for p in ports]
        self._obsA=[None]*self.n;self._obsB=[None]*self.n
        self._actions=None;self._pool=ThreadPoolExecutor(max_workers=self.n)
        super().__init__(2*self.n, spaces.Box(-np.inf,np.inf,(41,),dtype=np.float32), spaces.MultiDiscrete(ACTION_NVEC_COMBAT))
    def _obs_vec(self):
        out=[]
        for i in range(self.n):
            out.append(np.concatenate([self._obsA[i],np.array([1.0],dtype=np.float32)]))
            out.append(np.concatenate([self._obsB[i],np.array([0.0],dtype=np.float32)]))
        return np.asarray(out,dtype=np.float32)
    def reset(self):
        for i,c in enumerate(self.clients):
            self._obsA[i],self._obsB[i],_=c.reset(options={'max_steps':240})
        return self._obs_vec()
    def step_async(self,actions):
        self._actions=np.asarray(actions).reshape(2*self.n,-1)
    def _step_one(self,i):
        aA=auto_aim(self._obsA[i],self._actions[2*i])
        aB=auto_aim(self._obsB[i],self._actions[2*i+1])
        return self.clients[i].step(aA,aB)
    def step_wait(self):
        results=list(self._pool.map(self._step_one,range(self.n)))
        rew=np.zeros(2*self.n,dtype=np.float32);done=np.zeros(2*self.n,dtype=bool);infos=[]
        for i,(oA,oB,rA,rB,d,info) in enumerate(results):
            if self.zero_sum:
                rew[2*i]=rA-rB; rew[2*i+1]=rB-rA
            else:
                rew[2*i]=rA; rew[2*i+1]=rB
            done[2*i]=done[2*i+1]=bool(d)
            infos.append(dict(info,aSide='A'));infos.append(dict(info,aSide='B'))
            if d:
                oA,oB,info=self.clients[i].reset(options={'max_steps':240})
                infos[-2]['terminal']=True;infos[-1]['terminal']=True
            self._obsA[i]=oA;self._obsB[i]=oB
        return self._obs_vec(),rew,done,infos
    def get_attr(self, attr_name, indices=None):
        return [getattr(self, attr_name)] * self.num_envs
    def set_attr(self, attr_name, value, indices=None):
        setattr(self, attr_name, value)
    def env_method(self, method_name, *method_args, indices=None, **method_kwargs):
        raise NotImplementedError
    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False] * self.num_envs
    def close(self):
        for c in self.clients: c.close()
        self._pool.shutdown(wait=False)
