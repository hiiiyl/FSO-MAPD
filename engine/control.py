"""Mechanism control: apply unchanged ALNS search operators to the proposed cost."""
from unittest.mock import patch
from alns import improve
import local
import numpy as np

class Transfer(local.LHistory):
    def match(self,c,p,d,keys):
        mask=np.array([k in self.eligible for k in keys])
        exchange=local.exchange
        def refine(a,j,service,paths,codes,width):
            warm=exchange(a,j,service,paths,codes,width)
            return improve(a,warm,service,paths,codes,width,mask,self.required,self.clock+179)
        with patch.object(local,'exchange',refine):
            return super().match(c,p,d,keys)

