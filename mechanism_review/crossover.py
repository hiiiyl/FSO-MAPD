"""Change only the completion calculation at the predeclared boundary. No reset of the controller."""
from . import trial_plan,panels,capacity,extension
from .finalpolicy import Dispatch,SlotControl

class ToSeparate(Dispatch):
    def match(self,*args):
        self.service='joint' if self.clock<180 else 'independent'
        return super().match(*args)

class ToJoint(Dispatch):
    def match(self,*args):
        self.service='independent' if self.clock<180 else 'joint'
        return super().match(*args)

class OperationalSeparate(SlotControl):
    mode='independent'
    first_joint=True
    def finish(self,c,a,j):
        if (self.clock<180)==self.first_joint:
            return capacity.SlotWide.finish(self,c,a,j)
        return super().finish(c,a,j)

class OperationalJoint(OperationalSeparate):
    first_joint=False

def tapes(p):yield from panels.tapes(p)
