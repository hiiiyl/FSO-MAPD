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

def setup(key):
    assert key=='W01'
    p=extension.setup('T02')
    arms=['Dispatch@Gate','ToSeparate@Gate','ToJoint@Gate','Duplicate@Gate',
          'SlotWide@Chain','OperationalSeparate@Chain','OperationalJoint@Chain','SlotOwn@Chain']
    pairs=[arms[j:j+2] for j in (0,2,4,6)]
    p.update(arms=arms,ns='CONF-R2-W01',primary=pairs,focus=arms[0],
         secondary=[[arms[0],arms[3]],[arms[4],arms[7]]],
         interactions=[arms[:4],arms[4:]],boundary=180,
         objective='Permanent switch of completion rule after matched history. Four separate primary effects after step 180. No pooling with earlier studies.')
    p['plugins']+=['crossover']
    p['other']+=['extension']
    p['attachments']+=['protocols/crossover.md']
    return p
def tapes(p):yield from panels.tapes(p)
