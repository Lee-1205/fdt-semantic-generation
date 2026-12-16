"""V793, three paths. One caller-designated, bounded, opaque span per message.
No reference comparison at inference. decode() receives a packet, never source text.
"""
from dataclasses import dataclass
import hashlib,re
import torch
from research.three_memory_contract_v32 import ExactSource,CopySelection,issue_permit,emit_copy
@dataclass(frozen=True)
class Selection:
    byte_start:int
    byte_end:int
    kind:str
@dataclass(frozen=True)
class Packet:
    prior:torch.Tensor
    context:torch.Tensor
    ticket:object
    revision:str

def check(kind,b):
    if kind=='sequence':return bool(re.fullmatch(rb'[0-9]{6,18}',b))
    if kind=='code':
        return bool(re.fullmatch(rb'(?=[A-Z0-9]{6,16}$)(?=.*[0-9])(?=.*[A-Z])[A-Z0-9]+',b))
    return False

def permit(text,parts,revision,request):
    if request is None:return None
    if type(request)is not Selection:raise ValueError('explicit request only')
    raw=text.encode('utf8');a,b=request.byte_start,request.byte_end
    if type(a)is not int or type(b)is not int or not 0<=a<b<=len(raw):raise ValueError('range')
    if 5*(b-a)>len(raw) or not check(request.kind,raw[a:b]):raise ValueError('scope')
    if (a and raw[a-1:a]not in b' \n\t:([#')or(b<len(raw)and raw[b:b+1]not in b' \t\n.,;:)]!?'):raise ValueError('substring')
    offsets=[0]
    for t in parts:offsets.append(offsets[-1]+len(t))
    if b not in offsets:raise ValueError('token end')
    lo=next(j for j in range(len(parts))if offsets[j]<=a<offsets[j+1])
    lead=raw[offsets[lo]:a]
    if lead not in (b'',b' '):raise ValueError('token start')
    src=ExactSource.from_input('single',revision,raw)
    grant=issue_permit(src,CopySelection('single',revision,a,b,'explicit_user'))
    return (grant,request.kind,lo,offsets.index(b),bool(lead))

@torch.no_grad()
def encode(net,tok,text,request=None):
    if net.training:raise ValueError('eval only')
    ids=tok.encode_ordinary(text)
    if not 0<len(ids)<=512:raise ValueError('1 through 512 pieces')
    parts=tok.decode_tokens_bytes(ids)
    x=torch.tensor([ids],device=net.table.device)
    mask=torch.ones_like(x,dtype=torch.bool)
    prior,context,_,_=net.encode(x,mask)
    revision=hashlib.sha256(torch.cat((prior,context),-1).contiguous().cpu().numpy().tobytes()).hexdigest()
    return Packet(prior,context,permit(text,parts,revision,request),revision)

def apply_grant(p,parts):
    if p.ticket is None:return b''.join(parts)
    grant,kind,i,j,lead=p.ticket
    if grant.version!=p.revision or grant.source_id!='single' or grant.decision_origin!='explicit_user':raise ValueError('stale')
    if not 0<=i<j<=len(parts) or len(parts)!=p.context.size(1):raise ValueError('slots')
    if hashlib.sha256(torch.cat((p.prior,p.context),-1).contiguous().cpu().numpy().tobytes()).hexdigest()!=p.revision:raise ValueError('packet')
    raw=emit_copy(grant)
    if not check(kind,raw):raise ValueError('literal')
    block=b''.join(parts[i:j])
    if lead and not block.startswith(b' '):raise ValueError('space boundary')
    candidate=block[int(lead):]
    if candidate!=raw and check(kind,candidate):raise ValueError('conflicting plausible literal')
    return b''.join(parts[:i])+block[:int(lead)]+raw+b''.join(parts[j:])

@torch.no_grad()
def decode(net,tok,p):
    if net.training:raise ValueError('eval only')
    mask=torch.ones(p.prior.shape[:2],dtype=torch.bool,device=p.prior.device)
    pred,arc,role,pos=net.read(p.prior,p.context,mask)
    ids=torch.cat([net.logits(q).argmax(-1)for q in pred[0].split(32)]).tolist()
    parts=tok.decode_tokens_bytes(ids)
    result=apply_grant(p,parts)
    return result,parts,arc.argmax(-1).tolist(),role.argmax(-1).tolist()
