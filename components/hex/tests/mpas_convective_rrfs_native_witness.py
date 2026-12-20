"""Read-only ptrace witness of the strict native fork executable.

This traces only its own child. It never writes traced memory/registers, strips
options, modifies the source, or interprets model output. Signal delivery is
preserved. A debugger receipt is failure evidence, not a numeric parity proof.
"""
import argparse, ctypes, hashlib, json, os, resource, signal, sys
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--binary', type=Path, required=True)
p.add_argument('--out', type=Path, required=True)
a=p.parse_args()
binary=a.binary.resolve(strict=True)
libc=ctypes.CDLL(None, use_errno=True)
libc.ptrace.restype=ctypes.c_long
libc.ptrace.argtypes=(ctypes.c_uint, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p)
def trace(request,pid,addr=0,data=0):
    ctypes.set_errno(0)
    rc=libc.ptrace(request,pid,ctypes.c_void_p(addr),ctypes.c_void_p(data))
    if rc == -1 and ctypes.get_errno(): raise OSError(ctypes.get_errno(),os.strerror(ctypes.get_errno()))
    return rc
names='r15 r14 r13 r12 rbp rbx r11 r10 r9 r8 rax rcx rdx rsi rdi orig_rax rip cs eflags rsp ss fs_base gs_base ds es fs gs'.split()
class Registers(ctypes.Structure): _fields_=[(n,ctypes.c_ulonglong) for n in names]
WITNESSED={'ee7e3f7a568053be68d2f18e3fad2a2c2f4fea51e5a7b3e0571d3bbf14177294':
           {'fault':0x2cc6e0,'is_needed_u10m_mean':0x9dd0c0}}
resource.setrlimit(resource.RLIMIT_CORE,(0,0))
pid=os.fork()
if pid==0:
    try:
        trace(0,0)
        os.execv(str(binary),[str(binary)])
    except BaseException as error:
        print('trace child failed:',repr(error),file=sys.stderr)
        os._exit(125)
result={'schema':'mpas.rrfs-native-fault-trace/v1','binary':str(binary),
        'binary_sha256':hashlib.sha256(binary.read_bytes()).hexdigest(),
        'host':os.uname().nodename,'cpu_affinity':sorted(os.sched_getaffinity(0)),
        'rank':os.environ.get('PMI_RANK','singleton'),
        'scope':'read-only debugger on the strict fork binary built with the Noah-MP licence stub; borrowed v842 input; no numeric acceptance',
        'memory_or_register_writes':False,'faults':[]}
def save():
    rank=os.environ.get('PMI_RANK','0')
    path=a.out.with_name(a.out.stem+'-rank'+rank+a.out.suffix)
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(result,indent=2)+'\n')
first_stop=True
try:
    while True:
        _,status=os.waitpid(pid,0)
        if os.WIFEXITED(status): result['exit_status']=os.WEXITSTATUS(status); break
        if os.WIFSIGNALED(status): result['exit_signal']=os.WTERMSIG(status); break
        sig=os.WSTOPSIG(status)
        if sig==signal.SIGSEGV:
            regs=Registers();trace(12,pid,0,ctypes.addressof(regs))
            maps=Path(f'/proc/{pid}/maps').read_text()
            row=next(line for line in maps.splitlines() if str(binary) in line and int(line.split()[2],16)==0)
            base=int(row.split('-')[0],16)
            fault={'registers':{n:hex(getattr(regs,n)) for n in names},
                   'binary_offset':hex(regs.rip-base),'load_base':hex(base),'maps':maps}
            # Stack offsets are decoded only for this authenticated binary and its observed
            # convective_diagnostics_update+0x3ee0 instruction: the fork (1d6e370e) built GNU strict, single
            # precision, by tools/hx11_referee/build_rrfs_model.sh with the clean-room Noah-MP licence stub
            # (backend/rrfs/licence_stub_noahmp.F90, sha256 2a59f66b) in place of Noah-MP v5.0.
            # Its update routine is instruction-identical to the retired reference build (0b822cc7, which
            # compiled Noah-MP v5.0) once PLT and relocated addresses are set aside (3,985 instructions), so
            # the fault offset and the descriptor slots are unchanged; is_needed_u10m_mean moved from
            # +0xa6d300 to +0x9dd0c0.  Decoded on 12 Dec 2026 (one rank twice, two ranks): the same fault as
            # the 0b822cc7 receipts, instruction f30f1001, u10 base 0x0, is_needed_u10m_mean 1.
            decode=WITNESSED.get(result['binary_sha256'])
            if decode and regs.rip-base==decode['fault']:
                with open(f'/proc/{pid}/mem','rb',buffering=0) as mem:
                    def read(addr,size): mem.seek(addr);return mem.read(size)
                    fault['instruction_hex']=read(regs.rip,4).hex()
                    fault['u10_descriptor_hex']=read(regs.rsp+0x5a0,64).hex()
                    fault['u10_base_address']=hex(int.from_bytes(read(regs.rsp+0x5a0,8),'little'))
                    fault['u10m_mean_descriptor_hex']=read(regs.rsp+0x5e0,64).hex()
                    fault['u10m_mean_base_address']=hex(int.from_bytes(read(regs.rsp+0x5e0,8),'little'))
                    fault['is_needed_u10m_mean']=int.from_bytes(read(base+decode['is_needed_u10m_mean'],4),'little')
                fault['source_inference']='u10m_mean += u10m/nsteps; verify descriptor call and pool field string disassembly separately'
            result['faults'].append(fault)
            # A failed MPI rank may terminate its peers before their exit stop.
            save()
        deliver=0 if first_stop and sig==signal.SIGTRAP else sig
        first_stop=False
        trace(7,pid,0,deliver)
finally:
    # Only metadata and a small debugger register/descriptor witness are saved.
    save()
raise SystemExit(result.get('exit_status',128+result.get('exit_signal',0)))
