"""Derived argument inventories for referee harnesses.

The NoahmpIO_type inventory is derived from MPAS-Model's own BSD files only, never from Noah-MP v5
(physics_noahmp, UCAR terms; licences.md): the components, their types and ranks come from the use sites in
MPAS's Noah-MP driver files (mpas_atmphys_driver_lsm_noahmp.F, mpas_atmphys_lsm_noahmpinit.F,
mpas_atmphys_lsm_noahmpfinalize.F), each typed by its MPAS-side partner (a declaration in the same routine or
file, or a module variable the driver imports from mpas_atmphys_vars.F or mpas_atmphys_manager.F); the cell
axis of each array is the subscript that carries the cell loop index (a loop over its:ite), checked against the
Registry dimensions (Registry.xml and the files it includes) of every MPAS pool field it is copied to or from.
This is the same derivation the clean-room licence stubs were written from (hex 0.7.7), so the two agree
component for component; tests/test_noahmp_inventory_from_mpas.py holds both and that no path inside
physics_noahmp is opened.
"""
from dataclasses import asdict
from fortran_source import active_source,statements,declarations,split_top
import re

NOAHMP_PHYSICS='src/core_atmosphere/physics'
#: The MPAS-side files the inventory reads (besides the Registry), relative to NOAHMP_PHYSICS.
NOAHMP_DRIVERS=('mpas_atmphys_driver_lsm_noahmp.F','mpas_atmphys_lsm_noahmpinit.F','mpas_atmphys_lsm_noahmpfinalize.F')
NOAHMP_MODULES={'mpas_atmphys_vars':'mpas_atmphys_vars.F','mpas_atmphys_manager':'mpas_atmphys_manager.F'}
NOAHMP_REGISTRY='src/core_atmosphere/Registry.xml'
_COMPONENT=re.compile(r'mpas_noahmp\s*%\s*(\w+)',re.I)
_CELL_LOOPS={('its','ite'),('1','ncellssolve'),('1','ncells')}
_TYPE_ORDER=('integer','logical','real(kind=RKIND)','character(len=StrKIND)')


def _read(path):
    if 'physics_noahmp' in path.parts:
        raise ValueError(f'refused: {path} is inside physics_noahmp (Noah-MP v5, UCAR terms), which no tool reads')
    return path.read_text(encoding='latin-1')


def _registry_dimensions(root):
    """name -> set of dimension tuples (Fortran order, Time dropped) over Registry.xml and every file it includes."""
    core=root/NOAHMP_REGISTRY
    def expand(path,depth=0):
        if depth>8:raise ValueError('Registry include depth')
        lines=[]
        for line in _read(path).splitlines():
            m=re.match(r'\s*#\s*include\s+"([^"]+)"',line)
            if m:
                target=path.parent/m[1]
                lines.append(expand(target if target.is_file() else core.parent/m[1],depth+1))
            elif not re.match(r'\s*#',line):lines.append(line)
        return '\n'.join(lines)
    text=re.sub(r'<!--.*?-->','',expand(core),flags=re.S)
    dims={}
    for m in re.finditer(r'<var\s([^>]*)>',text):
        attrs=dict(re.findall(r'(\w+)\s*=\s*"([^"]*)"',m[1]))
        if 'name' in attrs and 'type' in attrs:   # a definition; a stream member names a var with no type
            dims.setdefault(attrs['name'].lower(),set()).add(tuple(d for d in attrs.get('dimensions','').split() if d!='Time'))
    if not dims:raise ValueError('empty MPAS Registry')
    return dims


def _subscripts(text):
    """The top-level subscript list that opens `text`, or None."""
    m=re.match(r'\s*\(',text)
    if not m:return None
    depth=0
    for j in range(m.end()-1,len(text)):
        depth+=text[j]=='(';depth-=text[j]==')'
        if depth==0:return [s.lower().replace(' ','') for s in split_top(text[m.end():j])]
    raise ValueError(f'unbalanced subscripts: {text}')


def _normal_type(typ):
    t=typ.lower().replace(' ','')
    if t=='integer' or t.startswith('integer('):return 'integer'
    if t=='logical':return 'logical'
    if t in ('real(kind=rkind)','real(rkind)'):return 'real(kind=RKIND)'
    if t in ('character(len=strkind)','character(strkind)'):return 'character(len=StrKIND)'
    raise ValueError(f'MPAS-side partner type outside the inventory kinds: {typ}')


def _literal_type(text):
    t=text.strip().lower()
    if t in ('.true.','.false.'):return 'logical'
    if re.fullmatch(r'[+-]?\d+',t):return 'integer'
    if re.fullmatch(r'[+-]?(\d+\.\d*|\.\d+|\d+)([ed][+-]?\d+)?(_rkind)?',t):return 'real(kind=RKIND)'
    return None


def _module_declarations(root):
    result={}
    for module,name in NOAHMP_MODULES.items():
        table={};depth=0
        for st in statements(active_source(_read(root/NOAHMP_PHYSICS/name))):
            if re.match(r'(?:(?:recursive|pure|elemental)\s+)*(?:subroutine|function)\s+\w+',st.text,re.I):depth+=1;continue
            if re.match(r'end\s*(?:subroutine|function)\b',st.text,re.I):depth-=1;continue
            if depth==0:
                for v in declarations(st.text):table[v.name]=v.type
        result[module]=table
    return result


def _use_sites(root,relative,modules):
    """Every mpas_noahmp%component reference in one MPAS driver file, with its partner, loops and pool keys."""
    sites=[];module_scope={};imported={};routine=None;loops=[];pools={}
    for st in statements(active_source(_read(root/NOAHMP_PHYSICS/relative))):
        text=st.text;low=text.lower()
        use=re.match(r'use\s+(\w+)\s*,\s*only\s*:(.*)$',text,re.I)
        if use and use[1].lower() in modules:
            for item in split_top(use[2]):
                local=item.split('=>')[0].strip().lower()
                remote=item.split('=>')[-1].strip().lower()
                if remote in modules[use[1].lower()]:imported[local]=modules[use[1].lower()][remote]
            continue
        if re.match(r'(?:(?:recursive|pure|elemental)\s+)*(?:subroutine|function)\s+\w+',text,re.I):
            routine={};pools={};loops=[];continue
        if re.match(r'end\s*(?:subroutine|function)\b',text,re.I):routine=None;continue
        found=declarations(text)
        if found:
            for v in found:(routine if routine is not None else module_scope)[v.name]=v.type
            continue
        m=re.match(r'do\s+(\w+)\s*=\s*(.+)$',text,re.I)
        if m:
            bounds=tuple(b.lower().replace(' ','') for b in split_top(m[2]))
            loops.append((m[1].lower(),bounds[:2] in _CELL_LOOPS));continue
        if re.match(r'do\b',low):loops.append(('',False));continue
        if re.fullmatch(r'end\s*do',low):loops.pop();continue
        for m in re.finditer(r'mpas_pool_get_array\s*\(\s*\w+\s*,\s*[\'"](\w+)[\'"]\s*,\s*(\w+)',text,re.I):
            pools.setdefault(m[2].lower(),set()).add(m[1].lower())
        if not _COMPONENT.search(text):continue
        def typeof(name):
            for table in (routine or {},module_scope):
                if name in table:return table[name]
            return imported.get(name)
        loop_names={name for name,_ in loops}
        cells=[name for name,cell in loops if cell]
        # The action of a one-line IF, and its condition, are separate contexts.
        contexts=[];body=text
        head=re.match(r'(?:else\s*)?if\s*\(',body,re.I)
        if head:
            depth=0
            for j in range(head.end()-1,len(body)):
                depth+=body[j]=='(';depth-=body[j]==')'
                if depth==0:break
            condition,body=body[head.end():j],body[j+1:].strip()
            for piece in re.split(r'\.and\.|\.or\.',condition,flags=re.I):
                parts=re.split(r'==|/=|<=|>=|<|>|\.(?:eq|ne|lt|le|gt|ge)\.',piece,flags=re.I)
                if len(parts)==2:contexts.append(('compare',parts))
                elif _COMPONENT.search(piece):contexts.append(('use',[piece]))
            if body.lower()=='then':body=''
        if body:
            split=None
            if not re.match(r'(call|allocate|deallocate|return|write|print)\b',body,re.I):
                depth=0
                for j,c in enumerate(body):
                    depth+=c=='(';depth-=c==')'
                    if c=='=' and depth==0 and body[j-1:j] not in ('=','/','<','>') and body[j+1:j+2] not in ('=','>'):split=j;break
            contexts.append(('assign',[body[:split],body[split+1:]]) if split is not None else ('use',[body]))
        for kind,parts in contexts:
            for side,part in enumerate(parts):
                for m in _COMPONENT.finditer(part):
                    subs=_subscripts(part[m.end():]) or []
                    other=_COMPONENT.sub('',' '.join(p for k,p in enumerate(parts) if k!=side)) if kind!='use' else ''
                    partner=ptype=None
                    if kind!='use':
                        for name in re.findall(r'(?<![%\w.])([A-Za-z]\w*)',other):
                            name=name.lower()
                            if name in loop_names or typeof(name) is None:continue
                            partner,ptype=name,_normal_type(typeof(name));break
                        else:
                            ptype=_literal_type(other);partner=other.strip() if ptype else None
                    # Every MPAS pool field on the other side, with the position its cell index takes.
                    pooled=[]
                    for ref in re.finditer(r'(?<![%\w])(\w+)\s*(?=\()',other):
                        keys=pools.get(ref[1].lower())
                        if keys:pooled.append((ref[1].lower(),sorted(keys),_subscripts(other[ref.end():]) or []))
                    sites.append(dict(component=m[1].lower(),rank=len(subs),subscripts=subs,cells=cells,
                                      partner=partner,partner_type=ptype,pooled=pooled,
                                      source_path=f'{NOAHMP_PHYSICS}/{relative}',source_line=st.start+1))
    return sites


def noahmp_inventory(root):
    """component -> {declaration, rank, cell_axis, source_path, source_line, registry_checks}; MPAS BSD files only."""
    modules=_module_declarations(root);registry=_registry_dimensions(root)
    rows={}
    for relative in NOAHMP_DRIVERS:
        for site in _use_sites(root,relative,modules):rows.setdefault(site['component'],[]).append(site)
    if not rows:raise ValueError('NoahmpIO_type inventory is empty')
    inventory={}
    for name,sites in sorted(rows.items()):
        ranks={s['rank'] for s in sites if s['rank']} or {0}
        if len(ranks)!=1:raise ValueError(f'NoahmpIO_type {name}: use sites disagree on rank {sorted(ranks)}')
        rank=ranks.pop()
        types={s['partner_type'] for s in sites if s['partner_type'] and s['partner'] and not _literal_type(s['partner'])}
        types=types or {s['partner_type'] for s in sites if s['partner_type']}
        if len(types)!=1:raise ValueError(f'NoahmpIO_type {name}: MPAS-side partners give types {sorted(map(str,types))}')
        typ=types.pop()
        axes=set();checks=[]
        for s in sites:
            if not s['rank']:continue
            hits=[k+1 for k,sub in enumerate(s['subscripts']) if sub in s['cells']]
            if len(hits)>1:raise ValueError(f'NoahmpIO_type {name}: two cell subscripts at {s["source_path"]}:{s["source_line"]}')
            axes.add(hits[0] if hits else 0)
            for field,keys,subs in s['pooled']:
                positions=[k for k,sub in enumerate(subs) if sub in s['cells']]
                if not hits or not positions:continue
                for key in keys:
                    for dims in registry.get(key,{None}):
                        if dims is None:raise ValueError(f'NoahmpIO_type {name}: pool field {key} is not in the Registry')
                        agree=len(dims)==len(subs) and dims[positions[0]].lower()=='ncells'
                        if not agree:raise ValueError(f'NoahmpIO_type {name}: cell index of {field}({",".join(subs)}) at '
                                                      f'{s["source_path"]}:{s["source_line"]} is not nCells in Registry {key} {dims}')
                        checks.append(dict(key=key,dimensions=list(dims),source_line=s['source_line'],source_path=s['source_path']))
        if len(axes)>1:raise ValueError(f'NoahmpIO_type {name}: use sites disagree on the cell axis {sorted(axes)}')
        cell_axis=axes.pop() if axes else 0
        if not rank:declaration=f'{typ}:: {name}'
        else:declaration=f'{typ},allocatable,dimension({",".join(":"*rank)}):: {name}'
        first=sites[0]
        inventory[name]=dict(declaration=declaration,type=typ,rank=rank,cell_axis=cell_axis,
                             source_path=first['source_path'],source_line=first['source_line'],registry_checks=checks)
    return inventory


def noahmp_components(root,dummy,actual,intent):
    """Every NoahmpIO_type component as a referee argument, from noahmp_inventory (MPAS BSD files only)."""
    fields=[]
    inventory=noahmp_inventory(root)
    order=sorted(inventory,key=lambda n:(inventory[n]['rank']>0,inventory[n]['rank'],_TYPE_ORDER.index(inventory[n]['type']),n))
    for name in order:
        row=inventory[name]
        (v,)=declarations(row['declaration'])
        if not v.supported:raise ValueError(f'unsupported NoahmpIO_type component {v.name}')
        fields.append(dict(asdict(v),name=dummy.replace('(','.').replace(')','').replace(',','.')+'.'+v.name,replay_expr=dummy+'%'+v.name,
                           actual=actual+'%'+v.name,intent=intent,
                           optional='allocatable' in v.attrs,
                           presence_guard=f'allocated({actual}%{v.name})' if 'allocatable' in v.attrs else '',
                           cell_axis=row['cell_axis'],level_axis=0,
                           source_path=row['source_path'],source_line=row['source_line']))
    return fields


def has_presence(argument):
    """Separate the callee declaration from an absent forwarded actual."""
    return argument['optional'] or argument.get('actual_optional', False)


def array_arguments(site):
    return [f for arg in site['arguments'] if not (arg.get('native_pool') or arg.get('pool_argument')) for f in arg.get('components',[arg])]


def time_interval_components(root,actual):
    """Flatten MPAS/ESMF clock values from their pinned type declarations.

    mpas_timekeeping_types.inc:18-20 wraps ESMF_TimeIntervalMod.F90:63-73.
    Calendar pointers are represented by association plus semantic fields;
    pointer addresses are never serialized. Unset reference time is absent.
    """
    files=['src/framework/mpas_timekeeping_types.inc',
           *('src/external/esmf_time_f90/'+n for n in (
               'ESMF_TimeIntervalMod.F90','ESMF_ShrTimeMod.F90',
               'ESMF_BaseTimeMod.F90','ESMF_CalendarMod.F90'))]
    types={}
    for relative in files:
        current=None
        for st in statements(active_source((root/relative).read_text())):
            start=re.fullmatch(r'type\s+(\w+)',st.text,re.I)
            if start:current=start[1].lower();types[current]=[];continue
            if re.match(r'end\s*type\b',st.text,re.I):current=None;continue
            if current:types[current].extend(dict(asdict(v),line=st.start+1,path=relative) for v in declarations(st.text))
    fields=[]
    def visit(typ,prefix,conditions):
        if typ not in types:raise ValueError(f'unknown clock component type: {typ}')
        for v in types[typ]:
            name=prefix+'%'+v['name'];guards=list(conditions)
            if typ=='esmf_timeinterval' and v['name']=='starttime':guards.append(prefix+'%starttime_set')
            nested=re.fullmatch(r'type\s*\(\s*(\w+)\s*\)',v['type'],re.I)
            if nested:
                if 'pointer' in v['attrs']:
                    fields.append(dict(v,name=name,container_pointer=True,conditions=list(guards)))
                    guards.append(f'associated({name})')
                visit(nested[1].lower(),name,guards)
            else:
                if not v['type'].startswith(('integer','logical','real','character')):raise ValueError(f'unsupported clock value: {name}')
                fields.append(dict(v,name=name,conditions=guards))
    visit('mpas_timeinterval_type',actual,[])
    return fields


def primitive_components(root, config, typename, dummy, actual, intent, dims=None):
    """Capture every field of a pinned primitive-only derived configuration.

    RRFS 1d6e370e: physics_noaa/TEMPO/src/module_mp_tempo_cfgs.F90:14-46.
    Descriptor/pointer/nested types need a separate audited restoration path.
    """
    if dims:
        if any(not re.fullmatch(r'[1-9][0-9]*',d.strip()) for d in dims):
            raise ValueError(f'derived array requires fixed explicit extents: {typename}: {dims}')
        from itertools import product
        result=[]
        for index in product(*(range(1,int(d)+1) for d in dims)):
            element=','.join(str(i) for i in index)
            result.extend(primitive_components(root,config,typename,dummy+'('+element+')',actual+'('+element+')',intent))
        return result
    fields=[];inside=False
    for st in statements(active_source((root/config['path']).read_text())):
        if re.fullmatch(r'type\s*(?:::)?\s*'+re.escape(typename),st.text,re.I):
            inside=True;continue
        if inside and re.match(r'end\s*type\b',st.text,re.I):break
        if inside:
            for v in declarations(st.text):
                if not v.supported or 'pointer' in v.attrs:
                    raise ValueError(f'unsupported config component: {typename}%{v.name}')
                fields.append(dict(asdict(v),name=dummy.replace('(','.').replace(')','').replace(',','.')+'.'+v.name,replay_expr=dummy+'%'+v.name,
                                   actual=actual+'%'+v.name,intent=intent,optional='allocatable' in v.attrs,
                                   presence_guard=f'allocated({actual}%{v.name})' if 'allocatable' in v.attrs else '',
                                   entry_storage=intent=='out',cell_axis=0,level_axis=0,
                                   source_path=config['path'],source_line=st.start+1))
    if not fields:raise ValueError(f'empty config type: {typename}')
    return fields
