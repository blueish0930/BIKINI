# SPDX-License-Identifier: GPL-2.0-or-later
"""Propagate known Bundle schemas without evaluating graphs or running user scripts."""
import json
import bpy
from bpy.app.handlers import persistent

_runtime = {}
_busy = False
_KEY = '_task_bundle_source_keys'

def _type(value):
    if isinstance(value,bool): return 'BOOLEAN'
    if isinstance(value,int): return 'INT'
    if isinstance(value,float): return 'FLOAT'
    if isinstance(value,str): return 'STRING'
    if isinstance(value,dict): return 'BUNDLE'
    for kind in ('Object','Collection','Material','Image','Text'):
        if isinstance(value,getattr(bpy.types,kind)): return kind.upper()
    if isinstance(value,(tuple,list)) and len(value) in (2,3,4) and all(isinstance(v,(int,float)) for v in value): return 'VECTOR'
    return None

def observe(node, outputs):
    """Runtime-only dictionaries (CSV/JSON/scripts) reveal their schema after running."""
    for ident,value in outputs.items():
        if isinstance(value,list) and value and all(isinstance(v,dict) for v in value):
            value=value[0]
        if isinstance(value,dict) and not any(str(k).startswith('__task_') for k in value):
            fields=[]
            for k,v in value.items():
                is_list=isinstance(v,list)
                stype=_type(v[0]) if is_list and v else _type(v)
                if stype:fields.append((str(k),str(k),stype,'LIST' if is_list else 'SINGLE'))
            _runtime[(node.id_data.as_pointer(),node.as_pointer(),ident)]=fields

def _source(sock):
    links=[l for l in sock.links if not l.is_muted]
    return links[0].from_socket if links else None

def schema(sock, seen=None):
    if sock is None: return None
    seen=set() if seen is None else seen
    key=(sock.id_data.as_pointer(),sock.node.as_pointer(),sock.identifier)
    if key in seen:return None
    seen=seen|{key};node=sock.node;kind=node.bl_idname
    if not sock.is_output: return schema(_source(sock),seen)
    if kind=='NodeReroute':return schema(node.inputs[0],seen)
    if kind=='TaskNodeMakeBundle':
        return [(str(i.identifier),i.name,i.socket_type,i.structure_type) for i in node.bundle_items]
    if kind=='TaskNodeBreakBundle':
        source=_source(node.inputs.get('Bundle'))
        if source is not None and source.node.bl_idname=='TaskNodeMakeBundle':
            item=next((i for i in source.node.bundle_items if i.name==sock.name),None)
            if item is not None:return schema(source.node.inputs.get('in_'+str(item.identifier)),seen)
    if kind=='TaskNodeMakeList':
        candidates=[schema(s,seen) for s in node.inputs if s.bl_idname!='NodeSocketVirtual']
        candidates=[c for c in candidates if c is not None]
        return candidates[0] if candidates and all(c==candidates[0] for c in candidates) else None
    if kind=='TaskNodeForEach' and sock.identifier=='Element':return schema(node.inputs.get('List'),seen)
    if kind=='TaskNodeGroup' and node.node_tree:
        out=next((n for n in node.node_tree.nodes if n.bl_idname=='NodeGroupOutput' and n.is_active_output),None)
        return schema(out.inputs.get(sock.identifier),seen) if out else None
    if kind=='NodeGroupInput':
        candidates=[]
        for tree in getattr(bpy.data,'node_groups',()):
            if tree.bl_idname!='TaskNodeTree':continue
            for caller in tree.nodes:
                if caller.bl_idname=='TaskNodeGroup' and caller.node_tree==node.id_data:
                    candidate=schema(caller.inputs.get(sock.identifier),seen)
                    if candidate is not None:candidates.append(candidate)
        return candidates[0] if candidates and all(c==candidates[0] for c in candidates) else None
    if kind=='TaskNodeGetVariable':
        sources=[n for n in node.id_data.nodes if n.bl_idname=='TaskNodeSetVariable' and n.variable_name==node.variable_name]
        candidates=[schema(n.inputs.get('Value'),seen) for n in sources]
        candidates=[c for c in candidates if c is not None]
        return candidates[0] if candidates and all(c==candidates[0] for c in candidates) else None
    if kind=='TaskNodeListOp':return schema(node.inputs.get('List'),seen)
    return _runtime.get(key)

def sync_node(node):
    fields=schema(node.inputs.get('Bundle'))
    if fields is None:return False
    collection=node.bundle_items
    old=json.loads(node.get(_KEY,'{}'))
    new_keys={};keep=set();order=[];changed=False
    for source_key,name,stype,container in fields:
        existing=next((i for i in collection if old.get(str(i.identifier))==source_key),None)
        if existing is None:existing=next((i for i in collection if i.name==name and i.identifier not in keep),None)
        if existing is None:
            existing=collection.new(stype,name);changed=True
        ident=existing.identifier
        if existing.name!=name:existing.name=name;changed=True
        if existing.socket_type!=stype:existing.socket_type=stype;changed=True
        if existing.structure_type!=container:existing.structure_type=container;changed=True
        keep.add(ident);new_keys[str(ident)]=source_key
        order.append(ident)
    for ident in [i.identifier for i in collection if i.identifier not in keep]:
        item=next(i for i in collection if i.identifier==ident)
        collection.remove(item);changed=True
    for target,ident in enumerate(order):
        current=next(i for i,item in enumerate(collection) if item.identifier==ident)
        if current!=target:collection.move(current,target);changed=True
    encoded=json.dumps(new_keys,sort_keys=True)
    if node.get(_KEY)!=encoded:node[_KEY]=encoded
    return changed

def sync_all():
    global _busy
    if _busy:return 0
    _busy=True;changed=0
    try:
        for tree in getattr(bpy.data,'node_groups',()):
            if tree.bl_idname!='TaskNodeTree' or tree.library:continue
            for node in tree.nodes:
                if node.bl_idname=='TaskNodeBreakBundle':changed+=int(sync_node(node))
        return changed
    finally:_busy=False

def _tick():
    try:sync_all()
    except (ReferenceError,RuntimeError):pass
    return .2

@persistent
def _load(_):
    _runtime.clear()
    if not bpy.app.background and not bpy.app.timers.is_registered(_tick):bpy.app.timers.register(_tick,first_interval=.2,persistent=True)

def register():
    if _load not in bpy.app.handlers.load_post:bpy.app.handlers.load_post.append(_load)
    if _load not in bpy.app.handlers.undo_post:bpy.app.handlers.undo_post.append(_load)
    if _load not in bpy.app.handlers.redo_post:bpy.app.handlers.redo_post.append(_load)
    _load(None)

def unregister():
    if _load in bpy.app.handlers.load_post:bpy.app.handlers.load_post.remove(_load)
    if _load in bpy.app.handlers.undo_post:bpy.app.handlers.undo_post.remove(_load)
    if _load in bpy.app.handlers.redo_post:bpy.app.handlers.redo_post.remove(_load)
    if bpy.app.timers.is_registered(_tick):bpy.app.timers.unregister(_tick)
    _runtime.clear()
