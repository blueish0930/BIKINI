# SPDX-FileCopyrightText: 2026 Blender Authors
# SPDX-License-Identifier: GPL-2.0-or-later
"""Native branch resolutions and periodic complex spectrum sampling vs NumPy."""
import json,os
from pathlib import Path
import bpy,numpy as np


def main():
    area=bpy.context.screen.areas[0]; area.type='NODE_EDITOR'
    space=area.spaces.active; space.tree_type='ImageNodeTree'
    rng=np.random.default_rng(82931)
    records=[]

    def tree(w,h):
        t=bpy.data.node_groups.new('Small spectrum test','ImageNodeTree')
        space.selected_node_group=t; space.image_resolution=(w,h)
        return t

    def image(t,name,arr):
        h,w=arr.shape[:2]
        im=bpy.data.images.new(name,width=w,height=h,float_buffer=True,alpha=True)
        im.colorspace_settings.name='Non-Color'
        im.pixels.foreach_set(arr.astype(np.float32).ravel())
        n=t.nodes.new('CompositorNodeImage'); n.image=im
        n.inputs['Native Resolution'].default_value=True
        return n

    def result(t,socket,w,h):
        n=t.nodes.new('ImageNodeFileOutput'); n.inputs['Name'].default_value='Small spectrum output'
        t.links.new(socket,n.inputs['Image'])
        with bpy.context.temp_override(area=area):
            ok,gpu=t.evaluate()
        assert ok and gpu
        im=bpy.data.images['Small spectrum output']
        assert tuple(im.size)==(w,h)
        return np.array(im.pixels[:],np.float32).reshape(h,w,4)

    def canvas(t, wrangle, width, height):
        n = t.nodes.new('ImageNodeSetResolution')
        n.inputs['Width'].default_value = width
        n.inputs['Height'].default_value = height
        t.links.new(n.outputs[0], wrangle.inputs[-1], handle_dynamic_sockets=True)
        wrangle.input_items[-1].name = 'Canvas'

    src=rng.random((5,7,4),dtype=np.float32); src[:,:,3]=1
    w, h = 23, 17
    t = tree(w, h)
    source = image(t, 'Imported texture', src)
    source.inputs['Native Resolution'].default_value = False
    got = result(t, source.outputs['Image'], w, h)
    y, x = np.mgrid[:h, :w]
    y, x = y * 5 // h, x * 7 // w
    np.testing.assert_array_equal(got, src[y, x])
    changed = src.copy()
    changed[1, 2, 0] = 0.123456
    # Pixels property writes mark the ImBuf dirty even without an ID update tag.
    source.image.pixels.foreach_set(changed.ravel())
    with bpy.context.temp_override(area=area):
        assert t.evaluate() == (True, True)
    got = np.array(bpy.data.images['Small spectrum output'].pixels[:], np.float32).reshape(h,w,4)
    np.testing.assert_array_equal(got, changed[y, x])
    records.append({'test': 'image_gpu_stretch_and_pixel_update'})
    bpy.data.node_groups.remove(t)

    for mode in ['Resize','Pad Center','Pad Origin']:
        for nearest in [False,True]:
            w,h=32,16; t=tree(w,h); source=image(t,'Source',src)
            n=t.nodes.new('ImageNodeSetResolution')
            n.inputs['Width'].default_value=w; n.inputs['Height'].default_value=h
            n.inputs['Mode'].default_value=mode; n.inputs['Nearest'].default_value=nearest
            t.links.new(source.outputs['Image'],n.inputs['Image'])
            got=result(t,n.outputs[0],w,h)
            if mode!='Resize':
                ref=np.zeros((h,w,4),np.float32)
                x,y=((w-7)//2,(h-5)//2) if mode=='Pad Center' else (0,0)
                ref[y:y+5,x:x+7]=src
            else:
                yy,xx=np.mgrid[:h,:w]
                fx=(xx+0.5)*7/w-0.5; fy=(yy+0.5)*5/h-0.5
                if nearest:
                    ref=src[np.clip(np.floor(fy+0.5).astype(int),0,4),np.clip(np.floor(fx+0.5).astype(int),0,6)]
                else:
                    ix=np.floor(fx).astype(int); iy=np.floor(fy).astype(int)
                    tx=(fx-ix)[...,None]; ty=(fy-iy)[...,None]
                    read=lambda x,y:src[np.clip(y,0,4),np.clip(x,0,6)]
                    ref=(read(ix,iy)*(1-tx)+read(ix+1,iy)*tx)*(1-ty)+(read(ix,iy+1)*(1-tx)+read(ix+1,iy+1)*tx)*ty
            error=float(np.abs(got-ref).max()); assert error<2e-6,(mode,nearest,error)
            records.append({'test':mode,'nearest':nearest,'max_abs_error':error})
            bpy.data.node_groups.remove(t)

    for mode in ['Repeat', 'Mirror', 'Extend']:
        w, h = 23, 17
        t = tree(w, h)
        source = image(t, 'Tile source', src)
        tiling = t.nodes.new('ImageNodeTextureTiling')
        tiling.inputs['Mode'].default_value = mode
        t.links.new(source.outputs[0], tiling.inputs['Image'])
        got = result(t, tiling.outputs[0], w, h)
        y, x = np.mgrid[:h, :w]
        if mode == 'Repeat':
            y, x = y % 5, x % 7
        elif mode == 'Mirror':
            y, x = np.minimum(y % 10, 9 - y % 10), np.minimum(x % 14, 13 - x % 14)
        else:
            y, x = np.minimum(y, 4), np.minimum(x, 6)
        np.testing.assert_array_equal(got, src[y, x])
        records.append({'test': 'tiling', 'mode': mode})
        bpy.data.node_groups.remove(t)

    for sw,sh,kw,kh in [(128,64,16,8),(128,64,128,64),(63,37,16,8),(16,32,24,8)]:
        for normalize in [False,True]:
            t=tree(sw,sh)
            s=rng.uniform(-3,3,(sh,sw,4)).astype(np.float32); s[:,:,3]=1
            k=rng.uniform(-1,1,(kh,kw,4)).astype(np.float32); k[0,0,0]=2; k[:,:,3]=1
            sn=image(t,'Signal',s); kn=image(t,'Kernel',k)
            n=t.nodes.new('ImageNodeWrangle')
            for source, name in [(sn, 'Signal'), (kn, 'Kernel')]:
                t.links.new(source.outputs[0], n.inputs[-1], handle_dynamic_sockets=True)
                n.input_items[-1].name = name
            n.code = '''
int w = image_width(Kernel), h = image_height(Kernel);
float x = float(@ix) * w / @resx, y = float(@iy) * h / @resy;
int x0 = int(floor(x)), y0 = int(floor(y));
int x1 = int(x0 + 1), y1 = int(y0 + 1);
if (x1 >= w) x1 = 0;
if (y1 >= h) y1 = 0;
vector4 a = lerp(pixel(Kernel, x0, y0), pixel(Kernel, x1, y0), x - x0);
vector4 b = lerp(pixel(Kernel, x0, y1), pixel(Kernel, x1, y1), x - x0);
vector4 k = lerp(a, b, y - y0);
if (b@Normalize) {
    vector4 dc = pixel(Kernel, 0, 0);
    k = k / dc.x;
}
vector4 s = c@Signal;
Output = set(s.x*k.x-s.y*k.y, s.x*k.y+s.y*k.x, 0, 1);
'''
            n.input_items.new('BOOLEAN', 'Normalize')
            for removed in ('Resolution X', 'Resolution Y', 'Native Inputs'):
                assert removed not in n.inputs
            t.nodes.active = n
            with bpy.context.temp_override(area=area):
                assert bpy.ops.node.image_wrangle_compile() == {'FINISHED'}
            n.inputs['Normalize'].default_value = normalize
            got=result(t,n.outputs[0],sw,sh)
            sy,sx=np.mgrid[:sh,:sw]; fx=sx*kw/sw; fy=sy*kh/sh
            ix=np.floor(fx).astype(int); iy=np.floor(fy).astype(int)
            tx=fx-ix; ty=fy-iy
            z=k[:,:,0]+1j*k[:,:,1]
            read=lambda x,y:z[y%kh,x%kw]
            sampled=(read(ix,iy)*(1-tx)+read(ix+1,iy)*tx)*(1-ty)+(read(ix,iy+1)*(1-tx)+read(ix+1,iy+1)*tx)*ty
            if normalize: sampled/=k[0,0,0]
            ref=(s[:,:,0]+1j*s[:,:,1])*sampled
            actual=got[:,:,0]+1j*got[:,:,1]
            error=float(np.abs(actual-ref).max()); assert error<2e-5,(sw,sh,kw,kh,normalize,error)
            assert np.all(got[:,:,2]==0) and np.all(got[:,:,3]==1)
            records.append({'test':'spectral','signal':[sw,sh],'kernel':[kw,kh],
                            'normalize':normalize,'max_abs_error':error})
            bpy.data.node_groups.remove(t)

    # Procedural generation truly runs at 17x9 instead of rendering then resizing a large canvas.
    t=tree(32,16)
    wr=t.nodes.new('ImageNodeWrangle'); wr.code='Output=set(@ix,@iy,0,1);'
    canvas(t, wr, 17, 9)
    t.nodes.active=wr
    with bpy.context.temp_override(area=area): bpy.ops.node.image_wrangle_compile()
    pad=t.nodes.new('ImageNodeSetResolution')
    pad.inputs['Width'].default_value=32; pad.inputs['Height'].default_value=16
    pad.inputs['Mode'].default_value='Pad Origin'
    t.links.new(wr.outputs[0],pad.inputs['Image'])
    got=result(t,pad.outputs[0],32,16)
    assert np.all(got[:9,:17,3]==1) and np.all(got[9:,:,3]==0) and np.all(got[:,17:,3]==0)
    assert abs(got[8,16,0]-16)<1e-6 and abs(got[8,16,1]-8)<1e-6
    records.append({'test':'native_wrangle_resolution','size':[17,9]})
    for native in [False,True]:
        t=tree(32,16)
        source=image(t,'Group native source',src)
        inner=bpy.data.node_groups.new('Native group boundary','ImageNodeTree')
        inner.use_native_inputs=native
        inner.interface.new_socket('Image',in_out='INPUT',socket_type='NodeSocketColor')
        inner.interface.new_socket('Image',in_out='OUTPUT',socket_type='NodeSocketColor')
        gi=inner.nodes.new('NodeGroupInput'); go=inner.nodes.new('NodeGroupOutput')
        pad=inner.nodes.new('ImageNodeSetResolution')
        pad.inputs['Width'].default_value=32; pad.inputs['Height'].default_value=16
        pad.inputs['Mode'].default_value='Pad Origin'
        inner.links.new(gi.outputs['Image'],pad.inputs['Image'])
        inner.links.new(pad.outputs[0],go.inputs['Image'])
        group=t.nodes.new('ImageNodeGroup'); group.node_tree=inner
        t.links.new(source.outputs[0],group.inputs['Image'])
        got=result(t,group.outputs[0],32,16)
        if native:
            ref=np.zeros((16,32,4),np.float32); ref[:5,:7]=src
            assert np.max(np.abs(got-ref))<2e-6
        else:
            assert np.all(got[:,:,3]==1), 'Legacy group input expansion must stay enabled'
        records.append({'test':'native_group_boundary','native_inputs':native})
    # Native output must retain the actual raster instead of returning to the global canvas.
    t=tree(32,16)
    wr=t.nodes.new('ImageNodeWrangle'); wr.code='Output=set(@ix,@iy,0,1);'
    canvas(t, wr, 17, 9)
    t.nodes.active=wr
    with bpy.context.temp_override(area=area): bpy.ops.node.image_wrangle_compile()
    out=t.nodes.new('ImageNodeFileOutput'); out.inputs['Name'].default_value='Native output test'
    t.links.new(wr.outputs[0],out.inputs['Image'])
    with bpy.context.temp_override(area=area): assert t.evaluate()[0]
    assert tuple(bpy.data.images['Native output test'].size)==(17,9)
    records.append({'test':'native_file_output','size':[17,9]})

    # Automatic FFT cache: stable input, pixel edits, and centered spectra remain correct.
    t=tree(64,32)
    data=rng.uniform(-2,2,(32,64,4)).astype(np.float32); data[:,:,3]=1
    source=image(t,'Cache content input',data)
    fft=t.nodes.new('ImageNodeFFT'); fft.inputs['Center Spectrum'].default_value=False
    assert 'Cache Spectrum' not in fft.inputs
    t.links.new(source.outputs[0],fft.inputs['Image'])
    for i in range(5):
        if i==2:
            data[7,13,0]+=1.25
            source.image.pixels.foreach_set(data.ravel()); source.image.update()
        if i==3: fft.inputs['Center Spectrum'].default_value=True
        got=result(t,fft.outputs[0],64,32)
        expected=np.fft.fft2(data[:,:,0].astype(np.float64)+1j*data[:,:,1].astype(np.float64))/(64*32)
        if i>=3: expected=np.fft.fftshift(expected)
        error=float(np.abs(got[:,:,0]+1j*got[:,:,1]-expected).max())
        assert error<2e-6,(i,error)
    records.append({'test':'cached_fft_content_invalidation','cooks':5})
    import gpu
    report={'passed':len(records),'gpu_backend':gpu.platform.backend_type_get(),'cases':records}
    path=os.environ.get('GTE_SMALL_KERNEL_REPORT')
    if path: Path(path).write_text(json.dumps(report,indent=2),encoding='utf-8')
    print('SMALL_KERNEL_TEST_OK',json.dumps(report),flush=True)


if __name__=='__main__': main()
