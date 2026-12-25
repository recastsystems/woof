"""Persistent NVRTC image identity and original compile evidence, without CUDA."""
import hashlib
import json
import sys
from types import ModuleType, SimpleNamespace

from woof.hex.mpasphys import strict_cache_v842 as cache


def install_compiler(monkeypatch):
    calls = []
    cp, cuda = ModuleType('cupy'), ModuleType('cupy.cuda')
    def compile(source, **kwargs):
        calls.append((source, kwargs))
        return ('image:' + source + repr(kwargs)).encode(), {}
    cuda.compiler = SimpleNamespace(compile_using_nvrtc=compile)
    cuda.runtime = SimpleNamespace(getDevice=lambda: 0)
    cuda.Device = lambda device: SimpleNamespace(compute_capability='89')
    cp.cuda = cuda
    monkeypatch.setitem(sys.modules, 'cupy', cp)
    monkeypatch.setitem(sys.modules, 'cupy.cuda', cuda)
    monkeypatch.setattr(cache, '_platform', lambda device: {'sha256': 'compiler-A'})
    class Capture:
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
        def evidence(self, source):
            return dict(status='resolved', observations=[dict(source_sha256=source,
                effective_flags=['--ftz=false'], compiled_image={'sha256': 'observed'})])
    monkeypatch.setattr(cache, 'NvrtcCompileCapture', Capture)
    return calls


def test_disk_hit_retains_original_evidence_without_recompiling(monkeypatch, tmp_path):
    calls = install_compiler(monkeypatch)
    first, evidence = cache.compile_image('source', options=('--ftz=false',), cache_dir=tmp_path)
    second, hit = cache.compile_image('source', options=('--ftz=false',), cache_dir=tmp_path)
    assert second == first and len(calls) == 1
    assert not evidence['persistent_cache_hit'] and hit['persistent_cache_hit']
    assert hit['observations'] == evidence['observations']
    assert hit['persistent_image_sha256'] == hashlib.sha256(first).hexdigest()
    assert calls[0][1]['options'] == ('--ftz=false',)


def test_source_options_arch_platform_and_corruption_refuse_reuse(monkeypatch, tmp_path):
    calls = install_compiler(monkeypatch)
    cache.compile_image('source', options=(), cache_dir=tmp_path)
    cache.compile_image('changed', options=(), cache_dir=tmp_path)
    cache.compile_image('source', options=('--ftz=false',), cache_dir=tmp_path)
    cache.compile_image('source', options=(), arch='90', cache_dir=tmp_path)
    monkeypatch.setattr(cache, '_platform', lambda device: {'sha256': 'compiler-B'})
    cache.compile_image('source', options=(), cache_dir=tmp_path)
    assert len(calls) == 5
    for record_path in (tmp_path / 'mpas-strict-v842').glob('*.json'):
        record = json.loads(record_path.read_text())
        if record['identity']['platform']['sha256'] == 'compiler-B':
            record_path.with_suffix('.bin').write_bytes(b'corrupt')
    _, evidence = cache.compile_image('source', options=(), cache_dir=tmp_path)
    assert len(calls) == 6 and not evidence['persistent_cache_hit']


def _engine_repairs(monkeypatch, compiler, new):
    """An engine that rewrites units on their way to the compiler, with ``new`` as its present repair."""
    from woof import fp32
    compiler._gpuwm_numerics_fast = True
    monkeypatch.setattr(fp32, 'source_for', lambda source, options=(): source.replace('as written', new))


def test_a_repair_in_the_engine_reaches_a_machine_that_holds_the_older_image(monkeypatch, tmp_path):
    """The store was named by the text asked for, so the image made before a woof repair was loaded after it (0.7.15)."""
    calls = install_compiler(monkeypatch)
    compiler = sys.modules['cupy.cuda'].compiler
    _engine_repairs(monkeypatch, compiler, 'first repair')
    cache.compile_image('unit as written', options=(), cache_dir=tmp_path)
    cache.compile_image('unit as written', options=(), cache_dir=tmp_path)
    assert len(calls) == 1
    _engine_repairs(monkeypatch, compiler, 'second repair')
    _, evidence = cache.compile_image('unit as written', options=(), cache_dir=tmp_path)
    assert len(calls) == 2 and not evidence['persistent_cache_hit']
    # the compile gets the request as it was made; its evidence names the text the compiler really saw
    assert calls[1][0] == 'unit as written'
    assert evidence['observations'][0]['source_sha256'] == hashlib.sha256(b'unit second repair').hexdigest()


def test_the_rrfs_store_follows_a_repair_in_the_engine(monkeypatch, tmp_path):
    calls = install_compiler(monkeypatch)
    cuda = sys.modules['cupy.cuda']
    cuda.function = SimpleNamespace(Module=lambda: SimpleNamespace(load=lambda image: None))
    cuda.Device = lambda device=0: SimpleNamespace(compute_capability='89', id=0)
    from woof.hex import assets, cuda_compile_rrfs, turbo_controls
    from woof.hex.cuda_backend import compile_contract
    monkeypatch.setattr(assets, 'user_cache_home', lambda: tmp_path)
    monkeypatch.setattr(turbo_controls, 'fwd_speed_enabled', lambda: True)
    for repair, build, compiled in (('first repair', '13.0.88', 1), ('first repair', '13.0.88', 1), ('second repair', '13.0.88', 2),
                                    ('second repair', '13.0.99', 3), ('second repair', '13.0.99', 3)):
        monkeypatch.setattr(compile_contract, 'compile_platform_binding', lambda: {'sha256': build})
        monkeypatch.setattr(cuda_compile_rrfs, '_MODULES', {})      # a new process
        _engine_repairs(monkeypatch, cuda.compiler, repair)
        cuda_compile_rrfs.module('unit as written', 'unit')
        assert len(calls) == compiled


def test_a_changed_header_changes_the_name_of_a_unit_that_includes_it(monkeypatch, tmp_path):
    from woof.hex.cuda_backend import aot
    header = tmp_path / 'shared.cuh'
    header.write_text('#define A 1')
    options = ('-I' + str(tmp_path),)
    unit = '#include "shared.cuh"\n__global__ void f() {}'
    before = aot.included_text(unit, options)
    assert before and not aot.included_text('__global__ void f() {}', options)
    header.write_text('#define A 2')
    aot._folder_text.cache_clear()                                   # a new process
    assert aot.included_text(unit, options) != before


def test_the_noah_and_mynn_stores_follow_a_repair_in_the_engine(monkeypatch, tmp_path):
    install_compiler(monkeypatch)
    cuda = sys.modules['cupy.cuda']
    libs = ModuleType('cupy_backends.cuda.libs')
    libs.nvrtc = cuda.nvrtc = SimpleNamespace(getVersion=lambda: (13, 4))
    for name, module in (('cupy_backends', ModuleType('cupy_backends')), ('cupy_backends.cuda', ModuleType('cupy_backends.cuda')),
                         ('cupy_backends.cuda.libs', libs)):
        monkeypatch.setitem(sys.modules, name, module)
    sys.modules['cupy'].__version__ = '14.3.0'
    sys.modules['cupy'].RawModule = lambda path: path
    cuda.runtime.cudaLimitStackSize = 0
    cuda.function = SimpleNamespace(Module=lambda: SimpleNamespace(load=lambda image: None))
    from woof.hex.cuda_backend import aot
    from woof.hex.mpasphys import bl_mynn_v842, binary32_source, noah_v842
    compiled = []
    monkeypatch.setattr(aot, 'direct_image', lambda source, options, arch, **k: compiled.append(source) or b'image')
    monkeypatch.setattr(aot, 'compiler_identity', lambda: {'nvrtc': [13, 4]})
    monkeypatch.setattr(binary32_source, 'default_text', lambda source, *a: source)
    for module in (bl_mynn_v842, noah_v842):
        monkeypatch.setattr(module, '_compilation_target', lambda *a, **k: '89')
    monkeypatch.setattr(noah_v842, '_runtime_limit', lambda *a: 8192)
    monkeypatch.setenv('CUPY_CACHE_DIR', str(tmp_path))
    for call in (bl_mynn_v842._compile_device_module, noah_v842._compile_module):
        del compiled[:]
        for repair, count in (('first repair', 1), ('first repair', 1), ('second repair', 2)):
            _engine_repairs(monkeypatch, cuda.compiler, repair)
            call('unit as written')
            assert len(compiled) == count, call


def test_every_store_of_finished_images_is_named_by_the_text_compiled():
    """A module that writes images to disk names them by ``aot.compiled_text``, or stands here with the reason it need not."""
    import re
    from pathlib import Path
    import woof.hex
    other = {
        'bl_mynnedmf_v611.py': 'the raw NVRTC route: woof rewrites no text there',
        'gf_mpas_v842.py': 'the raw NVRTC route',
        'physics_training_smooth.py': 'the raw NVRTC route',
        'build.py': 'ad/record: images named by their own bytes',
    }
    root = Path(woof.hex.__file__).parent
    stores = {}
    for path in root.rglob('*.py'):
        text = path.read_text(encoding='utf-8')
        if (re.search(r'write_bytes\(|\.write\((?:blob|binary|image)\)', text) and re.search(r"\.cubin|\.bin['\"]", text)
                and re.search(r'compile_using_nvrtc|direct_image|raw_image|raw_nvrtc|createProgram', text)):
            stores[path.name] = text
    assert set(stores) >= {'driver_rrfs.py', 'cuda_compile_rrfs.py', 'ruc_lsm_8c9f1a8.py', 'sf_mynnsfc_v610.py', 'noah_v842.py',
                           'bl_mynn_v842.py', 'resources_build.py', 'strict_cache_v842.py'}
    assert not [name for name, text in stores.items()
                if name not in other and not re.search(r'(?:stored_image_name|compiled_text)\(', text)]
