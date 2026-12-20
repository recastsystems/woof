"""Exact owned slab windows packed onto the coupling device."""
from __future__ import annotations

import math
from time import perf_counter
import numpy as np
from tilestream import gather


def token(key, window):
    return key, (None if window is None else
                 tuple((sl.start, sl.stop, sl.step) for sl in window))


_COPY = r'''
extern "C" __global__ void copy_windows(const unsigned long long *rows) {
    const unsigned long long *r = rows + blockIdx.x * 13;
    const unsigned char *src = (const unsigned char *)r[0];
    unsigned char *dst = (unsigned char *)r[1];
    const bool aligned = ((r[0] | r[1] | r[4] | r[6] | r[8] | r[10] | r[12]) & 3) == 0;
    const unsigned long long width = aligned ? r[4] / 4 : r[4];
    const unsigned long long n = r[2] * r[3] * width;
    for (unsigned long long i = blockIdx.y * blockDim.x + threadIdx.x;
         i < n; i += gridDim.y * blockDim.x) {
        const unsigned long long row = i / width;
        const unsigned long long x = (i - row * width) * (aligned ? 4 : 1);
        const unsigned long long z = row / r[3], y = row - z * r[3];
        const unsigned char *from = src + (z*r[7]+r[5]+y)*r[8]+r[6]+x;
        unsigned char *to = dst + (z*r[11]+r[9]+y)*r[12]+r[10]+x;
        if (aligned)
            *reinterpret_cast<unsigned int *>(to) = *reinterpret_cast<const unsigned int *>(from);
        else
            *to = *from;
    }
}
'''


class WindowBatch:
    """Cache geometry and arenas, but refresh carrier pointers every call."""

    def __init__(self, run, requests):
        import cupy as cp
        self.results, self.pieces = {}, [[] for _ in run.devices]
        self.metadata = {}
        size = 0
        for key, window in requests:
            meta = run.window_metadata(key)
            if (meta is None or window is None or meta.ndim < 2
                    or key in run.global_keys or key.startswith('fire/')):
                continue
            try:
                kind = gather.classify(meta.shape, run.nz, run.ny, run.nx, layers_ok=True)
            except gather.SpecError:
                continue
            if not isinstance(window, tuple) or len(window) != 2:
                raise ValueError('rank window must be two bounded slices')
            for sl, extent in zip(window, meta.shape[-2:]):
                if (not isinstance(sl, slice) or sl.step not in (None, 1)
                        or sl.start is None or sl.stop is None
                        or not 0 <= sl.start < sl.stop <= extent):
                    raise ValueError('rank window is outside the domain')
            y, x = window
            shape = (*meta.shape[:-2], y.stop-y.start, x.stop-x.start)
            item = meta.dtype.itemsize
            size = (size+item-1)//item*item
            offset = size
            size += math.prod(shape)*item
            self.metadata[key] = (tuple(meta.shape), meta.dtype, kind)
            rects = []
            for rank, spec in enumerate(run.specs):
                for src, dst in gather.segments_for(spec, 'scatter', kind):
                    sy, sx = src[-2:]
                    dy, dx = dst[-2:]
                    j0, j1 = max(y.start, dy.start), min(y.stop, dy.stop)
                    i0, i1 = max(x.start, dx.start), min(x.stop, dx.stop)
                    if j0 >= j1 or i0 >= i1:
                        continue
                    self.pieces[rank].append((key, offset, shape,
                        sy.start+j0-dy.start, sx.start+i0-dx.start,
                        j0-y.start, i0-x.start, j1-j0, i1-i0))
                    rects.append((j0-y.start, j1-y.start, i0-x.start, i1-x.start))
            gather._check_destination_rects(rects, shape, require_full=True,
                                            what=f'rank window {key}')
            self.results[token(key, window)] = (offset, shape, meta.dtype)
        self.arena = cp.empty(size, cp.uint8)
        self.views = {key: self.arena[offset:offset+math.prod(shape)*dtype.itemsize]
                      .view(dtype).reshape(shape)
                      for key, (offset, shape, dtype) in self.results.items()}
        self.coordinator = cp.cuda.get_current_stream()
        self.coordinator_device = int(cp.cuda.Device().id)
        self.kernel = cp.RawKernel(_COPY, 'copy_windows')
        self.rank_buffers, self.rank_paths, self.transfers, self.events = [], [], [], []
        self.rank_keys = [tuple(dict.fromkeys(piece[0] for piece in pieces))
                          for pieces in self.pieces]
        device_bytes = host_bytes = 0
        for dev, pieces in zip(run.devices, self.pieces):
            nbytes = sum(math.prod(shape[:-2])*h*w*self.metadata[key][1].itemsize
                         for key, _, shape, _, _, _, _, h, w in pieces)
            path = ('local' if dev == self.coordinator_device else
                    run._paths.get((dev, self.coordinator_device), 'host'))
            self.rank_paths.append(path)
            self.transfers.append((device_bytes, host_bytes, nbytes))
            if path != 'local':
                device_bytes += nbytes
            if path == 'host':
                host_bytes += nbytes
            with cp.cuda.Device(dev):
                self.rank_buffers.append(cp.empty(nbytes, cp.uint8))
                self.events.append(cp.cuda.Event(disable_timing=True))
        self.host = gather.pinned_empty((host_bytes,), np.uint8) if host_bytes else None
        self.upload = cp.empty(device_bytes, cp.uint8)
        # These arrays came from the caller's pool, where a block its queued
        # kernels still write (the parent's step runs just before FORCE reads
        # here) is free to be handed out; the slabs fill them on their own
        # streams, which do not wait for the caller's.
        from tilestream.multigpu import settle_new_buffers
        settle_new_buffers((self.coordinator_device, *run.devices))
        self.peer_bytes = sum(nbytes for (_, _, nbytes), path
                              in zip(self.transfers, self.rank_paths) if path == 'peer')
        self.host_bytes = host_bytes
        self.done = None

    def read(self, run):
        import cupy as cp
        if self.done is not None:
            # The previous unpack still owns the descriptors and rank buffers.
            # The pinned fallback additionally borrows its upload source.
            self.done.synchronize()
        stage = perf_counter()
        arrays = []
        for key, (shape, dtype, _) in self.metadata.items():
            meta = run.window_metadata(key)
            if meta is None or meta.shape != shape or meta.dtype != dtype:
                return {}
        for rank, dev in enumerate(run.devices):
            keys = self.rank_keys[rank]
            with cp.cuda.Device(dev), run.compute_streams[rank]:
                inventory = run.window_inventory(rank, keys)
            for key in keys:
                meta_shape, dtype, kind = self.metadata[key]
                value = inventory.get(key)
                expected = gather.tile_shape_for(kind, meta_shape,
                    run.specs[rank].cny, run.specs[rank].cnx)
                if (value is None or value.shape != expected or value.dtype != dtype
                        or not value.flags.c_contiguous):
                    return {}
            arrays.append(inventory)
        report = run.output_report
        report['window_batch_inventory_seconds'] = report.get('window_batch_inventory_seconds', 0.) + perf_counter()-stage
        stage = perf_counter()
        unpack = []
        pending = []
        for rank, dev in enumerate(run.devices):
            rows, offset = [], 0
            packed = self.rank_buffers[rank]
            base, host_start, nbytes = self.transfers[rank]
            path = self.rank_paths[rank]
            received = packed.data.ptr if path == 'local' else self.upload.data.ptr + base
            for key, target, shape, sy, sx, dy, dx, h, w in self.pieces[rank]:
                source = arrays[rank][key]
                item = source.dtype.itemsize
                depth = math.prod(shape[:-2])
                rows.append((source.data.ptr, packed.data.ptr+offset, depth, h, w*item,
                             sy, sx*item, source.shape[-2], source.shape[-1]*item,
                             0, 0, h, w*item))
                unpack.append((received+offset, self.arena.data.ptr+target,
                               depth, h, w*item, 0, 0, h, w*item,
                               dy, dx*item, shape[-2], shape[-1]*item))
                offset += depth*h*w*item
            if not rows:
                continue
            stream = run.compute_streams[rank]
            event = self.events[rank]
            with cp.cuda.Device(dev), stream:
                desc = cp.asarray(np.asarray(rows, dtype=np.uint64))
                self.kernel((len(rows), 16), (256,), (desc,))
                if path == 'host':
                    packed.get(out=self.host[host_start:host_start+nbytes],
                               stream=stream, blocking=False)
                elif path != 'local':
                    cp.cuda.runtime.memcpyPeerAsync(received, self.coordinator_device,
                                                    packed.data.ptr, dev, nbytes,
                                                    stream.ptr)
                event.record(stream)
                pending.append((dev, path, event, base, host_start, nbytes, desc))
        report['window_batch_pack_issue_seconds'] = report.get('window_batch_pack_issue_seconds', 0.) + perf_counter()-stage
        stage = perf_counter()
        for dev, path, event, base, host_start, nbytes, _ in pending:
            if path == 'host':
                with cp.cuda.Device(dev):
                    event.synchronize()
                self.upload[base:base+nbytes].set(self.host[host_start:host_start+nbytes])
            else:
                self.coordinator.wait_event(event)
        report['window_batch_wait_seconds'] = report.get('window_batch_wait_seconds', 0.) + perf_counter()-stage
        stage = perf_counter()
        if unpack:
            desc = cp.asarray(np.asarray(unpack, dtype=np.uint64))
            self.kernel((len(unpack), 16), (256,), (desc,))
            if self.done is None:
                self.done = cp.cuda.Event(disable_timing=True)
            self.done.record()
        self._descriptors = [item[-1] for item in pending] + ([desc] if unpack else [])
        report['window_batch_peer_bytes'] = report.get('window_batch_peer_bytes', 0) + self.peer_bytes
        report['window_batch_host_bytes'] = report.get('window_batch_host_bytes', 0) + self.host_bytes
        report['window_batch_upload_issue_seconds'] = report.get('window_batch_upload_issue_seconds', 0.) + perf_counter()-stage
        report['window_batches'] = report.get('window_batches', 0) + 1
        return self.views


def read_windows(run, requests, *, single=False):
    import cupy as cp

    run._require_open()
    if run._exposed or not run._ahead:
        return {}, 0
    requests = list(dict((token(key, window), (key, window))
                         for key, window in requests).values())
    signature = (int(cp.cuda.Device().id), int(cp.cuda.get_current_stream().ptr),
                 tuple(token(key, window) for key, window in requests))
    cache = getattr(run, '_window_batches', None)
    if cache is None:
        run._window_batches = cache = {}
    start = perf_counter()
    cache_slot = 'single' if single else 'transaction'
    previous_signature, batch = cache.get(cache_slot, (None, None))
    if signature != previous_signature:
        # Relocation changes donors. Keep a single transaction plan instead
        # of retaining one device/pinned arena for every past placement.
        if batch is not None:
            with cp.cuda.Device(batch.coordinator_device):
                batch.coordinator.synchronize()
        batch = WindowBatch(run, requests)
        cache[cache_slot] = (signature, batch)
    if not batch.views:
        return {}, 0
    result = batch.read(run)
    if not result:
        return {}, 0
    run.output_report['window_reads'] += len(result)
    run.output_report['window_read_bytes'] += sum(v.nbytes for v in result.values())
    run.output_report['window_read_seconds'] += perf_counter()-start
    return result, batch.host_bytes
