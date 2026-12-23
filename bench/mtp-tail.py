#!/usr/bin/env python3
# Swap the MTP block (blk.40.*, the last tensors of our files) of a GGUF in place, no second 33 GB copy needed.
#   mtp-tail.py put <model> <donor> <backup>    donor: a GGUF with the same tensors, e.g. written by mtp-graft
#   mtp-tail.py restore <model> <backup>
#   mtp-tail.py show <model>
# Only the block's type/offset fields in the header and the bytes from its first tensor to the end change. The backup
# holds the old ones (about 0.6 GB) and is on disk before the model is touched. Never run it while a server has the model open.
import os, struct, sys

SZ = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
PREFIX, MAGIC, CHUNK = 'blk.40.', b'MTPTAIL1', 16 << 20


def layout(path):
    f = open(path, 'rb')
    if f.read(4) != b'GGUF':
        sys.exit('not a GGUF: ' + path)
    _, n_tensors, n_kv = struct.unpack('<IQQ', f.read(20))
    u32 = lambda: struct.unpack('<I', f.read(4))[0]
    u64 = lambda: struct.unpack('<Q', f.read(8))[0]
    align = 32
    for _ in range(n_kv):
        key, t = f.read(u64()), u32()
        if t == 8:
            f.seek(u64(), 1)
        elif t == 9:
            et, n = u32(), u64()
            if et == 8:
                for _ in range(n):
                    f.seek(u64(), 1)
            else:
                f.seek(SZ[et] * n, 1)
        else:
            raw = f.read(SZ[t])
            if key == b'general.alignment':
                align = struct.unpack('<I', raw)[0]
    tensors = []  # name, dims, file position of the (type, offset) field, type, offset
    for _ in range(n_tensors):
        name = f.read(u64()).decode()
        dims = [u64() for _ in range(u32())]
        pos = f.tell()
        tensors.append((name, dims, pos, u32(), u64()))
    data = (f.tell() + align - 1) // align * align
    size = f.seek(0, 2)
    f.close()
    first = next((i for i, t in enumerate(tensors) if t[0].startswith(PREFIX)), None)
    if first is None or not all(t[0].startswith(PREFIX) for t in tensors[first:]):
        sys.exit('%s: %s* is not at the end of the file' % (path, PREFIX))
    if [t[4] for t in tensors] != sorted(t[4] for t in tensors):
        sys.exit('tensors are not stored in order: ' + path)
    return tensors, first, data, size


def copy(src, dst, n):
    while n:
        b = src.read(min(n, CHUNK))
        if not b:
            sys.exit('short read')
        dst.write(b)
        n -= len(b)


def sync(f):
    f.flush()
    os.fsync(f.fileno())


def put(model, donor, backup):
    a, ia, da, sa = layout(model)
    b, ib, db, sb = layout(donor)
    if ia != ib or [t[:2] for t in a[ia:]] != [t[:2] for t in b[ib:]]:
        sys.exit('the blocks have different tensors')
    if os.path.exists(backup):
        sys.exit('backup exists: ' + backup)
    ta, tb = da + a[ia][4], db + b[ib][4]          # where the block starts in the files
    with open(model, 'rb') as m, open(backup, 'wb') as k:
        k.write(MAGIC + struct.pack('<QQQ', len(a) - ia, ta, sa))
        for t in a[ia:]:
            k.write(struct.pack('<QIQ', t[2], t[3], t[4]))
        m.seek(ta)
        copy(m, k, sa - ta)
        sync(k)
    with open(model, 'r+b') as m, open(donor, 'rb') as d:
        for x, y in zip(a[ia:], b[ib:]):
            m.seek(x[2])
            m.write(struct.pack('<IQ', y[3], y[4] - b[ib][4] + a[ia][4]))
        m.seek(ta)
        d.seek(tb)
        copy(d, m, sb - tb)
        m.truncate()
        sync(m)
    print('%d tensors replaced, %d -> %d bytes, old block in %s' % (len(a) - ia, sa, ta + sb - tb, backup))


def restore(model, backup):
    a, ia, da, sa = layout(model)
    with open(backup, 'rb') as k, open(model, 'r+b') as m:
        if k.read(8) != MAGIC:
            sys.exit('not a backup: ' + backup)
        n, start, size = struct.unpack('<QQQ', k.read(24))
        fields = [struct.unpack('<QIQ', k.read(20)) for _ in range(n)]
        if start != da + a[ia][4] or [f[0] for f in fields] != [t[2] for t in a[ia:]]:
            sys.exit('the backup belongs to another file')
        for pos, t, off in fields:
            m.seek(pos)
            m.write(struct.pack('<IQ', t, off))
        m.seek(start)
        copy(k, m, size - start)
        m.truncate()
        sync(m)
    print('restored, %d bytes' % size)


def show(model):
    a, ia, da, sa = layout(model)
    print('block at %d, %d bytes' % (da + a[ia][4], sa - da - a[ia][4]))
    for t in a[ia:]:
        print('  %-42s type %2d %s' % (t[0], t[3], t[1]))


cmd = {'put': (put, 3), 'restore': (restore, 2), 'show': (show, 1)}.get(sys.argv[1] if len(sys.argv) > 1 else '')
if not cmd or len(sys.argv) != 2 + cmd[1]:
    sys.exit(__doc__ or open(__file__).read().split('import')[0])
cmd[0](*sys.argv[2:])
