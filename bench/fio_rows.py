"""Disk side of the n-gram rows: how long does WILLNEED of the rows of 1024 tokens take, and the reads after it. usage: <gguf> <row_bytes> <n_rows_per_token>"""
import mmap, os, random, sys, time
f, rb, nh = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
fd = os.open(f, os.O_RDONLY); size = os.fstat(fd).st_size
os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
m = mmap.mmap(fd, 0, prot=mmap.PROT_READ); m.madvise(mmap.MADV_RANDOM)
random.seed(int(time.time()))
P = 4096
for n in (1024, 1024, 4096, 16384):
    off = sorted(random.randrange(size//2, size - rb) for _ in range(n*nh))
    t0 = time.time()
    for o in off:
        a = o//P*P; m.madvise(mmap.MADV_WILLNEED, a, (o + rb + P - 1)//P*P - a)
    t1 = time.time(); s = 0
    for o in off: s += m[o] + m[o + rb - 1]
    t2 = time.time()
    print("%6d tokens %7d rows: submit %.3f s, reads after it %.3f s" % (n, len(off), t1 - t0, t2 - t1), flush=True)
