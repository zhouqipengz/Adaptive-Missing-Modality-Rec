"""Fetch two pinned DGMRec modules. Verify their Git blob IDs before use."""
from pathlib import Path
from urllib.request import Request, urlopen
from hashlib import sha1

REV = '992196e68eb2614f3198868d19113568bc51f45b'
BLOBS = {'dataset.py': 'e04df9a21ecad9518697ead8698ac22e9ede4340',
         'dataloader.py': '7f428a57fc3be690bca661c8f961e3b131527e5e'}
for name, expected in BLOBS.items():
    url = f'https://api.github.com/repos/ptkjw1997/DGMRec/contents/src/utils/{name}?ref={REV}'
    with urlopen(Request(url, headers={'Accept': 'application/vnd.github.raw+json'}), timeout=30) as r:
        raw = r.read()
    if sha1(b'blob %d\0' % len(raw) + raw).hexdigest() != expected:
        raise ValueError(f'Unexpected upstream content for {name}')
    if name == 'dataset.py':
        # Only precomputed features are used. Drop the image and LMDB imports.
        raw = b''.join(line for line in raw.splitlines(True)
                       if not line.startswith((b'from utils.data_utils import ', b'import lmdb')))
    out = Path(__file__).resolve().parent / 'data' / name
    if out.exists() and out.read_bytes() != raw:
        raise FileExistsError(f'Refusing to overwrite {out}')
    out.write_bytes(raw)
    print('Verified', name)
