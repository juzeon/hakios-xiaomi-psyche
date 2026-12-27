#!/usr/bin/env python3
"""Make a camera's colour tuning, as libhakios.media's processor reads it (userland/src/camera_isp.c,
isp_load_tuning), out of the camera's tuning file of Android's camera stack
(/vendor/lib64/camera/com.qti.tuned.<name>.bin of the phone: the vendor's, kept in fw-camera/ and never in
the repository; so is what this makes of it).

usage: camtuning.py TUNED.bin OUT.isp     (camtuning.py TUNED.bin -   lists what is there only)

The tuning file is a "QTI Chromatix Header" / "Parameter Parser V3.0.1" file, laid out as the sensors'
module files are (see camsensor.py): a table of symbols { id, name[32], kind, ?, parent, offset, size }
and the data they point into. Two of its modules are taken, each as Chromatix keeps it -- a tree whose
first level is the flash (led_idx_data: 0 without one, the only one taken), the next the scene's light
(aec_data: from a lux index to another, Qualcomm's measure of how dark the scene is: higher is darker),
the last the light's colour temperature (cct_data: from a CCT to another, in kelvin):

  cc13 (the colour matrix, IPE's): per light and temperature a 3x3 matrix from the sensor's colours,
       white balanced, to linear sRGB, by rows R, G, B (each row sums to 1)
  lsc34 (lens shading): per light and temperature a gain for each of R, Gr, Gb and B at each point of
       a 17 x 13 grid laid over the sensor (corners on its corners, rows from the top)

and, of its white balance (Qualcomm's AWB), the reference lights (refPtV1): ten of them for every camera
of this phone, each as the sensor sees a grey under it, red over green and blue over green -- from the
bluest daylight to a candle, in the order 10000 K, D75, D65, D50 (whose gains are the AWB's first ones,
initDataV1), cool white and TL84 fluorescent tubes, U30, A (a filament lamp), horizon, candle. Each is
given the colour temperature that the tables above are picked by for it: its own, but 3800 K for U30, a
3000 K light without the infrared a filament gives -- as a white LED is -- whose tables are TL84's (the
wide camera under a warm white LED: its colour shading measured on a white sheet is TL84's table's to
within 3 %, the 2550-2900 K one's is 12 % off in red).

OUT.isp: "RWCISP02"; the number of the matrices' light ranges and per range { lux index from, to (two
floats), the number of temperature ranges, per range { CCT from, to, the matrix (9 floats) } }; the
same for the lens shading, with per temperature range { CCT from, to, R, Gr, Gb, B grids (17 x 13 floats
each) }; the number of reference lights (0 where there are not the ten) and each { R/G, B/G, CCT }.
Everything little-endian, counts as 32-bit words.
"""
import struct
import sys

GRID = 17 * 13


def is_v2(data):
    """CamX SM8250 tuning files ("Parameter Parser V2.0.0"): 64-bit symbol entries and 8-byte aligned header fields."""
    return b'Parameter Parser V2.0.0' in data[:0x60]


def symbols(data):
    if is_v2(data):
        count = struct.unpack_from('<I', data, 0x9c)[0]
        entries = [struct.unpack_from('<3Q', data, 0xa0 + 24 * i) for i in range(count)]
        table, pool = entries[0][1], entries[1][1]
        syms, at = {}, table
        while at + 0x48 <= pool:
            sid = struct.unpack_from('<Q', data, at)[0]
            name = data[at + 8:at + 0x28].split(b'\0')[0].decode('latin1')
            _, _, ref, size = struct.unpack_from('<4q', data, at + 0x28)
            syms[sid] = (name, data[pool + ref:pool + ref + size])
            at += 0x48
        return syms
    count = struct.unpack_from('<I', data, 0xa4)[0]
    entries = [struct.unpack_from('<3I', data, 0xa8 + 12 * i) for i in range(count)]
    table, pool = entries[0][1], entries[1][1]
    syms, at = {}, table
    while at + 0x38 <= pool:
        sid = struct.unpack_from('<I', data, at)[0]
        name = data[at + 4:at + 0x24].split(b'\0')[0].decode('latin1')
        _, _, _, ref, size = struct.unpack_from('<5i', data, at + 0x24)
        syms[sid] = (name, data[pool + ref:pool + ref + size])
        at += 0x38
    return syms


def module(syms, name, floats, v2=False):
    """[(lux from, lux to, [(cct from, cct to, values)])] of the module's first tree, without the flash"""
    if v2:
        # In V2.0.0 tuning files, multiple mod_<name>_led_idx_data blocks can exist (e.g. identity bypass + real scene).
        # Pick the first non-flash (led==0) tree with >1 CCT range or non-identity matrix, falling back to the first one.
        candidates = []
        for sid, (n, led) in syms.items():
            if n != 'mod_%s_led_idx_data' % name or len(led) < 24:
                continue
            for led_idx, regions, aec_sid in struct.iter_unpack('<3Q', led):
                if led_idx != 0 or aec_sid not in syms or regions == 0:
                    continue
                aec = syms[aec_sid][1]
                if len(aec) < 48 * regions:
                    continue
                out = []
                total_ccts = 0
                non_ident = False
                for i in range(regions):
                    lux_from, lux_to, _, _, n_cct, cct_sid = struct.unpack_from('<f4xf4xf4xf4x2Q', aec, 48 * i)
                    if cct_sid not in syms or n_cct == 0:
                        continue
                    cct = syms[cct_sid][1]
                    size = len(cct) // n_cct
                    ranges = []
                    for j in range(n_cct):
                        c_from, c_to = struct.unpack_from('<f4xf4x', cct, size * j)
                        if floats == 4 * GRID and size >= 16 + 4 * (((GRID * 4) + 7) & ~7):
                            # V2.0.0 aligns each 221-float (884-byte) channel grid to 8 bytes (888 bytes)
                            c_stride = ((GRID * 4) + 7) & ~7
                            vals = ()
                            for c in range(4):
                                vals += struct.unpack_from('<%df' % GRID, cct, size * j + 16 + c * c_stride)
                        else:
                            vals = struct.unpack_from('<%df' % floats, cct, size * j + 16)
                        if floats == 9 and any(abs(vals[k] - (1.0 if k in (0, 4, 8) else 0.0)) > 0.02 for k in range(9)):
                            non_ident = True
                        ranges.append((c_from, c_to, vals))
                    total_ccts += len(ranges)
                    out.append((lux_from, lux_to, ranges))
                if out:
                    candidates.append((non_ident or floats != 9, total_ccts, out))
        if not candidates:
            raise ValueError('no mod_%s_led_idx_data found' % name)
        candidates.sort(key=lambda x: (x[0], x[1]), reverse=True)
        return candidates[0][2]
    led = next(v for n, v in syms.values() if n == 'mod_%s_led_idx_data' % name)
    _, regions, sid = next(e for e in struct.iter_unpack('<3I', led) if e[0] == 0)
    out = []
    for i in range(regions):
        lux_from, lux_to, _, _, n, cct_sid = struct.unpack_from('<4f2I', syms[sid][1], 24 * i)
        cct = syms[cct_sid][1]
        size = len(cct) // n
        ranges = []
        for j in range(n):
            v = struct.unpack_from('<%df' % (2 + floats), cct, size * j)
            ranges.append((v[0], v[1], v[2:]))
        out.append((lux_from, lux_to, ranges))
    return out


# the colour temperature each of the ten reference lights picks the tables by (see above)
REFERENCE_CCTS = (10000, 7500, 6500, 5000, 4150, 4000, 3800, 2850, 2300, 1900)


def references(syms, v2=False):
    """[(R/G, B/G, CCT)] of the AWB's reference lights, or [] where they are not the ten known"""
    v = next((v for n, v in syms.values() if n == 'refPtV1'), None)
    if v is None:
        return []
    if v2:
        f = [struct.unpack_from('<f', v, i)[0] for i in range(0, len(v), 8)]
    else:
        f = struct.unpack('<%df' % (len(v) // 4), v)
    points = [(f[i], f[i + 1]) for i in range(6, len(f) - 1, 2) if f[i] > 0 and f[i + 1] > 0]
    if len(points) != len(REFERENCE_CCTS):
        return []
    return [(rg, bg, cct) for (rg, bg), cct in zip(points, REFERENCE_CCTS)]


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    data = open(sys.argv[1], 'rb').read()
    v2 = is_v2(data)
    if not data.startswith(b'QTI Chromatix Header') or (b'Parameter Parser V3.0.1' not in data[:0x60] and not v2):
        sys.exit('camtuning.py: not a tuning file of the kind known here')
    syms = symbols(data)
    ccm = module(syms, 'cc13', 9, v2=v2)
    lsc = module(syms, 'lsc34', 4 * GRID, v2=v2)
    refs = references(syms, v2=v2)

    for what, tree in (('colour matrix', ccm), ('lens shading', lsc)):
        for lux_from, lux_to, ranges in tree:
            for cct_from, cct_to, v in ranges:
                if what == 'colour matrix':
                    shown = ' '.join('%.3f' % x for x in v)
                else:
                    corners = [v[c * GRID] for c in range(4)]
                    shown = 'corner gains R %.2f Gr %.2f Gb %.2f B %.2f' % tuple(corners)
                print('%-13s lux index %4.0f-%-4.0f CCT %5.0f-%-5.0f %s' % (what, lux_from, lux_to, cct_from, cct_to, shown))
    for rg, bg, cct in refs:
        print('reference light R/G %.3f B/G %.3f, tables of %.0f K' % (rg, bg, cct))
    if sys.argv[2] == '-':
        return

    out = bytearray(b'RWCISP02')
    for tree in (ccm, lsc):
        out += struct.pack('<I', len(tree))
        for lux_from, lux_to, ranges in tree:
            out += struct.pack('<2fI', lux_from, lux_to, len(ranges))
            for cct_from, cct_to, v in ranges:
                out += struct.pack('<2f%df' % len(v), cct_from, cct_to, *v)
    out += struct.pack('<I', len(refs))
    for ref in refs:
        out += struct.pack('<3f', *ref)
    open(sys.argv[2], 'wb').write(out)


main()
