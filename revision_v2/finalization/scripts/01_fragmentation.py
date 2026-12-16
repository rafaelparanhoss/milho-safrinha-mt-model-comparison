"""Exact stripe-connected components; no model or previous result writes."""
import hashlib
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window
from scipy import ndimage, sparse
from scipy.sparse.csgraph import connected_components

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'revision_v2/finalization'
sys.path.insert(0, str(ROOT / 'revision_v2/src/municipal_area_v2'))
from common import geodesic_row_pixel_areas, sha256_file, MODEL_ORDER


def joins(a, b, diagonal):
    edges = []
    for shift in (-1, 0, 1) if diagonal else (0,):
        left, right = (a[1:], b[:-1]) if shift == -1 else (a[:-1], b[1:]) if shift == 1 else (a, b)
        keep = (left > 0) & (right > 0)
        if keep.any():
            edges.append(np.unique(np.stack([left[keep], right[keep]], axis=1), axis=0))
    return edges


def resolve(n, edges, areas=None):
    if edges:
        pairs = np.concatenate(edges)
        graph = sparse.coo_matrix((np.ones(len(pairs), dtype=np.uint8),
                                   (pairs[:, 0], pairs[:, 1])), shape=(n+1, n+1)).tocsr()
        count, labels = connected_components(graph, directed=False)
        if areas is None:
            return count-1
        merged = np.bincount(labels[1:], weights=np.concatenate(areas))
        return merged[merged > 0]
    return np.concatenate(areas) if areas is not None else n


def analyze(read, shape, weights, stripe=512, progress=False):
    totals = {4: 0, 8: 0}
    edges = {4: [], 8: []}
    previous = {4: None, 8: None}
    areas = []
    pixels = 0
    for row in range(0, shape[0], stripe):
        height = min(stripe, shape[0]-row)
        values = read(row, height)
        assert np.isin(values, [0, 1, 255]).all()
        mask = values == 1
        pixels += int(mask.sum())
        for connectivity in (8, 4):
            lab, n = ndimage.label(mask, structure=ndimage.generate_binary_structure(2, 2 if connectivity == 8 else 1))
            offset = totals[connectivity]
            if connectivity == 8:
                # Weighted bincount uses exact per-row geodesic pixel area, not nominal 900 m2.
                rr, cc = np.nonzero(mask)
                areas.append(np.bincount(lab[rr, cc], weights=weights[row+rr], minlength=n+1)[1:])
                del rr, cc
            first = np.where(lab[0] > 0, lab[0].astype(np.int64)+offset, 0)
            if previous[connectivity] is not None:
                edges[connectivity].extend(joins(previous[connectivity], first, connectivity == 8))
            previous[connectivity] = np.where(lab[-1] > 0, lab[-1].astype(np.int64)+offset, 0)
            totals[connectivity] += n
            del lab
        if progress and (row//stripe) % 10 == 0:
            print(f'  rows {row+height}/{shape[0]} local components {totals[8]:,}', flush=True)
    return resolve(totals[8], edges[8], areas), resolve(totals[4], edges[4]), pixels


def tests():
    rng = np.random.default_rng(42)
    count = 0
    for arr in [np.eye(17, dtype=np.uint8), np.ones((17, 19), dtype=np.uint8),
                np.zeros((17, 19), dtype=np.uint8)] + [(rng.random((37, 41)) < p).astype(np.uint8) for p in (.05, .3, .6, .9)]:
        w = np.linspace(.081, .089, len(arr))
        for stripe in (1, 2, 7, 16, 100):
            a, n4, _ = analyze(lambda r, h: arr[r:r+h], arr.shape, w, stripe)
            lab, n8 = ndimage.label(arr, structure=np.ones((3, 3)))
            exact = np.bincount(lab.ravel(), weights=np.broadcast_to(w[:, None], arr.shape).ravel())[1:]
            assert len(a) == n8 and n4 == ndimage.label(arr)[1]
            np.testing.assert_allclose(np.sort(a), np.sort(exact), atol=1e-12)
            count += 1
    return count


def main():
    OUT.mkdir(exist_ok=True)
    (OUT/'figures').mkdir(exist_ok=True)
    (OUT/'intermediate').mkdir(exist_ok=True)
    ntests = tests()
    print(f'PASS: {ntests} stripe/full-image equivalence tests', flush=True)
    audit = json.loads((ROOT/'revision_v2/audit/v2_statewide_area_verification.json').read_text())
    hashes = {p['path']: p['sha256'] for p in audit['files']}
    records = []
    for entry in audit['models']:
        slug = entry['slug']
        source = Path(entry['state_map']).resolve()
        assert source.is_relative_to(ROOT/'revision_v2/experiment_v2/inference')
        checksum = sha256_file(source)
        assert checksum == hashes[str(source)]
        saved = OUT/'intermediate'/f'fragmentation_{slug}.json'
        if saved.exists():
            record = json.loads(saved.read_text())
            assert record['source_sha256'] == checksum
            records.append(record)
            print(f'Using completed finalization measurement: {slug}', flush=True)
            continue
        print(f'Starting {slug}', flush=True)
        started = time.time()
        with rasterio.open(source) as src:
            assert src.nodata == 255 and src.count == 1 and src.crs.to_epsg() == 4326
            weights = geodesic_row_pixel_areas(src)/10000
            areas, n4, pixels = analyze(lambda r, h: src.read(1, window=Window(0, r, src.width, h)),
                                       (src.height, src.width), weights, progress=True)
        total = float(areas.sum())
        assert pixels == entry['state_pixels']
        assert abs(total-entry['state_area_ha']) < 1e-4
        assert n4 >= len(areas)
        record = dict(model=entry['model'], threshold=.5, connectivity=8,
                      mapped_area_ha=total, components=len(areas), components_per_1000_maize_ha=len(areas)/total*1000,
                      median_component_ha=float(np.median(areas)), mean_component_ha=float(areas.mean()),
                      largest_component_ha=float(areas.max()), components_4_neighbor=int(n4),
                      maize_pixels=pixels, source=str(source), source_sha256=checksum,
                      area_crosscheck_difference_ha=total-entry['state_area_ha'], elapsed_s=time.time()-started)
        for q in (25, 75, 90, 95): record[f'p{q}_component_ha'] = float(np.percentile(areas, q))
        for size in (1, 5, 10):
            small = areas < size
            record[f'area_pct_components_lt_{size}ha'] = float(100*areas[small].sum()/total)
            record[f'components_pct_lt_{size}ha'] = float(100*small.mean())
        np.save(OUT/'intermediate'/f'component_areas_8n_{slug}.npy', areas)
        saved.write_text(json.dumps(record, indent=2), encoding='utf-8')
        records.append(record)
        print(f'DONE {slug}: {len(areas):,} components, {total:,.4f} ha, {record["elapsed_s"]:.1f}s', flush=True)
    frame = pd.DataFrame(records).set_index('model').loc[MODEL_ORDER].reset_index()
    frame.to_csv(OUT/'fragmentation_metrics_v2.csv', index=False)

if __name__ == '__main__':
    main()
