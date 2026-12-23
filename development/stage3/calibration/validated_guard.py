"""Additional immutable guard release around already frozen calibration v1."""
from pathlib import Path
import hashlib,json
HERE=Path(__file__).resolve().parent;RESEARCH=HERE.parents[1]
RELEASE=HERE/'guard_release_v1.json'
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(4*1024*1024),b''):h.update(block)
    return h.hexdigest()
def load_verified(expected_release_sha256=None):
    blob=RELEASE.read_bytes();release_sha=hashlib.sha256(blob).hexdigest()
    if expected_release_sha256 is not None:assert release_sha==expected_release_sha256
    release=json.loads(blob)
    for relative,digest in release['guard_source_sha256'].items():assert sha(RESEARCH/relative)==digest,relative
    registry_path=HERE/'registry_v1.json'
    assert sha(registry_path)==release['registry_sha256']
    registry=json.loads(registry_path.read_text(encoding='utf-8'))
    for relative,digest in registry['source_sha256'].items():assert sha(RESEARCH/relative)==digest,relative
    run=json.loads((HERE/'run_v1/manifest.json').read_text(encoding='utf-8'))
    folder=HERE/'run_v1/july_frozen';freeze_path=folder/'freeze.json'
    assert sha(freeze_path)==run['july_freeze_sha256']==release['july_freeze_sha256']
    freeze=json.loads(freeze_path.read_text(encoding='utf-8'))
    assert freeze['registry_sha256']==release['registry_sha256']
    assert sha(folder/'state.json')==freeze['state_sha256']==release['state_sha256']
    assert sha(folder/'fit_row_ids.npy')==freeze['fit_ids_file_sha256']==release['fit_ids_file_sha256']
    assert freeze['source_sha256']==registry['source_sha256']
    state=json.loads((folder/'state.json').read_text(encoding='utf-8'))
    assert state['asof']=='2016-07-01T00:00:00'
    return {'release':release,'release_sha256':release_sha,'registry':registry,'freeze':freeze,'state':state,'run_manifest':run}
