"""Evaluate immutable v1 states with pre/post July-bundle guard checks."""
from pathlib import Path
import json
from validated_guard import HERE,load_verified
from run_calibration import evaluation
def main():
    checked=load_verified()
    assert checked['run_manifest']['status']=='prepared_not_evaluated'
    registry=checked['registry'];registry['_registry_sha256']=checked['freeze']['registry_sha256']
    evaluation(registry)
    after=load_verified(checked['release_sha256'])
    assert after['run_manifest']['status']=='completed'
    result={'status':'passed','guard_release_sha256':after['release_sha256'],
        'july_freeze_sha256':after['run_manifest']['july_freeze_sha256'],
        'july_state_sha256':after['freeze']['state_sha256'],
        'july_fit_ids_file_sha256':after['freeze']['fit_ids_file_sha256'],
        'july_state_ids_freeze_and_all_sources_verified_before_and_after':True,
        'evaluation_scope':'April uncalibrated; May/June retrospective development only; no July/August or full-model data read'}
    (HERE/'run_v1/validated_evaluation.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
