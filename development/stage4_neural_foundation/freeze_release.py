import importlib.metadata as metadata
import datetime
from common import *

def main():
    need(read(HERE/'contract_checks_v1.json')['status']=='PASS_NO_FIT_CONTRACT_CHECKS','Contract checks not passed')
    prepared=read(HERE/'prepared_v1/manifest.json');verify(prepared['artifact_pins'])
    weights=[HERE/'weights/tabfm/regression/config.json',HERE/'weights/tabfm/regression/model.safetensors',
             HERE/'weights/tabicl/tabicl-regressor-v2-20260212.ckpt',HERE/'weights/tabpfn_v2/tabpfn-v2-regressor.ckpt']
    for p in weights:need(p.exists() and p.stat().st_size>100,'Missing checkpoint:'+str(p))
    files=list(HERE.glob('*.py'))+[HERE/'continue_screen.ps1',HERE/'protocol_v1.json',HERE/'contract_checks_v1.json',HERE/'prepared_v1/manifest.json',HERE/'source_registry.json']+weights
    files+=list((HERE/'weights').rglob('README.md'))+list((HERE/'weights').rglob('LICENSE*'))
    pins={str(p.resolve()):sha(p) for p in files};pins.update(prepared['artifact_pins'])
    packages=['torch','numpy','pandas','pyarrow','scipy','scikit-learn','lightgbm','xgboost','tabm','rtdl-revisiting-models','tabicl','tabfm','tabpfn','huggingface-hub']
    versions={p:metadata.version(p) for p in packages}
    jobs=[]
    # Interleave families before scaling. Every family sees all four meters.
    for size in [512,4096]:
        families=['lightgbm','xgboost','mlp','resnet','ft_transformer','tabm']
        if size==512:families+=['tabicl','tabpfn_v2','tabfm']
        for family in families:
            for meter in range(4):jobs.append({'family':family,'size':size,'meter':meter})
    need(len(jobs)==60,'Unexpected matrix')
    packet={'status':'FROZEN_NEURAL_FOUNDATION_SCREEN_RELEASE','created_at':datetime.datetime.now().astimezone().isoformat(),
            'pins':pins,'package_versions':versions,'jobs':jobs,'wall_seconds_per_job':900,
            'checkpoints':[{'path':str(p.resolve()),'bytes':p.stat().st_size,'sha256':pins[str(p.resolve())]} for p in weights],
            'final_test_authorized':False,'GPU_authorized':False,'results_already_available':False,
            'environment':'Dedicated venv with system-site-packages from existing base; new packages installed only locally. Effective versions checked before execution.'}
    write(HERE/'release_v1.json',packet)
    print('FROZEN',sha(HERE/'release_v1.json'),'jobs',len(jobs),'weights_bytes',sum(p.stat().st_size for p in weights))

if __name__=='__main__':main()
