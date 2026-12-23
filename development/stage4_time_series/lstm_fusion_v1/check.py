from experiment import *

def main():
    p=np.array([[1,2,3,4],[2,2,2,2]],float);q=np.array([5,2.]);mask=np.array([True,False]);out=fusion(p,q,mask)
    np.testing.assert_array_equal(out['equal5_lstm'],[3,2]);np.testing.assert_array_equal(out['half_lstm_equal4'],[3.75,2])
    cases=[]
    for ds,o in [('main','2016-06-01'),('external','2019-01-01')]:
        base,key,eligible,outputs=inputs(ds,o)
        for a in NEW:
            bounds=np.column_stack([outputs['lstm_native'],outputs['equal4']]);v=outputs[a]
            need((v>=bounds.min(1)-1e-12).all() and (v<=bounds.max(1)+1e-12).all(),'Mixture outside parent interval')
            np.testing.assert_array_equal(v[~eligible],outputs['lstm_native'][~eligible])
        cases.append(dict(dataset=ds,origin=o,rows=len(base),fallback_rows=int((~eligible).sum())))
    write(ROOT/'checks.json',dict(status='PASS_FIXED_WEIGHTS_FALLBACK_AND_TWO_ACTUAL_FORECAST_ASSEMBLIES',actual_cases=cases,target_reads=False,
        source_pins={str(p):sha(p) for p in [Path(__file__),ROOT/'experiment.py',ROOT/'score.py',PARENT/'run_gate.py']}))
    print('PASS_FIXED_WEIGHTS_FALLBACK_AND_TWO_ACTUAL_FORECAST_ASSEMBLIES')

if __name__=='__main__':main()
