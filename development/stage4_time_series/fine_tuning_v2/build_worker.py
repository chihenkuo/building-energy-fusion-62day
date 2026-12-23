"""Versioned inference-mode repair; preserves the original pinned worker."""
from pathlib import Path
import hashlib,json,ast
H=Path(__file__).resolve().parent;old=H.parent/'fine_tuning_v1'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
r=json.loads((old/'release_v1.json').read_text(encoding='utf-8-sig'))
source=old/'finetune_job.py';expected=r['pins'][str(source.resolve())]
assert sha(source)==expected
text=source.read_text(encoding='utf8')
needle='    part,example=next(inference_batches(panel,meter));'
assert text.count(needle)==1
revised=text.replace(needle,'    trained.model.eval()\n'+needle)
needle2="    restored=Chronos2Pipeline.from_pretrained(str(out/'refit/finetuned-ckpt'),device_map='cuda',local_files_only=True)\n"
assert revised.count(needle2)==1
revised=revised.replace(needle2,needle2+'    restored.model.eval()\n')
# Structural proof that only two eval calls were added before the path bootstrap.
class RemoveEval(ast.NodeTransformer):
    def visit_Expr(self,node):
        if ast.unparse(node) in ['trained.model.eval()','restored.model.eval()']:return None
        return node
assert ast.dump(ast.parse(text))==ast.dump(RemoveEval().visit(ast.parse(revised)))
bootstrap="import sys\nfrom pathlib import Path\nsys.path.insert(0,str(Path(__file__).resolve().parent.parent/'fine_tuning_v1'))\n"
revised=bootstrap+revised
ast.parse(revised)
dest=H/'finetune_job.py';assert not dest.exists();dest.write_text(revised,encoding='utf8')
record=dict(status='BUILT_TWO_EVAL_CALL_REPAIR_PENDING_EXECUTION_CHECK',source=str(source),source_sha256=expected,output=str(dest),output_sha256=sha(dest),only_semantic_changes=['trained.model.eval() before pre-save-reload comparison','restored.model.eval() before restored prediction'],original_worker_unchanged=sha(source)==expected,training_hyperparameters_unchanged=True,reload_tolerances_unchanged=True,no_project_job_launched=True)
(H/'worker_patch_manifest.json').write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf8')
print(json.dumps(record,ensure_ascii=False))
