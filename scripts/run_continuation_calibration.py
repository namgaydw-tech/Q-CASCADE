"""Independent historical device replay on the registered Quito and Lima snapshots."""

import json

from generate_full_qsgt import ROOT,sha
from run_final_calibration import replay_snapshot

OUT=ROOT/'artifacts/continuation_calibration'
DEVICES=('quito','lima')


def run():
    if (OUT/'results.json').exists(): raise RuntimeError('retain existing calibration validation')
    OUT.mkdir(exist_ok=True)
    records={}
    for name in DEVICES:
        path=OUT/f'{name}.json'
        result=json.loads(path.read_bytes()) if path.exists() else replay_snapshot(name)
        records[name]=result
        if not path.exists(): path.write_bytes((json.dumps(result,indent=2)+'\n').encode())
        print(name,len(result['gate_profiles']),max(r['max_density_error'] for r in result['rows']),flush=True)
    (OUT/'results.json').write_bytes((json.dumps(records,indent=2)+'\n').encode())
    (OUT/'SHA256SUMS').write_bytes(''.join(f"{sha(p.read_bytes())}  {p.name}\n" for p in sorted(OUT.iterdir()) if p.name!='SHA256SUMS').encode())


if __name__=='__main__': run()
