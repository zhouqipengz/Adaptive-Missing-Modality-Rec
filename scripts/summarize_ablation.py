"""Summarize one dataset/seed without choosing variants on test performance."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from engine.runtime import ARMS, METRICS

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--runs',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    rows={arm:json.loads((a.runs/arm/'test/result.json').read_text()) for arm in ARMS}
    full=rows['full']['metrics'];assert len({(r['dataset'],r['seed'],r['split']) for r in rows.values()})==1
    lines=['# Test ablations','','| Variant | R@20 | R@50 | N@20 | N@50 |','|---|---:|---:|---:|---:|']
    for arm,r in rows.items():lines.append('| '+arm+' | '+' | '.join(f"{r['metrics'][k]:.6f} ({(r['metrics'][k]/full[k]-1)*100:+.2f}%)" for k in METRICS)+' |')
    a.output.write_text('\n'.join(lines)+'\n')
