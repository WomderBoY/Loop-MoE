"""Use the pinned ORIGINAL Ouro LoopAhead scheduler, with a validated backend.

This is an integration entry point, not a substitute lockstep decoder. Backend
owners must implement the official branch-slot API. R!=4 is rejected: upstream
hard-codes 4 throughout its Ouro scheduler. Inkling/Huginn need a separate reviewed
scheduler adaptation before publishing a LoopAhead comparison.
"""
from pathlib import Path
import subprocess
import sys

PIN='562719e77e944e9e3df2365a98dcd54c3b8cf51c'

def generate(engine, runner, input_ids, *, upstream, max_new_tokens=128, draft_vocabulary=None):
    revision=subprocess.check_output(['git','-C',str(upstream),'rev-parse','HEAD'],text=True).strip()
    if revision!=PIN: raise ValueError(f'LoopAhead source revision changed: {revision}')
    if engine.recurrences!=4:
        raise NotImplementedError('Original Ouro scheduler requires R=4; no generic lockstep substitution permitted')
    required=('prefill','features','tokenizer','max_seq','capacity','step','readout')
    missing=[name for name in required if not hasattr(engine,name)]
    if missing: raise TypeError(f'Official branch engine API missing {missing}; integration incomplete')
    sys.path.insert(0,str(Path(upstream)/'src'))
    from loopspec.ouro_schedule import generate_selective
    # Official Ouro greedy cell d1s1v1: 3 LAD future tokens, retained32/executed16,
    # R2 feedback conflict suspension, guard2, nearest frontier, recursive drafts.
    return generate_selective(engine,input_ids,runner,threshold=0,max_new_tokens=max_new_tokens,
        max_active=32,path_gate=True,extension_tokens=3,pause_conflicts=True,
        pause_guard_tokens=2,frontier_rule='nearest',execution_limit=16,
        recursive_drafts=True,draft_vocabulary=draft_vocabulary)
