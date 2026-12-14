"""Run the parts of a figure / report script independently: a part whose inputs are missing is skipped with a message,
a part that raises is reported, and the others are still made. The script exits non-zero if any part FAILED (a skipped
part is not a failure: it names the files it needs)."""
import os, sys, traceback
SKIPPED=[]; FAILED=[]
def part(name,needs=()):
    """Decorator: run the function now unless one of `needs` (paths) is missing."""
    def deco(fn):
        lack=[f for f in needs if not os.path.exists(f)]
        if lack: print(f"SKIP: {name} - needs {', '.join(lack)}",flush=True); SKIPPED.append(name); return fn
        try: fn()
        except Exception as e: traceback.print_exc(); print(f"FAILED: {name}: {type(e).__name__}: {e}",flush=True); FAILED.append(name)
        return fn
    return deco
def finish(script):
    print(f"{script}: {len(SKIPPED)} part(s) skipped, {len(FAILED)} failed"+(": "+", ".join(FAILED) if FAILED else ""),flush=True)
    if FAILED: sys.exit(1)
