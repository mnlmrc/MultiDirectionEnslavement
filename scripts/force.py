import argparse
import MDE.force as force
import MDE.globals as gl
import os
import inspect
import pandas as pd

def analyse_session(sns=None, sessions=None):
    """Parse the raw behavioural files and build the trial, session and force tables.

    """

    for sn in sns:
        for session in sessions:
            print(f'Analysing force data for participant {sn}, session {session}...')
            save_path = os.path.join(gl.baseDir, 'Analysis', gl.forceDir,)
            os.makedirs(save_path, exist_ok=True)
            df = force.analyse_session(sn, session)
            df = force.add_partitions(df) # part_vec, cond_vec; sorted by condition
            df.to_csv(os.path.join(save_path, f'mde_{sn}_s{session}_force.tsv'), sep='\t', index=False)

FUNC = {
    'analyse_session'   : analyse_session,
}

def main(what, **kwargs):
    """Run one step.

    """
    if what is not None:
        func = FUNC[what]
        accepted = inspect.signature(func).parameters               # find what parameters are acceptable
        func(**{k: v for k, v in kwargs.items() if k in accepted})  # run the function


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Parse the raw behavioural files and build the trial, session and force tables.')
    parser.add_argument('--what', default=None, choices=list(FUNC), help='which step to run (default: all)')
    parser.add_argument('--sns', nargs='+', type=int, default=gl.participants, help='participant numbers, parse_sessions only (default: all participants)')
    parser.add_argument('--sessions', nargs='+', type=int, default=[1], help='session numbers, parse_sessions only (default: all sessions)')
    args = parser.parse_args()

    main(**vars(args))