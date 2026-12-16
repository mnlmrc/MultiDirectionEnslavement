"""Project settings, read from the .env file in the repository root (see .env.example).

Variables already set in the shell take precedence over .env.
"""
import os
from pathlib import Path

from dotenv import load_dotenv

ENV_FILE = Path(__file__).resolve().parent.parent / '.env'
load_dotenv(ENV_FILE)

baseDir = os.environ.get('MDE_BASE_DIR')
if not baseDir:
    raise RuntimeError(f'MDE_BASE_DIR is not set: copy .env.example to {ENV_FILE} and edit it.')

forceDir = os.environ.get('MDE_FORCE_DIR', 'force')

FS = float(os.environ.get('MDE_FS', '200'))  # Dexter sampling rate (Hz)

participants = [int(sn) for sn in os.environ.get('MDE_PARTICIPANTS', '101').split(',')]
