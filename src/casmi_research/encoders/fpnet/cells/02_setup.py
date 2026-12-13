# Provenance: original.
# %%
import sys, subprocess
try:
    from rdkit import Chem, RDLogger
except ImportError:
    whl = [w for w in glob.glob('/kaggle/input/**/rdkit-*.whl', recursive=True)
           if f'cp{sys.version_info.major}{sys.version_info.minor}-' in w][0]
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-index', whl], check=True)
    from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')

