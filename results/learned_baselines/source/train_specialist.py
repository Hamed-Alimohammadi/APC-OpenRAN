import sys
from pathlib import Path
p=Path(__file__).resolve().parent/"specialists"
sys.path.insert(0,str(p))
import train
if __name__=="__main__":train.main()
