
from pathlib import Path
from scipy.io import loadmat

data_dir = Path("data")

for file in sorted(data_dir.glob("*.mat")):

    print("\n" + "=" * 50)
    print("Dataset:", file.name)
    print("=" * 50)

    data = loadmat(file)

    for name, value in data.items():

        if not name.startswith("__"):
            print("Variable:", name)
            print("Shape:", value.shape)
            print("Data type:", value.dtype)
            print()
