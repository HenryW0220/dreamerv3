import os
os.environ.setdefault("JAX_PLATFORMS", "cpu")

from dreamerv3.main import main
main()
